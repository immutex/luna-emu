use super::*;

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

pub(crate) const BUFFERS: u32 = 2;

pub(crate) fn parse_swapchain_buffers(raw: Option<&str>) -> Option<u32> {
    raw?.trim().parse::<u32>().ok().map(|n| n.clamp(2, 4))
}

pub(crate) fn swapchain_buffers_override() -> Option<u32> {
    static OVERRIDE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let parsed = parse_swapchain_buffers(
            luna_core::config::env_var_result("SWAPCHAIN_BUFFERS")
                .ok()
                .as_deref(),
        );
        if let Some(buffers) = parsed {
            tracing::info!(
                buffers,
                "swap chain: BufferCount overridden via LARP_SWAPCHAIN_BUFFERS"
            );
        }
        parsed
    })
}

/// The most presented frames [`max_frame_latency`] lets stay in flight. A
/// flip-model swap chain needs one buffer per frame in flight, one on
/// screen and one to draw into (`in flight + 2`), and [`buffers`] makes at
/// most 4 outside Streamline's frame generation, so the cap is 2.
pub(crate) const MAX_FRAME_LATENCY_CAP: usize = 2;

pub(crate) fn parse_max_frame_latency(raw: Option<&str>, reflex_unpaced: bool) -> Option<usize> {
    match raw.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => {
            None
        }
        Some(v) if !v.is_empty() => v
            .parse::<usize>()
            .ok()
            .map(|n| n.clamp(1, MAX_FRAME_LATENCY_CAP))
            .or_else(|| reflex_unpaced.then_some(1)),
        _ => reflex_unpaced.then_some(1),
    }
}

/// Maximum number of previously presented frames allowed to stay in flight on
/// the GPU when presenting to a real window without Reflex's pre-tick sleep
/// (`LARP_MAX_FRAME_LATENCY`: `0`/`off` disables; `1..=2` overrides; defaults
/// to `1` when `!reflex::sleep_enabled()`).
pub(crate) fn max_frame_latency() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let reflex_unpaced = !crate::reflex::sleep_enabled();
        let raw = luna_core::config::env_var_result("MAX_FRAME_LATENCY").ok();
        let cap = parse_max_frame_latency(raw.as_deref(), reflex_unpaced);
        if let Some(max_in_flight) = cap {
            tracing::info!(
                max_in_flight,
                reflex_unpaced,
                "swap chain: D3D12 submission-fence pacer active (CPU/GPU overlap with bounded frame latency)"
            );
        }
        cap
    })
}

pub(crate) fn resolve_swapchain_buffers(
    slfg_buffers: Option<u32>,
    dlssfg_asked: u32,
    explicit_override: Option<u32>,
    reflex_unpaced: bool,
    latency_cap: Option<usize>,
) -> u32 {
    if let Some(n) = slfg_buffers {
        n
    } else if dlssfg_asked > 0 {
        4
    } else if let Some(n) = explicit_override {
        // The override may ask for more than the pacer needs, never less:
        // with the pacer on, fewer than `in flight + 2` buffers is the
        // starved flip queue this path exists to avoid.
        latency_cap.map_or(n, |lat| n.max((lat as u32 + 2).min(4)))
    } else if reflex_unpaced || latency_cap.is_some() {
        // One buffer per frame in flight, one on screen, one to draw into.
        latency_cap.map_or(3, |lat| (lat as u32 + 2).clamp(3, 4))
    } else {
        BUFFERS
    }
}

pub(crate) fn prune_landed_present_flights(
    flights: &mut std::collections::VecDeque<u64>,
    finished: u64,
) {
    while flights.front().is_some_and(|&f| f <= finished) {
        flights.pop_front();
    }
}

pub(crate) fn pop_excess_present_flight(
    flights: &mut std::collections::VecDeque<u64>,
    finished: u64,
    max_in_flight: usize,
) -> Option<u64> {
    prune_landed_present_flights(flights, finished);
    if max_in_flight == 0 {
        return None;
    }
    (flights.len() >= max_in_flight)
        .then(|| flights.pop_front())
        .flatten()
}

/// The swap chain's back buffers: [`BUFFERS`], `3` when Reflex pre-tick sleep
/// is disabled (`LARP_REFLEX_SLEEP=0`, preventing 2-buffer DXGI flip-queue
/// starvation while `Presenter::present_flights` paces latency), 4 when frame
/// generation is asked for, or more where Streamline's frame generation owns it
/// (`crate::slfg::buffers`).
pub(crate) fn buffers() -> u32 {
    let slfg_buffers = crate::slfg::ready().then(crate::slfg::buffers);
    let dlssfg_asked = crate::dlssfg::asked_count();
    let reflex_unpaced = !crate::reflex::sleep_enabled();
    let asked = swapchain_buffers_override();
    let buffers = resolve_swapchain_buffers(
        slfg_buffers,
        dlssfg_asked,
        asked,
        reflex_unpaced,
        max_frame_latency(),
    );
    if slfg_buffers.is_none()
        && dlssfg_asked == 0
        && let Some(asked) = asked
        && asked < buffers
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                asked,
                buffers,
                "swap chain: LARP_SWAPCHAIN_BUFFERS is below what the frame-latency pacer needs (frames in flight + 2) and was raised (said once)"
            );
        });
    }
    buffers
}
