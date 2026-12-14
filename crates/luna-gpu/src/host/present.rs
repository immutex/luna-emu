//! Swapchain presentation, Win32 window loop, frame pacing (`Meter`/`Plots`), and `DisplaySurface` seam.

#[cfg(feature = "diagnostics")]
use super::report::ON_REPORT;
use super::*;

/// Runs `f` with the calling thread temporarily in Per-Monitor V2 DPI
/// awareness, restoring the previous context on return.
pub(super) fn with_per_monitor_dpi<R>(f: impl FnOnce() -> R) -> R {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    // SAFETY: per-thread DPI context switch; the previous context is always restored.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let out = f();
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        out
    }
}

/// Whether `name` is set in the environment to `1`, `on`, or `true` (case-insensitive).
pub(super) fn env_on(name: &str) -> bool {
    luna_core::config::env_var(name).is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

mod backtrans;
mod borderless;
mod headline;
mod makewindow;
mod meter;
mod plots;
mod presenter;
mod presenting;
mod sizes;
mod swapcfg;
mod winproc;
mod winstate;

#[cfg(test)]
pub(super) use backtrans::present_back_end_transitions;
#[cfg(test)]
pub(super) use borderless::{Borderless, WINDOWED, Windowed, report_key_switch};
pub use borderless::{alt_enter, on_alt_enter, set_borderless};
pub use headline::build_name;
#[cfg(test)]
pub(super) use headline::{HEADLINE_FIGURES, Headline};
pub(crate) use makewindow::is_nvidia_blackwell_description;
#[cfg(test)]
pub(super) use meter::Meter;
pub(super) use plots::Presenter;
pub(crate) use sizes::frames_generated;
pub(crate) use sizes::present_flags;
#[cfg(test)]
pub(super) use sizes::{downscaled, oversized_generation_warning};
pub(crate) use swapcfg::swap_format;
#[cfg(test)]
pub(super) use swapcfg::{
    MAX_FRAME_LATENCY_CAP, parse_max_frame_latency, parse_swapchain_buffers,
    pop_excess_present_flight, resolve_swapchain_buffers,
};
#[cfg(test)]
pub(super) use winproc::handle_presenter_window_proc;
#[cfg(test)]
pub(super) use winproc::window_proc;
pub use winproc::{WindowMessageHandler, dispatch_presenter_message, on_presenter_message};
#[cfg(test)]
pub(super) use winstate::SHOWN_IN;
pub(crate) use winstate::{legal_for, presented, shown_client_size, shown_dpi, use_class};
#[cfg(test)]
mod alt_enter_tests;
#[cfg(test)]
mod borderless_tests;
#[cfg(test)]
mod headline_tests;
#[cfg(test)]
mod meter_tests;
#[cfg(test)]
mod present_back_transitions_tests;
#[cfg(test)]
mod present_pacer_tests;
#[cfg(test)]
mod presenter_window_proc_tests;
