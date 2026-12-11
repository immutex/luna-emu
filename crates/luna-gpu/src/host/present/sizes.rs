use super::*;

/// Whether the swap chain was made to present without waiting for the
/// screen's refresh and with tearing allowed (the system says it can:
/// `DXGI_FEATURE_PRESENT_ALLOW_TEARING`). A present that names it goes to the
/// screen when it is made, which a screen of variable refresh follows
/// (G-SYNC, FreeSync); one that does not is held to the fixed refresh, in a
/// window as on the whole screen. Set where the swap chain is made.
pub(crate) static TEARING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether a swap chain of `size` exceeds a monitor of `monitor` in either
/// axis (pure; [`swap_chain_exceeds_monitor`] derives both afresh).
pub(crate) fn exceeds_monitor(size: (u32, u32), monitor: (u32, u32)) -> bool {
    size.0 > monitor.0 || size.1 > monitor.1
}

/// Whether the swap chain (its published size, [`OUTPUT_SIZE`]) exceeds the
/// monitor `hwnd` is on, in that monitor's own pixels: derived afresh at
/// every call, so a monitor or size change since the swap chain was made
/// is seen. False where the monitor cannot be read.
pub(crate) fn swap_chain_exceeds_monitor(hwnd: windows::Win32::Foundation::HWND) -> bool {
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    let size = OUTPUT_SIZE.load(Ordering::Relaxed);
    let (width, height) = ((size >> 32) as u32, size as u32);
    let mut mi = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: plain queries; the previous thread DPI context is restored.
    let known = unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let known =
            GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut mi).as_bool();
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        known
    };
    if !known {
        return false;
    }
    let mw = (mi.rcMonitor.right - mi.rcMonitor.left).max(0) as u32;
    let mh = (mi.rcMonitor.bottom - mi.rcMonitor.top).max(0) as u32;
    exceeds_monitor((width, height), (mw, mh))
}

/// The swap chain's window (its `HWND`), 0 before the swap chain is made.
pub(crate) static PRESENT_WINDOW: std::sync::atomic::AtomicIsize =
    std::sync::atomic::AtomicIsize::new(0);

/// The swap chain's size now, `w << 32 | h`: set where it is made and at
/// every resize.
pub(crate) static OUTPUT_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How an `output`-sized picture is shown in a `client`-sized window, if it
/// is scaled down there along either axis: the scale of each axis (at most
/// 1, what is kept of its samples) and the share of the picture's pixels
/// beyond what the window shows, 1 - kept width x kept height. The swap
/// chain resamples its whole picture into the client area
/// (`DXGI_SCALING_STRETCH`, the default), each axis by itself: nothing is cut
/// off, but along an axis it scales down, fewer samples are shown than were
/// made. A 3840x2160 picture in a 5120x1440 window is scaled up across and
/// to two thirds down: a third more pixels made than shown.
pub(crate) fn downscaled(output: (u32, u32), client: (u32, u32)) -> Option<(f64, f64, f64)> {
    let (ow, oh) = output;
    let (cw, ch) = client;
    if ow == 0 || oh == 0 || cw == 0 || ch == 0 || (ow <= cw && oh <= ch) {
        return None;
    }
    let kept = |c: u32, o: u32| (f64::from(c) / f64::from(o)).min(1.0);
    let (kw, kh) = (kept(cw, ow), kept(ch, oh));
    Some((kw, kh, 1.0 - kw * kh))
}

/// The warning for frame generation making `output`-sized frames shown in a
/// `client`-sized window, if it scales them down (#2445).
pub(crate) fn oversized_generation_warning(
    output: (u32, u32),
    client: (u32, u32),
) -> Option<String> {
    let (kw, kh, surplus) = downscaled(output, client)?;
    Some(format!(
        "frame generation is making {}x{} frames shown in a {}x{} window, which scales them down (to {:.0}% of their width and {:.0}% of their height): {:.0}% of each generated frame's pixels are made beyond what the window shows, and generating them can lower the frame rate instead of raising it. Set the output to the window's size: LARP_RESOLUTION={}x{} or the F10 Resolution row (#2445)",
        output.0,
        output.1,
        client.0,
        client.1,
        kw * 100.0,
        kh * 100.0,
        surplus * 100.0,
        client.0,
        client.1
    ))
}

/// The client area of window `hwnd` in its own pixels (as the swap chain's
/// are, whatever DPI awareness the process declared), if it can be read.
pub(crate) fn client_size(hwnd: isize) -> Option<(u32, u32)> {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    let mut rect = RECT::default();
    // SAFETY: plain queries; the window may be gone, which only fails them.
    let read = unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let read = GetClientRect(HWND(hwnd as *mut std::ffi::c_void), &mut rect).is_ok();
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        read
    };
    read.then(|| {
        (
            (rect.right - rect.left).max(0) as u32,
            (rect.bottom - rect.top).max(0) as u32,
        )
    })
}

/// Called when frame generation made a frame: once a run, warns if the
/// swap chain is larger than the window it is shown in
/// ([`oversized_generation_warning`]), the window read every 256th frame
/// (it may be resized, or made the whole screen, while frames are made).
pub(crate) fn frames_generated() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SAID.load(Ordering::Relaxed) || !CALLS.fetch_add(1, Ordering::Relaxed).is_multiple_of(256) {
        return;
    }
    let (hwnd, size) = (
        PRESENT_WINDOW.load(Ordering::Relaxed),
        OUTPUT_SIZE.load(Ordering::Relaxed),
    );
    if hwnd == 0 || size == 0 {
        return;
    }
    let output = ((size >> 32) as u32, size as u32);
    if let Some(warning) =
        client_size(hwnd).and_then(|client| oversized_generation_warning(output, client))
        && !SAID.swap(true, Ordering::Relaxed)
    {
        tracing::warn!("{warning}");
    }
}

/// The swap chain's flags, at its making and at every resize (which must
/// name them again).
pub(crate) fn swap_chain_flags() -> DXGI_SWAP_CHAIN_FLAG {
    if TEARING.load(Ordering::Relaxed) {
        DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
    } else {
        DXGI_SWAP_CHAIN_FLAG(0)
    }
}

/// The flags of a present at interval 0 ([`TEARING`]).
pub(crate) fn present_flags() -> DXGI_PRESENT {
    if TEARING.load(Ordering::Relaxed) {
        DXGI_PRESENT_ALLOW_TEARING
    } else {
        DXGI_PRESENT(0)
    }
}

#[cfg(test)]
mod exceeds_monitor_tests {
    use super::exceeds_monitor;

    #[test]
    fn a_chain_exceeds_its_monitor_in_either_axis_only() {
        assert!(!exceeds_monitor((2560, 1440), (2560, 1440)));
        assert!(!exceeds_monitor((1920, 1080), (2560, 1440)));
        assert!(
            exceeds_monitor((3840, 2160), (2560, 1440)),
            "both axes over"
        );
        assert!(exceeds_monitor((3440, 1440), (2560, 1440)), "width only");
        assert!(exceeds_monitor((2560, 2160), (2560, 1440)), "height only");
        assert!(
            !exceeds_monitor((0, 0), (2560, 1440)),
            "no chain published yet"
        );
    }
}
