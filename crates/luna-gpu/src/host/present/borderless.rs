use super::sizes::*;
use super::winstate::*;
use super::*;

/// For the procedure of a window (the title's, through `luna-hle`, or
/// ours), before anything else sees `message`: true if it is Alt+Enter in
/// the window the picture is shown in, which then goes no further. The key
/// switches that window between how it was and a borderless window over
/// its monitor ([`switch_borderless`]). The swap chain is not touched: its
/// buffers keep the title's size and stretch to the window, as they do to
/// a window of any size, so neither the copy into them nor frame
/// generation (made for the picture's size) is told anything.
/// Private message posted from the render thread to switch `hwnd` to
/// borderless fullscreen safely on its own Win32 message-loop thread.
pub(crate) const WM_APP_BORDERLESS: u32 = 0x8000 + 0x4C;

/// What the layer does after Alt+Enter switched the shown window, given
/// whether it is now borderless (`luna-hle`'s settings keep the mode, so the
/// menu's row shows it and the next start opens in it). Only the key calls
/// it: the menu's own switch ([`set_borderless`]) and the start's do not.
pub(crate) static ON_ALT_ENTER: OnceLock<fn(bool)> = OnceLock::new();

/// Sets what Alt+Enter's switch is followed by.
pub fn on_alt_enter(switched: fn(bool)) {
    let _ = ON_ALT_ENTER.set(switched);
}
/// The window back as it was, if it is borderless ([`set_borderless`]).
pub(crate) const WM_APP_WINDOWED: u32 = 0x8000 + 0x4D;

/// Refresh the composed-flip workaround after a successful buffer resize
/// (posted from the resize path; handled on the window thread).
pub(crate) const WM_APP_REFRESH_BORDERLESS: u32 = 0x8000 + 0x4E;

/// Makes the shown window borderless over its monitor (`on`) or puts it
/// back as it was, as Alt+Enter does, on the window's own thread. False if
/// no window is shown yet.
pub fn set_borderless(on: bool) -> bool {
    let hwnd = SHOWN_IN.load(Ordering::Acquire);
    if hwnd == 0 {
        return false;
    }
    let message = if on {
        WM_APP_BORDERLESS
    } else {
        WM_APP_WINDOWED
    };
    // SAFETY: a plain post to the window the swap chain was made for.
    unsafe {
        windows::Win32::UI::WindowsAndMessaging::PostMessageW(
            Some(HWND(hwnd as *mut std::ffi::c_void)),
            message,
            windows::Win32::Foundation::WPARAM(0),
            windows::Win32::Foundation::LPARAM(0),
        )
        .is_ok()
    }
}

pub fn alt_enter(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    if message == WM_APP_REFRESH_BORDERLESS && hwnd as usize == SHOWN_IN.load(Ordering::Acquire) {
        refresh_borderless(HWND(hwnd));
        return true;
    }
    if message == WM_APP_BORDERLESS {
        if WINDOWED.lock_or_poison().is_none() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    if message == WM_APP_WINDOWED {
        if WINDOWED.lock_or_poison().is_some() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    if message == WM_ACTIVATE && hwnd as usize == SHOWN_IN.load(Ordering::Acquire) {
        let topmost = WINDOWED
            .lock_or_poison()
            .as_ref()
            .is_some_and(|w| w.hwnd == hwnd as usize && w.topmost);
        if topmost {
            let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
            let z_after = if active { HWND_TOPMOST } else { HWND_NOTOPMOST };
            // SAFETY: the shown window on its own thread; Z-order update only.
            unsafe {
                let _ = SetWindowPos(
                    HWND(hwnd),
                    Some(z_after),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
                );
            }
        }
        return false;
    }
    // Alt held: bit 29 of the key's flags.
    const ALT: isize = 1 << 29;
    // The key was already down: a repeat.
    const REPEAT: isize = 1 << 30;
    const VK_RETURN: usize = 0x0D;
    let enter = match message {
        WM_SYSKEYDOWN => wparam == VK_RETURN,
        // The character the key makes, which the default procedure would
        // turn into the window menu's key.
        WM_SYSCHAR => wparam == usize::from(b'\r'),
        _ => false,
    };
    if !enter || lparam & ALT == 0 || hwnd as usize != SHOWN_IN.load(Ordering::Acquire) {
        return false;
    }
    if message == WM_SYSKEYDOWN && lparam & REPEAT == 0 {
        // On the window's own thread and synchronous: the style and place
        // are changed and `WINDOWED` updated before it returns (only the
        // menu's and the start's switches are posted, as `WM_APP_*`).
        switch_borderless(HWND(hwnd));
        report_key_switch(ON_ALT_ENTER.get());
    }
    true
}

/// Gives `switched` what the window is after the key's switch: borderless
/// while [`WINDOWED`] keeps how it was before. A switch that could not be
/// made leaves `WINDOWED` as it was, so the mode reported is the unchanged
/// one and nothing new is kept.
pub(crate) fn report_key_switch(switched: Option<&fn(bool)>) {
    let borderless = WINDOWED.lock_or_poison().is_some();
    if let Some(switched) = switched {
        switched(borderless);
    }
}

/// How a window was before [`switch_borderless`] made it cover its monitor.
pub(crate) struct Windowed {
    pub(super) hwnd: usize,
    pub(super) style: isize,
    pub(super) ex_style: isize,
    pub(super) placement: WINDOWPLACEMENT,
    pub(super) topmost: bool,
}

// SAFETY: a window's handle as a number and plain values.
unsafe impl Send for Windowed {}

pub(crate) static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);

/// What decides whether a borderless window stays a pixel short of its
/// monitor ([`Borderless::stays_short`]).
#[derive(Clone, Copy)]
pub(crate) struct Borderless {
    /// `LARP_BORDERLESS_EXACT`: always cover the whole monitor.
    pub(super) exact: bool,
    /// A swap chain bigger than the monitor, or `LARP_NO_TEARING` /
    /// `LARP_BORDERLESS_COMPOSED`.
    pub(super) composed: bool,
    /// Running under Wine ([`on_wine`]).
    pub(super) wine: bool,
}

impl Borderless {
    /// Whether the window stays a pixel short of its monitor (and topmost)
    /// so that DWM keeps it in Composed Flip. Never under Wine: there is no
    /// DWM, and winex11 marks a window full-screen
    /// (`_NET_WM_STATE_FULLSCREEN`) only if it covers its whole monitor; a
    /// window a pixel short of it is not, and without a frame it is also
    /// fixed in size, which window managers float.
    pub(crate) fn stays_short(self) -> bool {
        !self.exact && !self.wine && self.composed
    }
}

/// Makes `hwnd` a borderless window over the monitor it is on, or, if it
/// is one, puts back its frame, place and size. On the window's thread.
pub(crate) fn switch_borderless(hwnd: HWND) {
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    // Not held while the window is moved: that sends it messages.
    let was = WINDOWED.lock_or_poison().take();
    // SAFETY: our caller's window, on its own thread; plain calls on it.
    unsafe {
        if let Some(was) = was.filter(|w| w.hwnd == hwnd.0 as usize) {
            SetWindowLongPtrW(hwnd, GWL_STYLE, was.style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, was.ex_style);
            let _ = SetWindowPlacement(hwnd, &was.placement);
            // The frame put back is drawn; also drop HWND_TOPMOST if composed borderless set it.
            let (after, flags) = if was.topmost {
                (
                    Some(HWND_NOTOPMOST),
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
                )
            } else {
                (
                    None,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
                )
            };
            let _ = SetWindowPos(hwnd, after, 0, 0, 0, 0, flags);
            tracing::debug!("Alt+Enter: the window is back as it was");
            return;
        }
        let mut placement = WINDOWPLACEMENT {
            length: size_of::<WINDOWPLACEMENT>() as u32,
            ..Default::default()
        };
        let mut monitor = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if GetWindowPlacement(hwnd, &mut placement).is_err()
            || !GetMonitorInfoW(
                MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST),
                &mut monitor,
            )
            .as_bool()
        {
            tracing::warn!(
                "Alt+Enter: the window's place or its monitor is not known; the window stays as it is"
            );
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let frame = WS_OVERLAPPEDWINDOW.0 as isize;
        let edges = (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE).0
            as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & !frame);
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let m = monitor.rcMonitor;
        // Only trim 1px off borderless height when the swap chain exceeds the monitor's
        // dimensions (or opted in via LARP_NO_TEARING=1 / LARP_BORDERLESS_COMPOSED=1),
        // keeping full monitor height for normal native-resolution / G-SYNC setups
        // (avoids Windows 11 taskbar auto-hide regressions). Opt out with LARP_BORDERLESS_EXACT=1.
        // Never under Wine, where the trim stops the window counting as full-screen
        // ([`Borderless::stays_short`]); the three switches are then ignored.
        let short = borderless_short(hwnd);
        let borderless_h = if short {
            (m.bottom - m.top).saturating_sub(1)
        } else {
            m.bottom - m.top
        };
        // When `borderless_h` is 1 px shorter than the monitor to stay in DWM Composed Flip,
        // Windows Shell does not treat the window as fullscreen and leaves the taskbar on top.
        // Promote to HWND_TOPMOST while active (cleared on WM_ACTIVATE WA_INACTIVE for Alt+Tab).
        let z_after = if short { HWND_TOPMOST } else { HWND_TOP };
        let _ = SetWindowPos(
            hwnd,
            Some(z_after),
            m.left,
            m.top,
            m.right - m.left,
            borderless_h,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
        );
        *WINDOWED.lock_or_poison() = Some(Windowed {
            hwnd: hwnd.0 as usize,
            style,
            ex_style,
            placement,
            topmost: short,
        });
        tracing::debug!(
            left = m.left,
            top = m.top,
            width = m.right - m.left,
            height = m.bottom - m.top,
            "Alt+Enter: the window covers its monitor, without a frame"
        );
    }
}

/// Whether a borderless `hwnd` stays a pixel short of its monitor now:
/// the swap chain exceeding its monitor (derived afresh from the
/// published size, [`swap_chain_exceeds_monitor`]), or the env opt-ins,
/// unless exact cover is asked or Wine runs ([`Borderless::stays_short`]).
fn borderless_short(hwnd: HWND) -> bool {
    let env_on = |name: &str| {
        luna_core::config::env_var(name).is_some_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
        })
    };
    let composed =
        swap_chain_exceeds_monitor(hwnd) || env_on("NO_TEARING") || env_on("BORDERLESS_COMPOSED");
    Borderless {
        exact: env_on("BORDERLESS_EXACT"),
        composed,
        wine: on_wine(),
    }
    .stays_short()
}

/// Update an already-borderless window if a resize changed whether it
/// stays a pixel short. Preserves its stored placement and takes no
/// presenter lock. On the window's thread ([`WM_APP_REFRESH_BORDERLESS`]).
fn refresh_borderless(hwnd: HWND) {
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    let previous = WINDOWED
        .lock_or_poison()
        .as_ref()
        .filter(|w| w.hwnd == hwnd.0 as usize)
        .map(|w| w.topmost);
    let Some(previous) = previous else {
        return;
    };
    let short = borderless_short(hwnd);
    if previous == short {
        return;
    }
    // SAFETY: the window's own message thread. No window-state lock is held
    // across Win32 calls, which may dispatch messages to this window.
    unsafe {
        let mut monitor = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !GetMonitorInfoW(
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST),
            &mut monitor,
        )
        .as_bool()
        {
            return;
        }
        let m = monitor.rcMonitor;
        let height = if short {
            (m.bottom - m.top).saturating_sub(1)
        } else {
            m.bottom - m.top
        };
        let after = if short && GetForegroundWindow() == hwnd {
            HWND_TOPMOST
        } else {
            HWND_NOTOPMOST
        };
        if SetWindowPos(
            hwnd,
            Some(after),
            m.left,
            m.top,
            m.right - m.left,
            height,
            SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
        )
        .is_ok()
            && let Some(w) = WINDOWED
                .lock_or_poison()
                .as_mut()
                .filter(|w| w.hwnd == hwnd.0 as usize)
        {
            w.topmost = short;
            tracing::info!(
                width = m.right - m.left,
                height,
                short,
                "borderless: updated after swap chain resize"
            );
        }
    }
}
