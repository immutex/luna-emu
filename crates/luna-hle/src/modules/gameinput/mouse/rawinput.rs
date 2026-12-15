#[cfg(all(windows, not(test)))]
use super::binds::*;
use super::capture::*;
#[cfg(all(windows, not(test)))]
use super::messages::deliberate_motion;
use super::mockos::*;
use super::mode::*;
use super::sens::*;
use super::state::*;
use super::store::*;
use super::*;

#[cfg(all(windows, not(test)))]
const RAW_OWNER_TIMER: usize = 1;
#[cfg(all(windows, not(test)))]
const RAW_OWNER_CHECK_MS: u32 = 1000;

/// Per-process raw-input device ownership relative to our dedicated
/// `HWND_MESSAGE` raw-input window.
#[cfg(any(windows, test))]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum RawDeviceOwner {
    Ours,
    Other(usize),
    Unregistered,
}

#[cfg(windows)]
pub(super) fn raw_device_owner(
    devices: &[windows_sys::Win32::UI::Input::RAWINPUTDEVICE],
    usage_page: u16,
    usage: u16,
    ours: *mut std::ffi::c_void,
) -> RawDeviceOwner {
    match devices
        .iter()
        .find(|d| d.usUsagePage == usage_page && d.usUsage == usage)
    {
        Some(d) if d.hwndTarget == ours => RawDeviceOwner::Ours,
        Some(d) => RawDeviceOwner::Other(d.hwndTarget as usize),
        None => RawDeviceOwner::Unregistered,
    }
}

#[cfg(all(windows, not(test)))]
fn registered_raw_devices() -> Option<Vec<windows_sys::Win32::UI::Input::RAWINPUTDEVICE>> {
    use windows_sys::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
    use windows_sys::Win32::UI::Input::{GetRegisteredRawInputDevices, RAWINPUTDEVICE};
    let mut list = vec![RAWINPUTDEVICE::default(); 8];
    for _ in 0..3 {
        let mut count = list.len() as u32;
        // SAFETY: `list` has room for `count` entries of `size_of::<RAWINPUTDEVICE>()`.
        let got = unsafe {
            GetRegisteredRawInputDevices(
                list.as_mut_ptr(),
                &mut count,
                size_of::<RAWINPUTDEVICE>() as u32,
            )
        };
        if got != u32::MAX {
            list.truncate(got as usize);
            return Some(list);
        }
        let short = std::io::Error::last_os_error().raw_os_error()
            == Some(ERROR_INSUFFICIENT_BUFFER as i32);
        if !short || count as usize <= list.len() {
            return None;
        }
        list.resize(count as usize, RAWINPUTDEVICE::default());
    }
    None
}

/// Applies raw mouse motion, raw mouse buttons, and raw scroll wheel directly
/// from a `RAWMOUSE` packet on the dedicated high-frequency raw-input thread.
#[cfg(all(windows, not(test)))]
fn on_raw_mouse_packet(mouse: &windows_sys::Win32::UI::Input::RAWMOUSE) {
    use windows_sys::Win32::UI::Input::MOUSE_MOVE_ABSOLUTE;
    // Relative motion only (absolute tablet/RDP coordinates stay on cursor path).
    if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 {
        let (dx, dy) = (mouse.lLastX, mouse.lLastY);
        if dx != 0 || dy != 0 {
            RAW_DELTA.add(dx, dy);
            crate::vehicle::note_mouse_motion();
            if deliberate_motion(dx, dy) {
                super::super::note_input(super::super::LastInput::KeyboardMouse);
            }
            if !RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed) {
                crate::mousehook::add_motion(dx, dy);
            }
        }
    }
    // SAFETY: union access for `usButtonFlags`/`usButtonData` is valid for every RAWMOUSE.
    let (flags, data) = unsafe {
        (
            mouse.Anonymous.Anonymous.usButtonFlags,
            mouse.Anonymous.Anonymous.usButtonData,
        )
    };
    const RI_MOUSE_LEFT_BUTTON_DOWN: u16 = 0x0001;
    const RI_MOUSE_LEFT_BUTTON_UP: u16 = 0x0002;
    const RI_MOUSE_RIGHT_BUTTON_DOWN: u16 = 0x0004;
    const RI_MOUSE_RIGHT_BUTTON_UP: u16 = 0x0008;
    const RI_MOUSE_MIDDLE_BUTTON_DOWN: u16 = 0x0010;
    const RI_MOUSE_MIDDLE_BUTTON_UP: u16 = 0x0020;
    const RI_MOUSE_BUTTON_4_DOWN: u16 = 0x0040;
    const RI_MOUSE_BUTTON_4_UP: u16 = 0x0080;
    const RI_MOUSE_BUTTON_5_DOWN: u16 = 0x0100;
    const RI_MOUSE_BUTTON_5_UP: u16 = 0x0200;
    const RI_MOUSE_WHEEL: u16 = 0x0400;

    let now = super::super::now();
    let mut any_down = false;
    let mut any_edge = false;
    for (down_flag, up_flag, bit) in [
        (RI_MOUSE_LEFT_BUTTON_DOWN, RI_MOUSE_LEFT_BUTTON_UP, MB_LEFT),
        (
            RI_MOUSE_RIGHT_BUTTON_DOWN,
            RI_MOUSE_RIGHT_BUTTON_UP,
            MB_RIGHT,
        ),
        (
            RI_MOUSE_MIDDLE_BUTTON_DOWN,
            RI_MOUSE_MIDDLE_BUTTON_UP,
            MB_MIDDLE,
        ),
        (RI_MOUSE_BUTTON_4_DOWN, RI_MOUSE_BUTTON_4_UP, MB_X1),
        (RI_MOUSE_BUTTON_5_DOWN, RI_MOUSE_BUTTON_5_UP, MB_X2),
    ] {
        if flags & down_flag != 0 {
            MOUSE_BUTTONS.note(bit, true, now);
            any_down = true;
            any_edge = true;
        }
        if flags & up_flag != 0 {
            MOUSE_BUTTONS.note(bit, false, now);
            any_edge = true;
        }
    }
    if flags & RI_MOUSE_WHEEL != 0 {
        let delta = data as i16;
        let signed = if WHEEL_INVERT.load(Ordering::Relaxed) {
            -i32::from(delta)
        } else {
            i32::from(delta)
        };
        WHEEL_NOTCHES.add_delta(signed);
        any_down = true;
        any_edge = true;
    }
    if any_edge {
        super::super::wake_poll();
    }
    if any_down && !crate::settings::is_open() {
        super::super::note_input(super::super::LastInput::KeyboardMouse);
    }
}

#[cfg(all(windows, not(test)))]
unsafe extern "system" fn raw_wndproc(
    hwnd: *mut std::ffi::c_void,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEKEYBOARD,
        RIM_TYPEMOUSE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{DefWindowProcW, WM_INPUT};
    if msg == WM_INPUT {
        let mut buf = [0u64; 8];
        let mut size = size_of_val(&buf) as u32;
        // SAFETY: 64-byte aligned buffer fits both mouse and keyboard RAWINPUT headers + payloads.
        let read = unsafe {
            GetRawInputData(
                lparam as HRAWINPUT,
                RID_INPUT,
                buf.as_mut_ptr().cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if read != u32::MAX && (read as usize) >= size_of::<RAWINPUTHEADER>() {
            // SAFETY: aligned buffer populated by GetRawInputData.
            let raw = unsafe { &*(buf.as_ptr() as *const RAWINPUT) };
            match raw.header.dwType {
                t if t == RIM_TYPEMOUSE => {
                    if CAPTURED.load(Ordering::Acquire) {
                        // SAFETY: dwType == RIM_TYPEMOUSE.
                        on_raw_mouse_packet(unsafe { &raw.data.mouse });
                    }
                }
                t if t == RIM_TYPEKEYBOARD => {
                    // SAFETY: dwType == RIM_TYPEKEYBOARD.
                    let kb = unsafe { &raw.data.keyboard };
                    super::super::keyboard_state::raw_keyboard_event(
                        kb.VKey,
                        kb.MakeCode,
                        kb.Flags,
                    );
                }
                _ => {}
            }
        }
    }
    // SAFETY: Win32 requires DefWindowProcW on WM_INPUT to release the input buffer.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// Spawns a dedicated `HWND_MESSAGE` thread receiving mouse and keyboard
/// `WM_INPUT` via `RIDEV_INPUTSINK` so raw mouse reports (1000 Hz+) and raw
/// key presses arrive in real time instead of waiting behind the title's
/// once-per-frame `PeekMessage` loop. Checks once a second that our window
/// still owns the registrations; if another component claims them, cleanly
/// yields back to the game-window fallback path without a registration fight.
#[cfg(windows)]
pub(super) fn start_raw_input_thread() {
    #[cfg(not(test))]
    {
        static STARTED: OnceLock<()> = OnceLock::new();
        STARTED.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<bool, String>>(1);
            let spawned = std::thread::Builder::new()
                .name("luna-raw-input".into())
                .spawn(move || {
                    use windows_sys::Win32::Foundation::ERROR_CLASS_ALREADY_EXISTS;
                    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                    };
                    use windows_sys::Win32::UI::Input::{
                        RAWINPUTDEVICE, RIDEV_INPUTSINK, RegisterRawInputDevices,
                    };
                    use windows_sys::Win32::UI::WindowsAndMessaging::{
                        CreateWindowExW, DestroyWindow, DispatchMessageW, GetMessageW,
                        HWND_MESSAGE, KillTimer, MSG, RegisterClassExW, SetTimer, WM_TIMER,
                        WNDCLASSEXW,
                    };
                    // SAFETY: elevating this tiny I/O thread prevents mouse jitter under heavy CPU load.
                    unsafe {
                        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
                    }
                    let class_name: Vec<u16> = "LunaRawInputWindow\0".encode_utf16().collect();
                    // SAFETY: null requests the current executable's HMODULE.
                    let hinstance = unsafe { GetModuleHandleW(std::ptr::null()) };
                    let wc = WNDCLASSEXW {
                        cbSize: size_of::<WNDCLASSEXW>() as u32,
                        style: 0,
                        lpfnWndProc: Some(raw_wndproc),
                        cbClsExtra: 0,
                        cbWndExtra: 0,
                        hInstance: hinstance,
                        hIcon: std::ptr::null_mut(),
                        hCursor: std::ptr::null_mut(),
                        hbrBackground: std::ptr::null_mut(),
                        lpszMenuName: std::ptr::null(),
                        lpszClassName: class_name.as_ptr(),
                        hIconSm: std::ptr::null_mut(),
                    };
                    // SAFETY: valid WNDCLASSEXW with static wndproc and NUL-terminated class name.
                    if unsafe { RegisterClassExW(&wc) } == 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() != Some(ERROR_CLASS_ALREADY_EXISTS as i32) {
                            let _ = tx.send(Err(format!("RegisterClassExW failed: {err}")));
                            return;
                        }
                    }
                    // SAFETY: creates a hidden message-only window owned by this thread.
                    let hwnd = unsafe {
                        CreateWindowExW(
                            0,
                            class_name.as_ptr(),
                            std::ptr::null(),
                            0,
                            0,
                            0,
                            0,
                            0,
                            HWND_MESSAGE,
                            std::ptr::null_mut(),
                            hinstance,
                            std::ptr::null(),
                        )
                    };
                    if hwnd.is_null() {
                        let err = std::io::Error::last_os_error();
                        let _ = tx.send(Err(format!("CreateWindowExW(HWND_MESSAGE) failed: {err}")));
                        return;
                    }
                    // SAFETY: sets a periodic timer on this thread's own window.
                    if unsafe { SetTimer(hwnd, RAW_OWNER_TIMER, RAW_OWNER_CHECK_MS, None) } == 0 {
                        let err = std::io::Error::last_os_error();
                        // SAFETY: window belongs to this thread.
                        unsafe { DestroyWindow(hwnd) };
                        let _ = tx.send(Err(format!("SetTimer failed: {err}")));
                        return;
                    }
                    let mouse_rid = RAWINPUTDEVICE {
                        usUsagePage: 0x01,
                        usUsage: 0x02,
                        dwFlags: RIDEV_INPUTSINK,
                        hwndTarget: hwnd,
                    };
                    // SAFETY: registers raw mouse input for this thread's message-only window.
                    if unsafe {
                        RegisterRawInputDevices(&mouse_rid, 1, size_of::<RAWINPUTDEVICE>() as u32)
                    } == 0
                    {
                        let err = std::io::Error::last_os_error();
                        // SAFETY: this thread owns the timer and window.
                        unsafe {
                            KillTimer(hwnd, RAW_OWNER_TIMER);
                            DestroyWindow(hwnd);
                        }
                        let _ = tx.send(Err(format!("RegisterRawInputDevices(mouse) failed: {err}")));
                        return;
                    }
                    let kb_rid = RAWINPUTDEVICE {
                        usUsagePage: 0x01,
                        usUsage: 0x06,
                        dwFlags: RIDEV_INPUTSINK,
                        hwndTarget: hwnd,
                    };
                    // SAFETY: registers raw keyboard input for this thread's message-only window.
                    let mut kb_active = unsafe {
                        RegisterRawInputDevices(&kb_rid, 1, size_of::<RAWINPUTDEVICE>() as u32)
                    } != 0;
                    RAW_THREAD_MOUSE_ACTIVE.store(true, Ordering::Release);
                    super::super::keyboard_state::set_raw_keyboard_active(kb_active);
                    let _ = tx.send(Ok(kb_active));

                    let mut msg: MSG = unsafe { std::mem::zeroed() };
                    // SAFETY: blocking message loop for our dedicated hidden raw-input window.
                    while unsafe { GetMessageW(&mut msg, hwnd, 0, 0) } > 0 {
                        if msg.message == WM_TIMER && msg.wParam == RAW_OWNER_TIMER {
                            if let Some(devices) = registered_raw_devices() {
                                if kb_active
                                    && raw_device_owner(&devices, 0x01, 0x06, hwnd)
                                        != RawDeviceOwner::Ours
                                {
                                    kb_active = false;
                                    super::super::keyboard_state::set_raw_keyboard_active(false);
                                    tracing::warn!(
                                        "input: raw keyboard registration changed; falling back to window messages for keyboard"
                                    );
                                }
                                if raw_device_owner(&devices, 0x01, 0x02, hwnd)
                                    != RawDeviceOwner::Ours
                                {
                                    tracing::warn!(
                                        "mouse: raw mouse registration changed; falling back to game window pump"
                                    );
                                    break;
                                }
                            }
                            continue;
                        }
                        unsafe { DispatchMessageW(&msg) };
                    }
                    *RAW_INPUT_HWND.lock_or_poison() = 0;
                    RAW_THREAD_MOUSE_ACTIVE.store(false, Ordering::Release);
                    super::super::keyboard_state::set_raw_keyboard_active(false);
                    // SAFETY: timer and window belong to this thread.
                    unsafe {
                        KillTimer(hwnd, RAW_OWNER_TIMER);
                        DestroyWindow(hwnd);
                    }
                });
            match spawned {
                Ok(_) => match rx.recv_timeout(std::time::Duration::from_millis(500)) {
                    Ok(Ok(kb_active)) => tracing::info!(
                        raw_keyboard = kb_active,
                        "mouse: dedicated raw-input thread active (decoupled from game window pump)"
                    ),
                    Ok(Err(why)) => tracing::warn!(
                        why,
                        "mouse: dedicated raw-input thread unavailable; falling back to game window pump"
                    ),
                    Err(_) => tracing::warn!(
                        "mouse: dedicated raw-input thread timed out starting; falling back to game window pump"
                    ),
                },
                Err(e) => tracing::warn!(
                    error = %e,
                    "mouse: could not spawn raw-input thread; falling back to game window pump"
                ),
            }
        });
    }
}

#[cfg(windows)]
pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    let _ = register_raw_mouse_if_unset(hwnd as usize);
}

#[cfg(windows)]
pub(super) fn register_raw_mouse_if_unset(hwnd: usize) -> bool {
    register_raw_mouse_inner(hwnd, false)
}

#[cfg(windows)]
pub(super) fn register_raw_mouse_for(hwnd: usize) -> bool {
    register_raw_mouse_inner(hwnd, true)
}

#[cfg(windows)]
pub(super) fn register_raw_mouse_inner(hwnd: usize, force_retarget: bool) -> bool {
    if hwnd == 0 || !mnk_enabled() {
        return false;
    }
    let _ = load_config();
    start_raw_input_thread();
    if RAW_THREAD_MOUSE_ACTIVE.load(Ordering::Acquire) {
        let mut guard = RAW_INPUT_HWND.lock_or_poison();
        if *guard == 0 || force_retarget {
            *guard = hwnd;
        }
        return true;
    }
    let raw_hwnd = hwnd as windows_sys::Win32::Foundation::HWND;
    let outcome = {
        let mut guard = RAW_INPUT_HWND.lock_or_poison();
        let current = *guard;
        if current == hwnd {
            return true;
        }
        if !needs_raw_input_registration(current, hwnd, force_retarget) {
            return false;
        }
        if os_register_raw_mouse(raw_hwnd) {
            *guard = hwnd;
            Ok(current)
        } else {
            Err(())
        }
    };
    match outcome {
        Ok(0) => {
            tracing::info!(
                hwnd = format_args!("{raw_hwnd:p}"),
                "mouse: Raw Input registered for KB+M camera control"
            );
            true
        }
        Ok(prev) => {
            tracing::info!(
                from = format_args!("{prev:#x}"),
                to = format_args!("{raw_hwnd:p}"),
                "mouse: Raw Input retargeted to foreground window"
            );
            true
        }
        Err(()) => {
            tracing::warn!(
                hwnd = format_args!("{raw_hwnd:p}"),
                "mouse: RegisterRawInputDevices failed"
            );
            false
        }
    }
}

#[cfg(windows)]
pub(super) fn clear_raw_input_hwnd(hwnd: usize) -> bool {
    if hwnd == 0 {
        return false;
    }
    let mut guard = RAW_INPUT_HWND.lock_or_poison();
    if *guard == hwnd {
        *guard = 0;
        true
    } else {
        false
    }
}

/// Runs `f` with this thread temporarily in Per-Monitor V2 DPI awareness so
/// `GetClientRect`/`ClientToScreen`/`SetCursorPos`/`ClipCursor` use true
/// physical screen pixels on scaled / mixed-DPI multi-monitor setups.
#[cfg(windows)]
fn with_per_monitor_dpi<R>(f: impl FnOnce() -> R) -> R {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type SetDpiFn = unsafe extern "system" fn(isize) -> isize;
    static SET_DPI: OnceLock<Option<SetDpiFn>> = OnceLock::new();
    let set_dpi = *SET_DPI.get_or_init(|| unsafe {
        let user32 = GetModuleHandleA(c"user32.dll".as_ptr().cast());
        if user32.is_null() {
            return None;
        }
        GetProcAddress(user32, c"SetThreadDpiAwarenessContext".as_ptr().cast())
            .map(|p| std::mem::transmute::<unsafe extern "system" fn() -> isize, SetDpiFn>(p))
    });
    const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: isize = -4;
    struct Restore(Option<(SetDpiFn, isize)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some((f, prev)) = self.0 {
                // SAFETY: restoring the thread's previous DPI awareness context.
                unsafe {
                    let _ = f(prev);
                }
            }
        }
    }
    let prev = set_dpi.and_then(|func| {
        // SAFETY: valid sentinel context value for Win10 1703+.
        let old = unsafe { func(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
        (old != 0).then_some((func, old))
    });
    let _restore = Restore(prev);
    f()
}

/// Pins the OS cursor to a 1×1 clip at the client centre while captured.
/// Full-client `ClipCursor` lets the pointer ride the edges and stalls relative
/// Raw Input deltas; centre-lock matches Darner/FPS relative-mouse behaviour (#1063).
#[cfg(windows)]
pub(super) fn clip_cursor_to_client_center(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect, SetCursorPos};
    with_per_monitor_dpi(|| unsafe {
        let mut rc = RECT::default();
        if GetClientRect(hwnd, &mut rc) == 0 {
            return;
        }
        let mut center = POINT {
            x: (rc.left + rc.right) / 2,
            y: (rc.top + rc.bottom) / 2,
        };
        if ClientToScreen(hwnd, &mut center) == 0 {
            return;
        }
        let _ = SetCursorPos(center.x, center.y);
        let clip = RECT {
            left: center.x,
            top: center.y,
            right: center.x + 1,
            bottom: center.y + 1,
        };
        ClipCursor(&clip);
    });
}

/// Acquires, transfers, or releases relative mouse capture for `hwnd`.
///
/// Returns `true` when `capture` is `true` and `hwnd` holds active mouse capture
/// (with Raw Input registered to `hwnd`), or `false` when releasing capture
/// (`capture == false`) or when capture acquisition fails (`hwnd` is null,
/// KB+M is disabled, or `RegisterRawInputDevices` fails — leaving any existing
/// capture owner undisturbed).
#[cfg(windows)]
pub fn set_capture(hwnd: windows_sys::Win32::Foundation::HWND, capture: bool) -> bool {
    let target = hwnd as usize;
    if capture {
        if target == 0 {
            return false;
        }
        let _state_guard = CAPTURE_STATE_LOCK.lock_or_poison();
        if !register_raw_mouse_for(target) {
            return false;
        }
        let hidden_here = thread_hidden_by_hwnd();
        let prev_hwnd = CAPTURE_HWND.swap(target, Ordering::AcqRel);
        let prev = CAPTURED.swap(true, Ordering::AcqRel);
        if !prev {
            os_clip_center(hwnd);
            hide_cursor_on_this_thread(target);
            if prev_hwnd != 0 && prev_hwnd != target && hidden_here != prev_hwnd {
                os_post_cursor_sync(prev_hwnd);
            }
            tracing::debug!(
                hwnd = format_args!("{hwnd:p}"),
                "mouse: captured for camera look (centre-locked)"
            );
        } else if prev_hwnd != target {
            os_clip_center(hwnd);
            // Win32 ShowCursor maintains a per-thread display count: hide once on
            // this thread (or hand off ownership on the same thread without a second
            // hide) and post WM_NULL to prev_hwnd when it ran on another thread.
            hide_cursor_on_this_thread(target);
            if prev_hwnd != 0 && hidden_here != prev_hwnd {
                os_post_cursor_sync(prev_hwnd);
            }
            tracing::debug!(
                from = format_args!("{prev_hwnd:#x}"),
                to = format_args!("{hwnd:p}"),
                "mouse: capture transferred to foreground window"
            );
        } else {
            hide_cursor_on_this_thread(target);
        }
        true
    } else {
        let _state_guard = CAPTURE_STATE_LOCK.lock_or_poison();
        let current_hwnd = CAPTURE_HWND.load(Ordering::Acquire);
        if target != 0 && current_hwnd != 0 && current_hwnd != target {
            drop(_state_guard);
            reconcile_thread_cursor();
            return false;
        }
        let hidden_here = thread_hidden_by_hwnd();
        let prev_hwnd = CAPTURE_HWND.swap(0, Ordering::AcqRel);
        let prev = CAPTURED.swap(false, Ordering::AcqRel);
        if prev {
            os_unclip();
            if hidden_here != 0 {
                show_cursor_on_this_thread();
            }
            if prev_hwnd != 0 && hidden_here != prev_hwnd {
                os_post_cursor_sync(prev_hwnd);
            }
            MOUSE_BUTTONS.clear();
            RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
            discard_motion();
            tracing::debug!("mouse: released");
        } else if hidden_here != 0 {
            show_cursor_on_this_thread();
        }
        false
    }
}
