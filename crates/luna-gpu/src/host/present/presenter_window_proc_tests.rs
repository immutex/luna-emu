use luna_core::LockOrPoison as _;
#[cfg(not(test))]
use luna_core::RwLockOrPoison as _;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use super::{
    HWND, LPARAM, LRESULT, SC_KEYMENU, SC_RESTORE, SHOWN_IN, WM_LBUTTONDOWN, WM_MOUSEMOVE,
    WM_SYSCHAR, WM_SYSCOMMAND, WM_SYSKEYDOWN, WPARAM, WindowMessageHandler,
    dispatch_presenter_message, handle_presenter_window_proc, on_presenter_message, window_proc,
};

static PRESENTER_TEST_LOCK: Mutex<()> = Mutex::new(());
static RECORDED: Mutex<Vec<(usize, u32, usize, isize)>> = Mutex::new(Vec::new());

fn test_handler(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    RECORDED
        .lock_or_poison()
        .push((hwnd as usize, message, wparam, lparam));
    message == WM_LBUTTONDOWN
}

struct RestoreGuard {
    prev_handler: Option<WindowMessageHandler>,
    prev_shown_in: usize,
}

impl Drop for RestoreGuard {
    fn drop(&mut self) {
        let _ = on_presenter_message(self.prev_handler);
        SHOWN_IN.store(self.prev_shown_in, Ordering::Release);
        RECORDED.lock_or_poison().clear();
    }
}

#[test]
fn presenter_window_proc_routes_messages_to_registered_handler() {
    let _lock = PRESENTER_TEST_LOCK.lock_or_poison();
    let prev_shown_in = SHOWN_IN.load(Ordering::Acquire);
    let prev_handler = on_presenter_message(None);
    let _restore = RestoreGuard {
        prev_handler,
        prev_shown_in,
    };
    RECORDED.lock_or_poison().clear();

    let fake_hwnd = 0x5050usize as *mut c_void;

    // With no handler installed, messages pass through unconsumed.
    assert!(!dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 1, 2));
    assert!(!handle_presenter_window_proc(
        fake_hwnd,
        WM_LBUTTONDOWN,
        1,
        2
    ));

    // Install handler and verify previous was None.
    assert!(on_presenter_message(Some(test_handler)).is_none());

    // Consumed message returns true / LRESULT(0) without touching DefWindowProcW.
    assert!(dispatch_presenter_message(
        fake_hwnd,
        WM_LBUTTONDOWN,
        0x11,
        0x22
    ));
    assert_eq!(
        window_proc(HWND(fake_hwnd), WM_LBUTTONDOWN, WPARAM(0x33), LPARAM(0x44)),
        LRESULT(0)
    );

    // Unconsumed message passes through (returns false).
    assert!(!handle_presenter_window_proc(
        fake_hwnd,
        WM_MOUSEMOVE,
        0x55,
        0x66
    ));

    assert_eq!(
        *RECORDED.lock_or_poison(),
        vec![
            (0x5050, WM_LBUTTONDOWN, 0x11, 0x22),
            (0x5050, WM_LBUTTONDOWN, 0x33, 0x44),
            (0x5050, WM_MOUSEMOVE, 0x55, 0x66),
        ]
    );
    RECORDED.lock_or_poison().clear();

    // SC_KEYMENU (including low-nibble modifiers) is suppressed before reaching the handler,
    // while other WM_SYSCOMMAND codes still reach the handler.
    assert_eq!(
        window_proc(
            HWND(fake_hwnd),
            WM_SYSCOMMAND,
            WPARAM(SC_KEYMENU as usize | 0x0003),
            LPARAM(0),
        ),
        LRESULT(0)
    );
    assert!(RECORDED.lock_or_poison().is_empty());
    assert!(!handle_presenter_window_proc(
        fake_hwnd,
        WM_SYSCOMMAND,
        SC_RESTORE as usize,
        0,
    ));
    assert_eq!(
        *RECORDED.lock_or_poison(),
        vec![(0x5050, WM_SYSCOMMAND, SC_RESTORE as usize, 0)]
    );
    RECORDED.lock_or_poison().clear();

    // Alt+Enter on SHOWN_IN takes precedence over the presenter handler,
    // while F10 (WM_SYSKEYDOWN VK_F10) falls through to the presenter handler.
    SHOWN_IN.store(fake_hwnd as usize, Ordering::Release);
    assert_eq!(
        window_proc(
            HWND(fake_hwnd),
            WM_SYSCHAR,
            WPARAM(usize::from(b'\r')),
            LPARAM(1 << 29),
        ),
        LRESULT(0)
    );
    assert!(RECORDED.lock_or_poison().is_empty());

    assert!(!handle_presenter_window_proc(
        fake_hwnd,
        WM_SYSKEYDOWN,
        0x79,
        1 << 29,
    ));
    assert_eq!(
        *RECORDED.lock_or_poison(),
        vec![(0x5050, WM_SYSKEYDOWN, 0x79, 1 << 29)]
    );

    // Swapping back to None returns the installed handler and stops dispatch.
    let removed = on_presenter_message(None);
    assert!(removed.is_some_and(|f| std::ptr::fn_addr_eq(f, test_handler as WindowMessageHandler)));
    RECORDED.lock_or_poison().clear();
    assert!(!dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 1, 2));
    assert!(RECORDED.lock_or_poison().is_empty());
}
