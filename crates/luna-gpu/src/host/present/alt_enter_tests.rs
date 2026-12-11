use luna_core::LockOrPoison as _;
#[cfg(not(test))]
use luna_core::RwLockOrPoison as _;
use std::sync::atomic::{AtomicU8, Ordering};

use super::{WINDOWED, WINDOWPLACEMENT, Windowed, report_key_switch};

/// What the callback was last given: 0 nothing, 1 windowed, 2 borderless.
static GIVEN: AtomicU8 = AtomicU8::new(0);

fn record(borderless: bool) {
    GIVEN.store(if borderless { 2 } else { 1 }, Ordering::SeqCst);
}

fn set_windowed(was: Option<Windowed>) {
    *WINDOWED.lock_or_poison() = was;
}

fn a_window_before() -> Windowed {
    Windowed {
        hwnd: 1,
        style: 0,
        ex_style: 0,
        placement: WINDOWPLACEMENT::default(),
        topmost: false,
    }
}

/// The callback gets the mode the window ended in: borderless after a
/// switch to it, windowed after the way back, the unchanged mode after a
/// switch that could not be made, and nothing is called without one.
#[test]
fn the_key_switch_reports_the_resulting_mode() {
    let switched: fn(bool) = record;
    // Windowed -> borderless succeeded: `WINDOWED` keeps how it was.
    set_windowed(Some(a_window_before()));
    report_key_switch(Some(&switched));
    let to_borderless = GIVEN.load(Ordering::SeqCst);
    // Borderless -> windowed succeeded: `WINDOWED` is empty again.
    set_windowed(None);
    report_key_switch(Some(&switched));
    let to_windowed = GIVEN.load(Ordering::SeqCst);
    // Windowed -> borderless failed (place or monitor unknown): still empty.
    GIVEN.store(0, Ordering::SeqCst);
    report_key_switch(Some(&switched));
    let after_failure = GIVEN.load(Ordering::SeqCst);
    // No callback registered: nothing to call.
    GIVEN.store(0, Ordering::SeqCst);
    report_key_switch(None);
    let unregistered = GIVEN.load(Ordering::SeqCst);
    set_windowed(None);
    assert_eq!(to_borderless, 2);
    assert_eq!(to_windowed, 1);
    assert_eq!(
        after_failure, 1,
        "a failed switch reports the unchanged (windowed) mode"
    );
    assert_eq!(unregistered, 0);
}
