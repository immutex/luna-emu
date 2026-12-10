use super::Borderless;

fn short(exact: bool, composed: bool, wine: bool) -> bool {
    Borderless {
        exact,
        composed,
        wine,
    }
    .stays_short()
}

#[test]
fn windows_keeps_a_pixel_off_only_for_composed_flip() {
    assert!(short(false, true, false));
    assert!(!short(false, false, false));
    assert!(!short(true, true, false));
}

#[test]
fn wine_covers_its_monitor_exactly() {
    // winex11 sets _NET_WM_STATE_FULLSCREEN only for a window that
    // covers its whole monitor.
    assert!(!short(false, true, true));
    assert!(!short(false, false, true));
    assert!(!short(true, true, true));
}
