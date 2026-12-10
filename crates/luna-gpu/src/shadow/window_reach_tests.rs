use super::winlookup::window_reach;
use crate::regions::{take, touches_taken, untake};

/// Whether an ask through a window would be said as reading a taken
/// buffer, as `loose` decides it.
fn reaches_taken(address: u64, end: u64, window_end: u64, unsized_ask: bool) -> bool {
    let (at, bytes) = window_reach(address, end, window_end, unsized_ask);
    touches_taken(at as usize, bytes as usize)
}

#[test]
fn a_sized_ask_reads_its_own_range() {
    assert_eq!(
        window_reach(0x1000, 0x1800, 0x40_0000, false),
        (0x1000, 0x800)
    );
}

#[test]
fn an_unsized_ask_reads_to_the_window_end() {
    assert_eq!(
        window_reach(0x1000, 0x1001, 0x40_0000, true),
        (0x1000, 0x40_0000 - 0x1000)
    );
}

#[test]
fn an_empty_ask_still_reads_a_byte() {
    assert_eq!(window_reach(0x1000, 0x1000, 0x40_0000, false), (0x1000, 1));
}

/// The first case a play run said as an error: a 2 KiB view through a
/// 4 MiB window that holds a taken buffer 6.9 KB below it. Placed far
/// from other tests' addresses.
#[test]
fn a_view_beside_a_taken_buffer_does_not_reach_it() {
    const BASE: u64 = 0x7e00_0000_0000;
    let (window, window_end) = (BASE + 0x15cc0_0000, BASE + 0x15cc0_0000 + 0x40_0000);
    let taken = BASE + 0x15cc2_b980;
    assert!(take(taken as usize, 0x158));
    // The window as a whole meets the taken buffer.
    assert!(touches_taken(
        window as usize,
        (window_end - window) as usize
    ));
    // The view does not: it reads 0x15cc2d5d0+2048.
    let view = BASE + 0x15cc2_d5d0;
    assert!(!reaches_taken(view, view + 2048, window_end, false));
    // A view over the taken buffer's end does.
    assert!(reaches_taken(
        taken + 0x100,
        taken + 0x200,
        window_end,
        false
    ));
    // An unsized ask below the buffer reads on into it; one above does not.
    assert!(reaches_taken(taken - 0x40, taken - 0x3f, window_end, true));
    assert!(!reaches_taken(view, view + 1, window_end, true));
    assert!(untake(taken as usize));
}

/// A sized ask through a window made before a buffer in it was taken,
/// starting below the buffer and running into it, reaches it: a
/// reused window checks it as a new one does.
#[test]
fn a_sized_ask_into_a_buffer_taken_later_reaches_it() {
    const BASE: u64 = 0x7e00_0100_0000;
    let window_end = BASE + 0x40_0000;
    let ask = BASE + 0x1000;
    assert!(!reaches_taken(ask, ask + 0x200, window_end, false));
    let taken = ask + 0x100;
    assert!(take(taken as usize, 0x100));
    assert!(reaches_taken(ask, ask + 0x200, window_end, false));
    // One that ends below the buffer does not.
    assert!(!reaches_taken(ask, ask + 0x100, window_end, false));
    assert!(untake(taken as usize));
}
