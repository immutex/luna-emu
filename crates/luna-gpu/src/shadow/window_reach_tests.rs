use super::winlookup::window_reach;
use crate::regions::{foreign_taken_parts, take, taken_ranges_meeting, touches_taken, untake};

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
    let (window, window_end) = (BASE + 0x0001_5cc0_0000, BASE + 0x0001_5cc0_0000 + 0x40_0000);
    let taken = BASE + 0x0001_5cc2_b980;
    assert!(take(taken as usize, 0x158));
    // The window as a whole meets the taken buffer.
    assert!(touches_taken(
        window as usize,
        (window_end - window) as usize
    ));
    // The view does not: it reads 0x15cc2d5d0+2048.
    let view = BASE + 0x0001_5cc2_d5d0;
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

#[test]
fn taken_ranges_meeting_reports_the_taken_buffer() {
    const BASE: usize = 0x7e00_0200_0000;
    assert!(taken_ranges_meeting(BASE, 0x1000).is_empty());
    assert!(take(BASE + 0x400, 0x800));
    assert_eq!(
        taken_ranges_meeting(BASE, 0x1000),
        vec![(BASE + 0x400, BASE + 0xc00)]
    );
    // An ask below it meets nothing.
    assert!(taken_ranges_meeting(BASE, 0x400).is_empty());
    assert!(untake(BASE + 0x400));
    assert!(taken_ranges_meeting(BASE, 0x1000).is_empty());
}

/// `Shadow::copy` puts the parts of its range inside foreign taken buffers
/// to 0 instead of leaving the bytes that were there before the take: the
/// parts are its own taken buffer's excluded, and clipped to the range.
#[test]
fn foreign_taken_parts_clips_and_skips_own() {
    let taken = [(0x1000usize, 0x2000usize), (0x3000, 0x3400)];
    assert_eq!(
        foreign_taken_parts(0x1800, 0x3800, &taken, 0x3000),
        vec![(0x1800, 0x2000)]
    );
    assert_eq!(
        foreign_taken_parts(0x0, 0x800, &taken, 0x1000),
        Vec::<(usize, usize)>::new()
    );
    assert_eq!(
        foreign_taken_parts(0x0, 0x4000, &taken, 0x9999),
        vec![(0x1000, 0x2000), (0x3000, 0x3400)]
    );
    // A taken buffer over the whole range.
    assert_eq!(
        foreign_taken_parts(0x1800, 0x1c00, &taken, 0x9999),
        vec![(0x1800, 0x1c00)]
    );
}

/// A mirrored registration over a taken buffer's range lets the taken
/// entry go (its release was never seen): the overlap is no longer taken
/// and asks there find the new buffer, not the stale taken copy.
#[test]
fn a_mirrored_registration_over_a_taken_buffer_lets_it_go() {
    const BASE: u64 = 0x7e00_0300_0000;
    let taken = BASE + 0x1000;
    assert!(take(taken as usize, 0x2000));
    super::registry::insert(
        0xE001,
        taken,
        0x2000,
        super::registry::Registered::Taken(true),
    );
    assert!(touches_taken(taken as usize, 0x2000));
    super::registry::insert(
        0xE002,
        taken - 0x800,
        0x3000,
        super::registry::Registered::Mirrored,
    );
    assert!(!touches_taken(taken as usize, 0x2000));
}

/// A taken registration over a live mirrored buffer's range (the proxy
/// allocator handing the range out again at a DLSS level change) leaves
/// the mirrored entry standing, and asks inside the overlap find it, not
/// the taken copy whose bytes are never refreshed.
#[test]
fn a_taken_registration_over_a_mirrored_buffer_leaves_it_holding() {
    const BASE: u64 = 0x7e00_0400_0000;
    super::registry::insert(
        0xE010,
        BASE + 0x800,
        0x3000,
        super::registry::Registered::Mirrored,
    );
    assert!(take((BASE + 0x1000) as usize, 0x2000));
    super::registry::insert(
        0xE011,
        BASE + 0x1000,
        0x2000,
        super::registry::Registered::Taken(true),
    );
    let map = super::registry::buffers();
    // Inside the overlap: the mirrored buffer holds, not the taken one.
    assert_eq!(
        super::nullpage::holding(&map, BASE + 0x1800, BASE + 0x1900),
        Some((BASE + 0x800, 0xE010))
    );
    let (key, _, _) = super::nullpage::holding_span(&map, BASE + 0x1800, BASE + 0x1900)
        .expect("a holder for the overlap ask");
    assert_eq!(key, (BASE + 0x800, 0xE010));
    // An ask held by both still finds the mirrored buffer.
    assert_eq!(
        super::nullpage::holding(&map, BASE + 0x1000, BASE + 0x3000),
        Some((BASE + 0x800, 0xE010))
    );
    assert!(untake((BASE + 0x1000) as usize));
}

/// Seventy buffers below the ask: `holding`'s 64-scan stops with entries
/// past its cap, counted at CAP_HITS[5] (diagnostics builds).
#[cfg(feature = "diagnostics")]
#[test]
fn holding_past_sixty_four_buffers_counts_a_cap_hit() {
    use std::sync::atomic::Ordering::Relaxed;
    const BASE: u64 = 0x7e00_0500_0000;
    for i in 0..70u64 {
        super::registry::insert(
            0xE020 + i as usize,
            BASE + i * 0x1000,
            0x800,
            super::registry::Registered::Mirrored,
        );
    }
    let before = super::CAP_HITS[5].load(Relaxed);
    let map = super::registry::buffers();
    let at = BASE + 69 * 0x1000;
    assert_eq!(
        super::nullpage::holding(&map, at + 0x100, at + 0x200),
        Some((at, 0xE020 + 69))
    );
    assert!(
        super::CAP_HITS[5].load(Relaxed) > before,
        "the 64-cap was hit and counted"
    );
}
