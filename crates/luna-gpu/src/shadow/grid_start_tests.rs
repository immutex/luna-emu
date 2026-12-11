use super::{LEAD, grid_start};

const LINE: u64 = 1 << 16;

/// The view's first byte lies a whole number of elements into the
/// buffer from `from`, and inside the copy.
fn on_grid(offset: u64, element: u64, from: u64) -> bool {
    let at = LEAD + offset;
    from != LEAD && from.is_multiple_of(LINE) && from <= at && (at - from).is_multiple_of(element)
}

/// The two views two play runs left null: 12-byte elements in the
/// copy's first line, 8 and 4 bytes past an element.
#[test]
fn first_line_views_get_a_buffer_from_below_the_copy() {
    for offset in [30_032, 8_656] {
        let from = grid_start(offset, 12, LEAD).expect("a line below the copy");
        assert!(from < LEAD, "offset {offset}: from {from:#x}");
        assert!(on_grid(offset, 12, from), "offset {offset}");
    }
}

/// Without the lines below, as before, they had none.
#[test]
fn without_a_lead_first_line_views_have_none() {
    assert_eq!(grid_start(30_032, 12, 0), None);
    assert_eq!(grid_start(8_656, 12, 0), None);
}

/// Views past the first lines keep the buffer above the copy's start
/// they had before (one line up for 4 past an element, two for 8).
#[test]
fn later_views_keep_their_line_above() {
    let four_past = 3 * LINE + 4 * 12 + 4 - (3 * LINE) % 12;
    let from = grid_start(four_past, 12, LEAD).unwrap();
    assert!(from > LEAD && on_grid(four_past, 12, from));
    assert_eq!(grid_start(four_past, 12, 0).map(|f| f + LEAD), Some(from));
}

/// Every dword of the copy's first lines is reached for 12-byte elements.
#[test]
fn every_dword_in_the_first_lines_is_reached() {
    for offset in (0..2 * LINE).step_by(4) {
        if offset % 12 == 0 {
            continue;
        }
        let from = grid_start(offset, 12, LEAD).unwrap_or_else(|| panic!("offset {offset}"));
        assert!(on_grid(offset, 12, from), "offset {offset}");
    }
}

#[test]
fn no_element_no_grid() {
    assert_eq!(grid_start(100, 0, LEAD), None);
}
