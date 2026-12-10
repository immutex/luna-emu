use super::*;

#[test]
fn the_build_name_is_never_empty() {
    let name = super::build_name();
    assert!(!name.is_empty());
    assert_eq!(name, name.trim());
}

#[test]
fn the_logged_line_is_of_every_second_since_the_last_and_not_the_last_alone() {
    // Four seconds in the world at ~31.5 ms and 8,000 draws, then one
    // second of 59 frames and 2 draws (a load screen): the line was
    // "59.4 fps, 2 draws/frame" when it took the last second alone.
    let mut h = Headline::default();
    for _ in 0..4 {
        h.add(
            1.0,
            32.0,
            [5.0, 0.0, 0.0, 0.2, 0.0, 0.0, 8000.0, 0.0, 0.0],
            Some(98.0),
        );
    }
    h.add(
        1.0,
        59.0,
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        Some(10.0),
    );
    let (fps, ms, figures, busy) = h.figures();
    assert!((fps - 187.0 / 5.0).abs() < 1e-9);
    assert!((ms - 5000.0 / 187.0).abs() < 1e-9);
    // Draws a frame weighted by frames: (4 * 32 * 8000 + 59 * 2) / 187.
    assert!((figures[6] - (4.0 * 32.0 * 8000.0 + 59.0 * 2.0) / 187.0).abs() < 1e-9);
    assert!((figures[0] - (4.0 * 32.0 * 5.0 + 59.0 * 3.0) / 187.0).abs() < 1e-9);
    // Busy weighted by the seconds it was counted.
    assert!((busy.unwrap() - (4.0 * 98.0 + 10.0) / 5.0).abs() < 1e-9);
}

#[test]
fn seconds_without_the_cards_count_leave_busy_unsaid_and_nothing_divides_by_zero() {
    let mut h = Headline::default();
    assert_eq!(h.figures().0, 0.0);
    h.add(1.0, 60.0, [0.0; HEADLINE_FIGURES], None);
    assert_eq!(h.figures().3, None);
    assert!((h.figures().0 - 60.0).abs() < 1e-9);
}
