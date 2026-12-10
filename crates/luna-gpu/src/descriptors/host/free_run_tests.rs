use super::freerun::{free_run, search_order};

fn ring(taken: &str) -> Vec<bool> {
    taken.bytes().map(|b| b == b'x').collect()
}

#[test]
fn finds_the_first_run_from_next() {
    let t = ring("x..x...x");
    assert_eq!(free_run(&t, 0, 2), Some(1));
    assert_eq!(free_run(&t, 3, 2), Some(4));
    assert_eq!(free_run(&t, 3, 3), Some(4));
}

#[test]
fn wraps_to_the_start() {
    let t = ring("..xxxx.x");
    assert_eq!(free_run(&t, 4, 2), Some(0));
}

/// The case the search missed: a free run across `next`.
#[test]
fn finds_a_run_across_next() {
    let t = ring("xx....xx");
    assert_eq!(free_run(&t, 4, 4), Some(2));
    assert_eq!(free_run(&t, 3, 3), Some(3));
}

#[test]
fn a_run_does_not_wrap_past_the_end() {
    let t = ring("..xxxx..");
    assert_eq!(free_run(&t, 6, 3), None);
    assert_eq!(free_run(&t, 6, 2), Some(6));
}

/// From 0 each slot is looked at once: a failed search on a fragmented
/// ring does not go over its first slots again under the lock.
#[test]
fn from_zero_each_slot_is_looked_at_once() {
    assert!(search_order(8, 0, 3).eq(0..8));
    assert_eq!(free_run(&ring(".x.x.x.x"), 0, 3), None);
    // From elsewhere the search comes back n - 1 slots past `next`.
    assert!(search_order(8, 5, 3).eq((5..8).chain(0..7)));
    assert!(search_order(8, 9, 3).eq(0..8));
}

#[test]
fn nothing_free_or_too_long() {
    assert_eq!(free_run(&ring("xxxx"), 1, 1), None);
    assert_eq!(free_run(&ring("...."), 0, 5), None);
    assert_eq!(free_run(&ring("...."), 0, 0), None);
    assert_eq!(free_run(&ring("...."), 9, 4), Some(0));
}
