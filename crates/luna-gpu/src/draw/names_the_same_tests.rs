use super::{OWED, names_the_same, sized_for};
use crate::tablefill::{CBV, CLASS_SHIFT, SRV, UAV};

fn entry(k: u32, class: u32) -> u32 {
    k | class << CLASS_SHIFT
}

#[test]
fn the_same_entries_with_a_record_each_carry() {
    let now = [entry(0, SRV), entry(1, SRV), entry(4, UAV), entry(7, CBV)];
    // (The list before keeps its entries' other bits: they are not the shape.)
    let before = [
        entry(0, SRV) | OWED,
        entry(1, SRV),
        entry(4, UAV) | 1 << 30,
        entry(7, CBV),
    ];
    assert!(names_the_same(&now, &before, 4));
    assert!(names_the_same(&[], &[], 0));
}

#[test]
fn another_index_class_or_length_does_not_carry() {
    let now = [entry(0, SRV), entry(1, SRV)];
    assert!(!names_the_same(&now, &[entry(0, SRV), entry(2, SRV)], 2));
    assert!(!names_the_same(&now, &[entry(0, SRV), entry(1, UAV)], 2));
    assert!(!names_the_same(&now, &[entry(0, SRV)], 2));
}

/// Issue 3844: seven entries and seven before them, with six records,
/// was built from the list before and wrote a seventh record.
#[test]
fn a_list_before_short_of_records_does_not_carry() {
    let now: Vec<u32> = (0..7).map(|k| entry(k, SRV)).collect();
    assert!(!names_the_same(&now, &now, 6));
    assert!(!names_the_same(&now, &now, 8));
    assert!(names_the_same(&now, &now, 7));
}

/// The words and the places are read and written by an entry's index
/// in the same build: a list before whose sizes are not a whole build's
/// for the table does not carry either.
#[test]
fn words_or_places_of_another_size_do_not_carry() {
    assert!(sized_for(7, 7, 7));
    assert!(sized_for(0, 1, 1));
    assert!(!sized_for(7, 6, 6));
    assert!(!sized_for(7, 8, 8));
    assert!(!sized_for(7, 7, 6));
    assert!(!sized_for(0, 0, 0));
}
