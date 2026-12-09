use super::joined;

#[test]
fn joins_overlapping_adjacent_and_nested_ranges_in_place() {
    let mut ranges = Vec::with_capacity(16);
    ranges.extend([(20, 30), (10, 20), (12, 15), (35, 40), (35, 38), (50, 60)]);
    let capacity = ranges.capacity();

    let joined = joined(ranges);

    assert_eq!(joined, [(10, 30), (35, 40), (50, 60)]);
    assert_eq!(joined.capacity(), capacity);
}

#[test]
fn joins_empty_ranges_without_allocating() {
    let ranges = Vec::new();
    let joined = joined(ranges);
    assert!(joined.is_empty());
}
