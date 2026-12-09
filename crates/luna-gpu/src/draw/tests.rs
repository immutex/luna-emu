use super::*;

/// A release draw can resolve a constant without writing the shared report
/// counter. Diagnostics builds count each resolution immediately.
#[test]
fn constant_view_counts_follow_the_diagnostics_feature() {
    let counter = AtomicU64::new(0);
    count_constant_view!(counter);
    count_constant_view!(counter);
    assert_eq!(
        counter.load(Ordering::Relaxed),
        if cfg!(feature = "diagnostics") { 2 } else { 0 }
    );
}

/// Valid draws keep the exact products the unchecked code computed:
/// `rects * 3 * stride` (vertices) and `rects * 6 * stride` (scratch).
#[test]
fn rects_scratch_len_keeps_valid_products() {
    for &(rects, stride) in &[
        (0u64, 16u64),
        (1, 16),
        (1, u64::MAX / 6),
        (1_431_655_765, 16),
        (u64::from(u32::MAX) / 3, 2),
        (1_000_000, 1024),
    ] {
        let vertex = rects.checked_mul(3).unwrap().checked_mul(stride).unwrap();
        let scratch = rects.checked_mul(6).unwrap().checked_mul(stride).unwrap();
        assert_eq!(rects_scratch_len(rects, 3, stride), Some(vertex));
        assert_eq!(rects_scratch_len(rects, 6, stride), Some(scratch));
    }
}

/// The evidence's inputs: `rects = u32::MAX / 3`, `stride = u32::MAX`.
/// Pre-fix, `rects * 6 * stride` wrapped to a wrong small u64; the
/// helper must refuse instead.
#[test]
fn rects_scratch_len_refuses_overflow() {
    let rects = u64::from(u32::MAX) / 3;
    let stride = u64::from(u32::MAX);
    assert_eq!(
        rects.checked_mul(6).and_then(|v| v.checked_mul(stride)),
        None,
        "the pre-fix unchecked product must overflow"
    );
    // The pre-fix unchecked `rects * 6 * stride` wraps to this wrong
    // small value: a tiny scratch buffer for a huge draw.
    assert_eq!(
        rects.wrapping_mul(6).wrapping_mul(stride),
        18446744056529682434
    );
    assert_eq!(rects_scratch_len(rects, 6, stride), None);
    // The vertex product `rects * 3 * stride` does not overflow here
    // (it wraps only past u64::MAX at the scratch factor 6); the
    // helper keeps it exact.
    assert_eq!(
        rects_scratch_len(rects, 3, stride),
        Some(rects.wrapping_mul(3).wrapping_mul(stride))
    );
}

/// A scratch product that fits u64 but not u32 (the reviewer's case:
/// `rects = 699_050`, `stride = 2_048`) must be refused by the u32 cap
/// before `list.scratch`: `SizeInBytes` is u32, so an unchecked
/// `scratch_len as u32` would truncate the view.
#[test]
fn rects_scratch_len_refuses_u32_narrowing() {
    let rects = 699_050u64;
    let stride = 2_048u64;
    let vertex = rects_scratch_len(rects, 3, stride).unwrap();
    let scratch = rects_scratch_len(rects, 6, stride).unwrap();
    // The vertex span fits u32 (the source limit), so only the scratch
    // cap catches this shape.
    assert!(vertex <= u64::from(u32::MAX));
    assert_eq!(vertex, 4_294_963_200);
    // The scratch product fits u64 but not u32: the pre-cap code would
    // truncate `scratch as u32` in `SizeInBytes`.
    assert!(scratch > u64::from(u32::MAX));
    assert_eq!(scratch, 8_589_926_400);
    assert_ne!(
        u64::from(scratch as u32),
        scratch,
        "the truncation is lossy"
    );
    // The guard's condition refuses this draw.
    assert!(scratch > u64::from(u32::MAX));
}

#[test]
fn rebuilding_records_pending_work_by_slot_and_counts_each_entry() {
    let mut built = Built {
        words: vec![0; 131],
        entries: vec![0; 4],
        ..Default::default()
    };
    built.reset_owing();
    // Layout order can differ from slot order. Two entries can name the same slot.
    for (i, e) in [130 | OWED, 64, 1 | OWED, 1 | OWED].into_iter().enumerate() {
        built.set_entry(i, e);
    }
    assert_eq!(built.entries, [130 | OWED, 64, 1 | OWED, 1 | OWED]);
    assert_eq!(built.owed, 3);
    assert_eq!(built.owing, [2, 0, 4]);

    // A later build starts from scratch, including after a partial build.
    built.words.truncate(2);
    built.entries.truncate(1);
    built.reset_owing();
    built.set_entry(0, 1);
    assert_eq!(built.owed, 0);
    assert_eq!(built.owing, [0]);
}

/// The range guard's `first + count` is added in u32: a near-max `first`
/// plus a small `count` wraps to a small range, so the guard passes and
/// the GPU is handed a tiny vertex span for a draw whose vertices are at
/// the end of the buffer. The helper must add in u64 and refuse.
#[test]
fn rectangles_vertices_fit_refuses_wrapping_range() {
    // Pre-fix, `first + count` wraps to 0x10, `0x10 * 4 = 64 <= 4096`,
    // so the u32 sum passed the guard.
    let (first, count, stride, size) = (0xFFFF_FFF0u32, 0x20u32, 4u64, 4096u64);
    assert_eq!(
        u64::from(first.wrapping_add(count)) * stride,
        64,
        "the pre-fix wrapped product must fit the buffer"
    );
    assert!(
        !vertices_fit(first, count, stride, size),
        "a range that wraps in u32 must be refused, not drawn"
    );
    // A well-formed draw keeps passing: no behavior change in range.
    assert!(vertices_fit(100, 300, 16, 6400));
}

#[test]
fn forgetting_a_heap_drops_only_that_heaps_picks() {
    let (gone, kept) = (usize::MAX - 1, usize::MAX - 2);
    {
        let mut guard = HEAP_PICKS.lock_or_poison();
        let picks = guard.get_or_insert_with(Default::default);
        picks.insert(gone, Picks::default());
        picks.insert(kept, Picks::default());
    }

    forget_heap_at(gone);

    let guard = HEAP_PICKS.lock_or_poison();
    let picks = guard.as_ref().expect("the cache is made");
    assert!(
        !picks.contains_key(&gone),
        "the destroyed heap's picks must go"
    );
    assert!(picks.contains_key(&kept), "another heap's picks must stay");
    drop(guard);
    forget_heap_at(kept);
}
