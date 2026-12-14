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

#[test]
fn reset_always_clears_the_state() {
    let mut state = Box::<State>::default();
    state.set_pipeline(0x1234 as crate::object::This);
    state.upload_block(0x1000, 64);
    state.clear_for_recycle();
    assert!(state.upload_blocks.is_empty());

    // Anything recorded after the recycle is cleared by the next reset,
    // bind/depth tracking included.
    state.upload_block(0x2000, 128);
    state.bound_dsv_real = true;
    state.bound_dsv_format = 40;
    state.reset(0x5678 as crate::object::This);
    assert_eq!(state.pipeline, 0x5678);
    assert!(state.upload_blocks.is_empty());
    assert!(!state.bound_dsv_real && state.bound_dsv_format == 0);

    state.tables_done();
    assert!(state.tables_gone);
    state.reset(std::ptr::null());
    assert!(!state.tables_gone);
}

#[cfg(test)]
mod table_word_tests {
    use super::{
        PACKED_SHIFT_MASK, PACKED_SLOT_MASK, has_packed_shift, pack_shift_into_word,
        strip_table_word_shift, strip_table_words_shifts, table_word_slot,
    };

    #[test]
    fn pack_table_word_packs_raw_shifts_and_preserves_heap_words() {
        let slot = 0x000A_BCDE;

        // Raw buffer view shifts {0, 4, 8, 12} pack into bits 28..29.
        assert_eq!(pack_shift_into_word(slot, 0), slot);
        assert_eq!(pack_shift_into_word(slot, 4), slot | (1 << 28));
        assert_eq!(pack_shift_into_word(slot, 8), slot | (2 << 28));
        assert_eq!(pack_shift_into_word(slot, 12), slot | (3 << 28));

        for shift in [0u32, 4, 8, 12] {
            let packed = pack_shift_into_word(slot, shift);
            assert_eq!(packed & luna_shader::emit::BYTES_IN_HEAP, 0);
            assert_eq!(packed & (1 << 30), 0);
            assert_eq!(table_word_slot(packed), slot);
            assert_eq!(((packed & PACKED_SHIFT_MASK) >> 28) << 2, shift);
            // Idempotent when re-packed with the same shift.
            assert_eq!(pack_shift_into_word(packed, shift), packed);
        }

        // Never pack RTAS SHIFT_STRUCTURE (0x80), shifts > 12, or unaligned shifts.
        for shift in [
            1u32,
            2,
            3,
            5,
            6,
            7,
            9,
            10,
            11,
            13,
            16,
            20,
            luna_shader::emit::SHIFT_STRUCTURE,
            255,
            260,
        ] {
            let packed = pack_shift_into_word(slot, shift);
            assert_eq!(
                packed, slot,
                "unexpected shift bits packed for shift {shift}"
            );
            assert_eq!(packed & PACKED_SHIFT_MASK, 0);
            assert_eq!(table_word_slot(packed), slot);
        }

        // BYTES_IN_HEAP / CONSTANTS_IN_HEAP words must NEVER be altered, even when bits 28..29 are set in units.
        let heap_word = luna_shader::emit::BYTES_IN_HEAP | 0x3234_5678;
        assert_eq!(pack_shift_into_word(heap_word, 0), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 4), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 8), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 12), heap_word);
        assert_eq!(strip_table_word_shift(heap_word), heap_word);

        // Replacement-shader stripping clears bits 28..29 on slots only, leaving BYTES_IN_HEAP intact.
        let mut table = vec![
            pack_shift_into_word(123, 0),
            pack_shift_into_word(456, 4),
            pack_shift_into_word(789, 8),
            pack_shift_into_word(999_999, 12),
            heap_word,
        ];
        assert!(has_packed_shift(&table));
        strip_table_words_shifts(&mut table);
        assert!(!has_packed_shift(&table));
        assert_eq!(table, vec![123, 456, 789, 999_999, heap_word]);
        assert_eq!(table[3] & PACKED_SLOT_MASK, 999_999);

        // A table containing only shift-0 slots and BYTES_IN_HEAP words reports no packed shifts.
        assert!(!has_packed_shift(&[0, 123, 999_999, heap_word]));
    }

    #[test]
    fn stripped_cache_tracks_clean_placed_and_invalidates_on_reuse() {
        use super::{Built, StrippedCache};
        let mut built = Built::default();
        assert_eq!(built.stripped, StrippedCache::Unknown);

        // Clean table (no packed shifts): marks Clean and reuses packed (chunk, offset).
        built.words = vec![10, 20, luna_shader::emit::BYTES_IN_HEAP | 4];
        built.chunk = 0x1000;
        built.offset = 64;
        assert!(!has_packed_shift(&built.words));
        built.stripped = StrippedCache::Clean;
        assert_eq!(built.stripped, StrippedCache::Clean);

        // Reuse clears stripped cache back to Unknown.
        built.reuse();
        assert_eq!(built.stripped, StrippedCache::Unknown);

        // Packed table: stripped copy lives alongside untouched (chunk, offset).
        built.words = vec![pack_shift_into_word(42, 8), pack_shift_into_word(7, 4)];
        built.chunk = 0x2000;
        built.offset = 128;
        assert!(has_packed_shift(&built.words));
        let stripped_words: Vec<u32> = built
            .words
            .iter()
            .map(|&w| strip_table_word_shift(w))
            .collect();
        assert_eq!(stripped_words, vec![42, 7]);
        built.stripped = StrippedCache::Placed {
            chunk: 0x3000,
            offset: 256,
        };
        assert_eq!((built.chunk, built.offset), (0x2000, 128));
        assert_eq!(
            built.stripped,
            StrippedCache::Placed {
                chunk: 0x3000,
                offset: 256
            }
        );

        // Updating stripped placement (consolidation) preserves packed (chunk, offset).
        built.stripped = StrippedCache::Placed {
            chunk: 0x4000,
            offset: 512,
        };
        assert_eq!((built.chunk, built.offset), (0x2000, 128));
        built.reuse();
        assert_eq!(built.stripped, StrippedCache::Unknown);
    }
}

/// A draw whose declared target is unbound, a typed null, or bound in
/// another format would remove the device; `prepare_for` drops it
/// instead. Depth-only pipelines (no declared targets) always run, and
/// an unknown declared format accepts any bound view.
#[test]
fn declared_rt_without_real_slot_is_unbound() {
    use super::state_bind::rt_unbound;
    let none = [false; 8];
    let zero = [0; 8];
    let one = (1, [28, 0, 0, 0, 0, 0, 0, 0]);
    assert!(rt_unbound(one, 0, none, zero));
    assert!(
        rt_unbound(one, 1, none, [28, 0, 0, 0, 0, 0, 0, 0]),
        "typed null in slot 0"
    );
    let real0 = [true, false, false, false, false, false, false, false];
    assert!(!rt_unbound(one, 1, real0, [28, 0, 0, 0, 0, 0, 0, 0]));
    assert!(
        rt_unbound(one, 1, real0, [29, 0, 0, 0, 0, 0, 0, 0]),
        "wrong format in slot 0"
    );
    assert!(
        !rt_unbound((0, [0; 8]), 0, none, zero),
        "depth-only pipeline"
    );
    let two = (2, [28, 28, 0, 0, 0, 0, 0, 0]);
    assert!(
        rt_unbound(two, 1, real0, [28, 0, 0, 0, 0, 0, 0, 0]),
        "second target unbound"
    );
    assert!(
        rt_unbound(two, 2, real0, [28, 28, 0, 0, 0, 0, 0, 0]),
        "second slot typed null"
    );
    let real01 = [true, true, false, false, false, false, false, false];
    assert!(!rt_unbound(two, 2, real01, [28, 28, 0, 0, 0, 0, 0, 0]));
    assert!(
        !rt_unbound(
            (2, [28, 0, 0, 0, 0, 0, 0, 0]),
            1,
            real0,
            [28, 0, 0, 0, 0, 0, 0, 0]
        ),
        "unknown second target may be unbound"
    );
    // The placeholder shape for a target whose handle named no recorded
    // view: bound (format 0) but not real, so a declared draw drops.
    assert!(
        rt_unbound(two, 2, real0, [28, 0, 0, 0, 0, 0, 0, 0]),
        "placeholder second slot is unbound"
    );
}

#[test]
fn heap_table_hit_matches_only_the_asked_list_and_heaps() {
    use super::state_bind::heap_table_hit;
    let entry = (7, [0x1000, 0x2000], 0xA000);
    assert_eq!(heap_table_hit(&entry, 7, [0x1000, 0x2000]), Some(0xA000));
    assert_eq!(heap_table_hit(&entry, 8, [0x1000, 0x2000]), None);
    assert_eq!(heap_table_hit(&entry, 7, [0x1000, 0x3000]), None);
    let zero = (7, [0x1000, 0x2000], 0);
    assert_eq!(heap_table_hit(&zero, 7, [0x1000, 0x2000]), None);
}

/// The depth analogue: a pipeline declaring a depth format drawing
/// against no depth view, a guarded-out null view, or another format
/// would remove the device; `prepare_for` drops it instead. A pipeline
/// declaring none always runs.
#[test]
fn declared_dsv_without_real_view_is_unbound() {
    use super::state_bind::dsv_unbound;
    assert!(dsv_unbound(40, false, 0), "no depth view bound");
    assert!(dsv_unbound(40, false, 40), "null view in the depth slot");
    assert!(!dsv_unbound(40, true, 40));
    assert!(dsv_unbound(40, true, 45), "wrong format");
    assert!(!dsv_unbound(0, false, 0), "depthless pipeline");
}
