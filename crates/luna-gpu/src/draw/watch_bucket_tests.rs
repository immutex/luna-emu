use super::*;

#[test]
fn picks_slots_meeting_matches_linear_reference() {
    let mut picks = Picks::default();
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Insert 600 slots across small, cross-bucket, and >4 MiB large watched ranges.
    for slot in 0..600u32 {
        let base = (next() % 64) << 19; // spans 0..32 MiB
        let len = match slot % 10 {
            0 => (5 + (next() % 8)) << 20,  // large > 4 MiB
            1 => (1 + (next() % 4)) << 20,  // multi-bucket <= 4 MiB
            _ => 64 + (next() % (1 << 19)), // small
        };
        picks.put(
            slot,
            Picked {
                copy: None,
                watch: (base, base + len),
                entry: None,
            },
        );
    }
    // Remove 150 slots to test unindexing.
    for slot in (0..600u32).step_by(4) {
        picks.take(slot);
    }
    // 200 randomized multi-range change queries compared against linear reference.
    for _ in 0..200 {
        let n_changes = 1 + (next() % 8) as usize;
        let mut raw = Vec::with_capacity(n_changes);
        for _ in 0..n_changes {
            let s = (next() % 64) << 19;
            let l = 1 + (next() % (6 << 20));
            raw.push((s, s + l));
        }
        let changes = joined(raw);
        let mut got = Vec::new();
        picks.slots_meeting(&changes, &mut got);
        got.sort_unstable();
        let mut expected = Vec::new();
        for (watch, at) in &picks.by_watch {
            if meets(&changes, *watch) {
                expected.extend(at.iter().copied());
            }
        }
        expected.sort_unstable();
        // Assert exact multiplicity (no dedup) so every matching watch is
        // proven to be emitted once, matching the linear scan and `why[2]`.
        assert_eq!(got, expected);
    }
}

#[test]
fn slots_meeting_dedups_multi_bucket_watch_across_multiple_changes() {
    let mut picks = Picks::default();
    // A 4 MiB watched range starting halfway into bucket 0 spans 5 buckets
    // (buckets 0..=4) while staying <= WATCH_LARGE.
    let watch = (512 << 10, (512 << 10) + WATCH_LARGE);
    for slot in 0..64u32 {
        picks.put(
            slot,
            Picked {
                copy: None,
                watch,
                entry: None,
            },
        );
    }
    // Five disjoint change intervals, one inside each spanned bucket.
    let changes = joined(vec![
        (600 << 10, 700 << 10),
        ((1 << 20) + 100, (1 << 20) + 200),
        ((2 << 20) + 100, (2 << 20) + 200),
        ((3 << 20) + 100, (3 << 20) + 200),
        ((4 << 20) + 100, (4 << 20) + 200),
    ]);
    let mut got = Vec::new();
    picks.slots_meeting(&changes, &mut got);
    assert_eq!(
        got.len(),
        64,
        "multi-bucket watch must be emitted once, not once per hit bucket/change"
    );
    let cap_after_first = picks.seen_watches.capacity();
    assert!(cap_after_first > 0);
    // Subsequent pass reuses `seen_watches` without growing/allocating anew.
    got.clear();
    picks.slots_meeting(&changes, &mut got);
    assert_eq!(got.len(), 64);
    assert_eq!(picks.seen_watches.capacity(), cap_after_first);
}

#[test]
fn table_gen_bumps_on_table_overwrite_and_resets_cleanly() {
    let mut s = State::default();
    assert_eq!(s.table_gen, [0, 0]);
    // Setting a table on graphics bumps graphics gen, not compute gen.
    s.set_table(false, 2, 0x1000, crate::tablefill::noted(0x1000));
    let g1 = s.table_gen[0];
    assert!(g1 > 0);
    assert_eq!(s.table_gen[1], 0);
    // Overwriting slot 2 with a view bumps graphics gen.
    s.set_view(false, 2, 0x2000, 64);
    let g2 = s.table_gen[0];
    assert!(g2 > g1);
    // Re-binding the old table handle over the view bumps graphics gen again.
    s.set_table(false, 2, 0x1000, crate::tablefill::noted(0x1000));
    let g3 = s.table_gen[0];
    assert!(g3 > g2);
    // Overwriting slot 2 with constants bumps graphics gen.
    s.set_constants(false, 2, &[1, 2], 0);
    assert!(s.table_gen[0] > g3);
    // Setting constants on an unrelated slot does NOT bump graphics gen.
    let g4 = s.table_gen[0];
    s.set_constants(false, 5, &[42], 0);
    assert_eq!(s.table_gen[0], g4);
    // Populate memo and verify `tables_done` clears it.
    s.stage_list_memo[0].plan_ptr = 0xDEAD;
    s.tables_done();
    assert_eq!(s.stage_list_memo[0].plan_ptr, 0);
}

#[test]
fn built_owes_any_distinguishes_read_vs_unread_owed_entries() {
    let mut built = Built::default();
    built.words.resize(130, 0);
    built.reset_owing();
    // Mark slots 5 and 70 as owed (simulating a persistent table with unread entries).
    built.note_owed(5 | OWED);
    built.note_owed(70 | OWED);
    assert_eq!(built.owed, 2);

    // Stage reading only slots 0..4 and pick 64 sees NO owed entries (cacheable for StageListMemo).
    let named_bits = [0b1111u64, 0u64, 0u64];
    let reads_clean = Reads {
        named: &[],
        bits: &named_bits,
        picks: &[64],
    };
    assert!(!built.owes_any(&reads_clean));

    // Stage reading slot 5 via named_bits sees an owed entry.
    let named_hit = [1u64 << 5, 0u64, 0u64];
    let reads_named = Reads {
        named: &[],
        bits: &named_hit,
        picks: &[],
    };
    assert!(built.owes_any(&reads_named));

    // Stage reading slot 70 via dynamic picks sees an owed entry.
    let reads_pick = Reads {
        named: &[],
        bits: &[0u64],
        picks: &[70],
    };
    assert!(built.owes_any(&reads_pick));
}
