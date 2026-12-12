use super::*;

#[test]
fn range_set_inline_and_overflow_contains_and_meets() {
    let set: RangeSet<2> = RangeSet::new();
    assert!(!set.contains(0x1000, 0x100));
    assert!(!set.meets(0x1000, 0x100));

    assert!(set.add(0x1000, 0x1000));
    // Duplicate or sub-range must be ignored.
    assert!(!set.add(0x1200, 0x400));
    assert_eq!(set.count.load(Relaxed), 1);

    assert!(set.contains(0x1000, 0x1000));
    assert!(set.contains(0x1FFF, 0));
    assert!(!set.contains(0x2000, 0));
    assert!(!set.contains(0x1800, 0x1000));
    assert!(set.meets(0x1800, 0x1000));
    assert!(set.meets(0x0800, 0x0801));
    assert!(!set.meets(0x0800, 0x0800));

    // Fill second inline slot and spill a third into overflow.
    assert!(set.add(0x4000, 0x1000));
    assert!(set.add(0x8000, 0x2000));
    assert_eq!(set.count.load(Relaxed), 3);
    assert!(!set.add(0x8100, 0x100));

    assert!(set.contains(0x4000, 0x100));
    assert!(set.contains(0x8000, 0x2000));
    assert!(set.meets(0x9FFF, 0x100));
    assert!(!set.meets(0xA000, 0x100));

    // Near usize::MAX must saturate cleanly without overflow.
    assert!(set.add(usize::MAX - 0xFF, 0x100));
    assert!(set.contains(usize::MAX - 0xFF, 0xFF));
    assert!(!set.contains(usize::MAX - 0x100, 0x100));
}

#[test]
fn range_set_concurrent_publish_and_overflow_stress() {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    const ROUNDS: usize = 32;
    const WRITERS: usize = 2;
    const READERS: usize = 4;
    // Exceeds HEAP_INLINE (8) so every round crosses the inline-to-overflow boundary.
    const TOTAL: usize = HEAP_INLINE * 3;
    const STRIDE: usize = 0x10_0000;
    const LEN: usize = 0x1000;

    for _ in 0..ROUNDS {
        let set: RangeSet<HEAP_INLINE> = RangeSet::new();
        let published: [AtomicBool; TOTAL] = [const { AtomicBool::new(false) }; TOTAL];
        let done = AtomicBool::new(false);
        let writers_done = AtomicUsize::new(0);
        let start = Barrier::new(WRITERS + READERS);

        let (set_ref, published_ref, done_ref, writers_done_ref, start_ref) =
            (&set, &published, &done, &writers_done, &start);

        std::thread::scope(|s| {
            for r in 0..READERS {
                s.spawn(move || {
                    let mut seen = [false; TOTAL];
                    start_ref.wait();
                    let mut iter = 0usize;
                    loop {
                        let finished = done_ref.load(Acquire);
                        // Low address below all ranges catches torn `(0, end)` slot visibility.
                        assert!(!set_ref.contains(0x1000, 0x100));
                        assert!(!set_ref.meets(0x1000, 0x100));

                        for k in 0..TOTAL {
                            let base = (k + 1) * STRIDE;
                            let gap = base + LEN + 0x1000;
                            assert!(!set_ref.contains(gap, 0x100));
                            assert!(!set_ref.meets(gap, 0x100));

                            let was_published = published_ref[k].load(Acquire);
                            let has = set_ref.contains(base, LEN);
                            let touches = set_ref.meets(base + LEN / 2, LEN);
                            if was_published {
                                assert!(has, "published range {k} missing from contains");
                                assert!(touches, "published range {k} missing from meets");
                            }
                            if seen[k] {
                                assert!(has, "previously visible range {k} disappeared");
                            }
                            if has {
                                seen[k] = true;
                                // Exact boundaries must never be torn.
                                assert!(set_ref.contains(base, 0));
                                assert!(set_ref.contains(base + LEN - 1, 0));
                                assert!(!set_ref.contains(base + LEN, 0));
                                assert!(!set_ref.meets(base - 0x100, 0x100));
                            }
                        }

                        iter += 1;
                        if finished && iter > 2 {
                            break;
                        }
                        if (iter + r).is_multiple_of(8) {
                            std::thread::yield_now();
                        }
                    }
                    assert!(seen.iter().all(|&ok| ok));
                });
            }

            for w in 0..WRITERS {
                s.spawn(move || {
                    start_ref.wait();
                    for k in (w..TOTAL).step_by(WRITERS) {
                        let base = (k + 1) * STRIDE;
                        assert!(set_ref.add(base, LEN));
                        // Duplicate/sub-range insert under contention must be a no-op.
                        assert!(!set_ref.add(base + 0x100, 0x200));
                        published_ref[k].store(true, Release);
                    }
                    if writers_done_ref.fetch_add(1, Release) + 1 == WRITERS {
                        done_ref.store(true, Release);
                    }
                });
            }
        });

        assert_eq!(set.count.load(Acquire), TOTAL);
        for k in 0..TOTAL {
            let base = (k + 1) * STRIDE;
            assert!(set.contains(base, LEN));
            assert!(set.meets(base + LEN - 1, 0x100));
            assert!(!set.contains(base + LEN, 1));
        }
    }
}

#[test]
fn untake_clears_any_taken_when_last_buffer_released() {
    let base = 0x5555_0000_0000usize;
    assert!(take(base, 0x1000));
    assert!(ANY_TAKEN.load(Acquire));
    assert!(in_taken(base, 0x1000));
    assert!(touches_taken(base + 0x800, 0x1000));
    assert!(untake(base));
    assert!(!in_taken(base, 0x1000));
    assert!(!touches_taken(base, 0x1000));
    // (Not that `ANY_TAKEN` is clear: other tests of this binary take and
    // untake buffers of their own meanwhile.)
}

#[test]
fn owned_index_pool_taken_and_bounds_exactness() {
    let idx = OwnedIndex::new();
    let mut reference: BTreeMap<usize, (usize, Owner)> = BTreeMap::new();

    let check_all = |idx: &OwnedIndex, reference: &BTreeMap<usize, (usize, Owner)>| {
        let probes = [
            (0x0000usize, 0x100usize),
            (0x0FFF, 1),
            (0x1000, 0),
            (0x1000, 0x1000),
            (0x1800, 0x1000),
            (0x2000, 0),
            (0x2000, 0x1000),
            (0x2800, 0x1000),
            (0x3000, 0x1000),
            (0x4000, 0x1000),
            (0x4FFF, 1),
            (0x5000, 0x1000),
            (0x5800, 0x0800),
            (0x5800, 0x0801),
            (0x6000, 0x1000),
            (0x7000, 0x1000),
            (0x8000, 0x1000),
            (usize::MAX - 0x10, 0x10),
            (usize::MAX - 1, 1),
            (usize::MAX, 0),
            (usize::MAX, 1),
        ];
        for &(at, len) in &probes {
            let end = at.saturating_add(len.max(1));
            let ref_owned = reference
                .range(..=at)
                .next_back()
                .is_some_and(|(_, v)| end <= v.0);
            let ref_touches_owned = meeting(reference, at, end).next().is_some();
            let ref_touches_taken = meeting(reference, at, end).any(|r| r.2 == Owner::Taken);
            let ref_in_taken = reference
                .range(..=at)
                .next_back()
                .is_some_and(|(_, v)| end <= v.0 && v.1 == Owner::Taken);
            let ref_taken_meeting: Vec<usize> = meeting(reference, at, end)
                .filter(|r| r.2 == Owner::Taken)
                .map(|r| r.0)
                .collect();
            let ref_pool_of = reference
                .range(..=at)
                .next_back()
                .filter(|(_, v)| v.1 == Owner::Pool && at < v.0)
                .map(|(&s, v)| (s, v.0));

            assert_eq!(idx.owned(at, len), ref_owned, "owned({at:#x}, {len:#x})");
            assert_eq!(
                idx.touches_owned(at, len),
                ref_touches_owned,
                "touches_owned({at:#x}, {len:#x})"
            );
            assert_eq!(
                idx.touches_taken(at, len),
                ref_touches_taken,
                "touches_taken({at:#x}, {len:#x})"
            );
            assert_eq!(
                idx.in_taken(at, len),
                ref_in_taken,
                "in_taken({at:#x}, {len:#x})"
            );
            assert_eq!(
                idx.taken_meeting(at, len),
                ref_taken_meeting,
                "taken_meeting({at:#x}, {len:#x})"
            );
            assert_eq!(idx.pool_range_of(at), ref_pool_of, "pool_range_of({at:#x})");
        }
        let ref_pools: Vec<(usize, usize)> = reference
            .iter()
            .filter(|(_, v)| v.1 == Owner::Pool)
            .map(|(&s, v)| (s, v.0))
            .collect();
        assert_eq!(idx.pool_ranges(), ref_pools);
    };

    // 1. Empty table.
    check_all(&idx, &reference);

    // 2. Single alias pool [0x5000, 0x8000).
    {
        let mut t = idx.write();
        t.map.insert(0x5000, (0x8000, Owner::Pool));
        t.recompute_bounds();
        idx.fast.publish(&t);
        reference.insert(0x5000, (0x8000, Owner::Pool));
    }
    check_all(&idx, &reference);

    // 3. Single taken buffer adjacent to nothing [0x2000, 0x3000) — gap [0x3000, 0x5000) stays lock-free.
    {
        let mut t = idx.write();
        assert!(t.insert_taken(0x2000, 0x3000));
        assert!(!t.insert_taken(0x2800, 0x3800)); // overlapping rejected
        idx.fast.publish(&t);
        reference.insert(0x2000, (0x3000, Owner::Taken));
    }
    check_all(&idx, &reference);

    // 4. Multiple taken buffers, including one adjacent to the pool and one at usize::MAX.
    for &(s, e) in &[
        (0x1000, 0x2000),
        (0x4000, 0x5000),
        (usize::MAX - 0x10, usize::MAX),
    ] {
        {
            let mut t = idx.write();
            assert!(t.insert_taken(s, e));
            idx.fast.publish(&t);
        }
        reference.insert(s, (e, Owner::Taken));
        check_all(&idx, &reference);
    }

    // 5. Cut the pool in the middle -> pool_count == 2.
    {
        let mut t = idx.write();
        t.map.remove(&0x5000);
        t.map.insert(0x5000, (0x6000, Owner::Pool));
        t.map.insert(0x7000, (0x8000, Owner::Pool));
        t.recompute_bounds();
        idx.fast.publish(&t);
        reference.remove(&0x5000);
        reference.insert(0x5000, (0x6000, Owner::Pool));
        reference.insert(0x7000, (0x8000, Owner::Pool));
    }
    check_all(&idx, &reference);

    // 6. Remove taken buffers in min -> max -> middle -> last order to exercise bound recomputation.
    for start in [0x1000, usize::MAX - 0x10, 0x2000, 0x4000] {
        {
            let mut t = idx.write();
            assert!(t.remove_taken(start).is_some());
            idx.fast.publish(&t);
        }
        reference.remove(&start);
        check_all(&idx, &reference);
    }
    // Removing a Pool key as Taken must fail.
    {
        let mut t = idx.write();
        assert!(t.remove_taken(0x5000).is_none());
        assert_eq!(t.taken_count, 0);
        assert_eq!(t.taken_min, usize::MAX);
        assert_eq!(t.taken_max, 0);
    }
    check_all(&idx, &reference);
}

#[test]
fn owned_index_concurrent_seqlock_stress() {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    const READERS: usize = 4;
    const ITERS: usize = 2_000;
    const POOL_BASE: usize = 0x5000_0000;
    const POOL_END: usize = 0x6000_0000;
    const GAP_ADDR: usize = 0x3000_0000;

    let idx = OwnedIndex::new();
    {
        let mut t = idx.write();
        t.map.insert(POOL_BASE, (POOL_END, Owner::Pool));
        t.recompute_bounds();
        idx.fast.publish(&t);
    }

    let done = AtomicBool::new(false);
    let start = Barrier::new(READERS + 1);
    let (idx_ref, done_ref, start_ref) = (&idx, &done, &start);

    std::thread::scope(|s| {
        for r in 0..READERS {
            s.spawn(move || {
                start_ref.wait();
                let mut n = 0usize;
                while !done_ref.load(Acquire) || n < 64 {
                    // Permanent pool must never disappear or look taken.
                    assert!(idx_ref.owned(POOL_BASE + 0x1000, 0x1000));
                    assert!(idx_ref.touches_owned(POOL_END - 0x10, 0x100));
                    assert_eq!(
                        idx_ref.pool_range_of(POOL_BASE + 0x2000),
                        Some((POOL_BASE, POOL_END))
                    );
                    assert!(!idx_ref.touches_taken(POOL_BASE, 0x1000));
                    assert!(!idx_ref.in_taken(POOL_BASE, 0x1000));

                    // Permanent unowned gap between taken buffers and pool must stay clear.
                    assert!(!idx_ref.owned(GAP_ADDR, 0x1000));
                    assert!(!idx_ref.touches_owned(GAP_ADDR, 0x1000));
                    assert!(!idx_ref.touches_taken(GAP_ADDR, 0x1000));
                    assert!(idx_ref.pool_range_of(GAP_ADDR).is_none());

                    // Probing dynamic taken region must never panic or return inconsistent states.
                    let addr = 0x1000_0000 + ((n + r) & 31) * 0x1_0000;
                    let in_t = idx_ref.in_taken(addr, 0x1000);
                    if in_t {
                        assert!(idx_ref.pool_range_of(addr).is_none());
                    }
                    n += 1;
                }
            });
        }

        s.spawn(move || {
            start_ref.wait();
            for step in 0..ITERS {
                let slot = step & 31;
                let base = 0x1000_0000 + slot * 0x1_0000;
                {
                    let mut t = idx_ref.write();
                    if t.map.contains_key(&base) {
                        assert!(t.remove_taken(base).is_some());
                    } else {
                        assert!(t.insert_taken(base, base + 0x4000));
                    }
                    idx_ref.fast.publish(&t);
                }
            }
            done_ref.store(true, Release);
        });
    });
}

#[test]
fn exec_read_and_graphics_heap_snapshots_match_slow_path() {
    let make_region = |base: usize, len: usize, flags: u64, protect: u32| Region {
        base,
        len,
        kind: 0,
        flags,
        protect,
        #[cfg(feature = "diagnostics")]
        counts: [const { AtomicU64::new(0) }; COUNTS],
    };

    // Case 1: unshadowed execute-read reservation nested inside a larger outer graphics-heap placeholder.
    let regions = vec![
        make_region(0x1000_0000, 0x1000_0000, GRAPHICS_HEAP, 0x2004),
        make_region(
            0x1200_0000,
            0x0100_0000,
            GRAPHICS_HEAP,
            GPU_EXECUTE_READ | 0x404,
        ),
        make_region(0x2000_0000, 0x0400_0000, GRAPHICS_HEAP, 0x2004), // adjacent to first!
        make_region(0x3000_0000, 0x0200_0000, GRAPHICS_HEAP, 0x2004), // disjoint run
        make_region(0x4000_0000, 0x0200_0000, 0x183, 0x22004),        // non-graphics heap
    ];
    let exec_snap: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();
    let gfx_snap: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();
    publish_exec_read(&exec_snap, &regions);
    publish_graphics_heap(&gfx_snap, &regions);

    assert_eq!(exec_snap.count.load(Acquire), 1);
    assert_eq!(
        gfx_snap.copy_u64(),
        Some(vec![(0x1000_0000, 0x2400_0000), (0x3000_0000, 0x3200_0000)])
    );

    for &(at, len) in &[
        (0x0FFF_FFFFusize, 1usize),
        (0x1000_0000, 0x100),
        (0x11FF_FFFF, 2),
        (0x1200_0000, 0),
        (0x1200_0000, 0x0100_0000),
        (0x1200_0000, 0x0100_0001),
        (0x12FF_FFFF, 0),
        (0x1300_0000, 0),
        (0x1FFF_F000, 0x2000),
        (0x23FF_F000, 0x2000),
        (0x3000_0000, 0x0200_0000),
        (0x4000_0000, 0x1000),
        (usize::MAX, 1),
    ] {
        let end = at.saturating_add(len.max(1));
        assert_eq!(
            exec_snap.contains_range(at, end, true),
            Some(in_execute_read_slow(&regions, at, end)),
            "exec_read({at:#x}, {len:#x})"
        );
        // Compare graphics heap snapshot against slow merge algorithm.
        let mut gh: Vec<(usize, usize)> = regions
            .iter()
            .filter(|r| r.flags == GRAPHICS_HEAP)
            .map(|r| (r.base, r.len))
            .collect();
        gh.sort_unstable();
        let mut reached = at;
        for (b, n) in gh {
            if b <= reached && b.saturating_add(n) > reached {
                reached = b.saturating_add(n);
            }
        }
        let slow_gfx = reached >= end;
        let fast_gfx = if at >= end {
            true
        } else {
            gfx_snap.contains_range(at, end, false).unwrap()
        };
        assert_eq!(fast_gfx, slow_gfx, "graphics_heap({at:#x}..{end:#x})");
    }

    // Case 2: smaller nested non-execute-read reservation shadows execute-read -> must mark overflow.
    let mut shadowed = regions;
    shadowed.push(make_region(0x1210_0000, 0x0010_0000, GRAPHICS_HEAP, 0x2004));
    publish_exec_read(&exec_snap, &shadowed);
    assert_eq!(exec_snap.count.load(Acquire), usize::MAX);
    assert_eq!(
        exec_snap.contains_range(0x1200_0000, 0x1200_0100, true),
        None
    );

    // Case 3: equal-length overlapping reservation shadows execute-read -> must mark overflow.
    let mut equal_overlap = vec![
        make_region(0x5000_0000, 0x1000, GRAPHICS_HEAP, GPU_EXECUTE_READ),
        make_region(0x5000_0800, 0x1000, GRAPHICS_HEAP, 0x2004),
    ];
    publish_exec_read(&exec_snap, &equal_overlap);
    assert_eq!(exec_snap.count.load(Acquire), usize::MAX);
    equal_overlap.pop();
    publish_exec_read(&exec_snap, &equal_overlap);
    assert_eq!(exec_snap.count.load(Acquire), 1);
    assert_eq!(
        exec_snap.contains_range(0x5000_0000, 0x5000_1000, true),
        Some(true)
    );

    // Case 4: > INLINE disjoint graphics-heap runs -> must mark overflow cleanly.
    let many_gfx: Vec<Region> = (0..=HEAP_INLINE)
        .map(|i| make_region((i + 1) * 0x1000_0000, 0x1000, GRAPHICS_HEAP, 0x2004))
        .collect();
    publish_graphics_heap(&gfx_snap, &many_gfx);
    assert_eq!(gfx_snap.count.load(Acquire), usize::MAX);
    assert_eq!(
        gfx_snap.contains_range(0x1000_0000, 0x1000_0100, false),
        None
    );
    assert_eq!(gfx_snap.copy_u64(), None);
}

#[test]
fn range_snapshot_concurrent_publish_never_tears() {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    const READERS: usize = 4;
    let snap: RangeSnapshot<4> = RangeSnapshot::new();
    let set_a = [(0x1000usize, 0x2000usize), (0x3000, 0x4000)];
    let set_b = [
        (0x5000usize, 0x6000usize),
        (0x7000, 0x8000),
        (0x9000, 0xA000),
    ];
    snap.publish(Some(&set_a));

    let done = AtomicBool::new(false);
    let start = Barrier::new(READERS + 1);
    let (snap_ref, done_ref, start_ref) = (&snap, &done, &start);

    std::thread::scope(|s| {
        for _ in 0..READERS {
            s.spawn(move || {
                start_ref.wait();
                while !done_ref.load(Acquire) {
                    if let Some(runs) = snap_ref.copy_u64() {
                        let is_a = runs == [(0x1000, 0x2000), (0x3000, 0x4000)];
                        let is_b = runs == [(0x5000, 0x6000), (0x7000, 0x8000), (0x9000, 0xA000)];
                        assert!(is_a || is_b, "torn RangeSnapshot observed: {runs:?}");
                    }
                    if let Some(hit_gap) = snap_ref.contains_range(0x2400, 0x2500, true) {
                        assert!(!hit_gap);
                    }
                }
            });
        }
        s.spawn(move || {
            start_ref.wait();
            for i in 0..5_000usize {
                match i % 3 {
                    0 => snap_ref.publish(Some(&set_a)),
                    1 => snap_ref.publish(Some(&set_b)),
                    _ => snap_ref.publish(None),
                }
            }
            snap_ref.publish(Some(&set_a));
            done_ref.store(true, Release);
        });
    });
    assert_eq!(
        snap.copy_u64(),
        Some(vec![(0x1000, 0x2000), (0x3000, 0x4000)])
    );
}
