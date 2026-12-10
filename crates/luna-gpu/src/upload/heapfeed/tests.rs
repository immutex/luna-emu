use super::bindings::*;
use super::events::*;
use super::feed::*;
use super::fill::*;
use super::follow::*;
use super::pack::*;
use super::reads::*;
use super::reporting::*;
use super::written::*;
use super::*;

fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[test]
fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
    // Common no-overlap fast path: 0 heap allocation.
    let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
    let pieces: OutsidePieces = crate::regions::gaps(0x2000, 0x5000, &skip).collect();
    assert_eq!(pieces.spilled.capacity(), 0);
    assert_eq!(
        pieces.into_iter().collect::<Vec<_>>(),
        vec![(0x2000, 0x5000)]
    );

    // Empty range or fully skipped range.
    assert!(
        crate::regions::gaps(0x1200, 0x1800, &skip)
            .collect::<Vec<_>>()
            .is_empty()
    );
    assert!(
        crate::regions::gaps(0x3000, 0x3000, &skip)
            .collect::<Vec<_>>()
            .is_empty()
    );

    // Spill past OUTSIDE_INLINE (7 disjoint pieces).
    let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
    let got: Vec<_> = crate::regions::gaps(90, 230, &many_skip).collect();
    let expected = old_outside(90, 230, &many_skip);
    assert_eq!(got, expected);
    assert_eq!(got.len(), 7);

    // Randomized equivalence over 500 cases.
    let mut seed = 0xCAFE_BABE_1357_2468u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..500 {
        let mut skip = Vec::new();
        let mut cur = (next() % 40) as usize;
        let n = (next() % 10) as usize;
        for _ in 0..n {
            let len = 1 + (next() % 20) as usize;
            skip.push((cur, cur + len));
            cur += len + 1 + (next() % 20) as usize;
        }
        let from = (next() % 250) as usize;
        let to = from + (next() % 200) as usize;
        let pieces: OutsidePieces = crate::regions::gaps(from, to, &skip).collect();
        let got: Vec<_> = pieces.iter().copied().collect();
        let got_into: Vec<_> = pieces.into_iter().collect();
        let expected = old_outside(from, to, &skip);
        assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
        assert_eq!(got_into, expected);
    }
}

#[test]
fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
    // Touching arena cuts merge cleanly.
    assert_eq!(
        can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512),
        Some(768)
    );
    // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
    assert_eq!(
        can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16),
        None
    );
    // Destination gap -> no merge (never overwrites gap bytes).
    assert_eq!(
        can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256),
        None
    );
    // Overlapping / out-of-order destination -> no merge.
    assert_eq!(
        can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256),
        None
    );
    // Different staging arena -> no merge.
    assert_eq!(
        can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256),
        None
    );
    // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
    assert_eq!(
        can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256),
        None
    );
    // Piece count saturation guard.
    assert_eq!(
        can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256),
        None
    );

    // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
    struct FakeQueued {
        arena: Option<usize>,
        offset: u64,
        at: u64,
        len: u64,
        pieces: u32,
    }
    let mut q: Vec<FakeQueued> = Vec::new();
    let mut staging_offset = 0u64;
    let mut total_cuts = 0u32;
    for i in 0..200u64 {
        let len: u64 = if i % 11 == 0 { 20 } else { 256 };
        let at = if i % 25 == 0 {
            i * 1024
        } else {
            q.last().map_or(0, |p| p.at + p.len)
        };
        let offset = staging_offset;
        staging_offset += len.next_multiple_of(16);
        total_cuts += 1;
        if let Some(prev) = q.last_mut()
            && let Some(merged_len) = can_coalesce_span(
                prev.arena,
                prev.offset,
                prev.at,
                prev.len,
                prev.pieces,
                Some(0),
                offset,
                at,
                len,
            )
        {
            prev.len = merged_len;
            prev.pieces += 1;
        } else {
            q.push(FakeQueued {
                arena: Some(0),
                offset,
                at,
                len,
                pieces: 1,
            });
        }
    }
    assert!(
        q.len() < 40,
        "expected substantial coalescing, got {} entries from 200 cuts",
        q.len()
    );
    assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
}

#[test]
fn staging_taken_decremented_once_per_coalesced_cut() {
    // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
    // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
    // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
    struct Entry {
        arena: Option<usize>,
        offset: u64,
        at: u64,
        len: u64,
        pieces: u32,
    }

    let mut waiting = [0u32; 2];
    let mut cuts_per_arena = [0u32; 2];
    let mut standalone_cuts = 0u32;
    let mut arena_off = [0u64; 2];
    let mut queued: Vec<Entry> = Vec::new();

    let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
        let offset = match arena {
            Some(i) => {
                waiting[i] += 1;
                cuts_per_arena[i] += 1;
                let off = arena_off[i];
                arena_off[i] += len.max(1).next_multiple_of(16);
                off
            }
            None => {
                standalone_cuts += 1;
                0
            }
        };
        if let Some(prev) = queued.last_mut()
            && let Some(merged_len) = can_coalesce_span(
                prev.arena,
                prev.offset,
                prev.at,
                prev.len,
                prev.pieces,
                arena,
                offset,
                at,
                len,
            )
        {
            prev.len = merged_len;
            prev.pieces += 1;
        } else {
            queued.push(Entry {
                arena,
                offset,
                at,
                len,
                pieces: 1,
            });
        }
    };

    // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
    for i in 0..5u64 {
        push_cut(Some(0), 0x1000 + i * 256, 256);
    }
    // Standalone cut (`arena: None`) -> never merges.
    push_cut(None, 0x1500, 256);
    // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
    for i in 0..4u64 {
        push_cut(Some(1), 0x4000 + i * 512, 512);
    }
    // Non-16-aligned tail merges into the preceding aligned run, while the cut
    // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
    push_cut(Some(1), 0x4800, 20);
    push_cut(Some(1), 0x4814, 64);

    assert_eq!(queued.len(), 4);
    assert_eq!(queued[0].pieces, 5);
    assert_eq!(queued[1].pieces, 1);
    assert_eq!(queued[2].pieces, 5);
    assert_eq!(queued[3].pieces, 1);
    assert_eq!(waiting, [5, 6]);

    let mut taken_per_arena = [0u32; 2];
    let mut taken_none = 0u32;
    take_queued_pieces(
        &queued,
        |e| (e.arena, e.pieces),
        |arena| match arena {
            Some(i) => {
                assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                waiting[i] -= 1;
                taken_per_arena[i] += 1;
            }
            None => taken_none += 1,
        },
    );
    assert_eq!(waiting, [0, 0]);
    assert_eq!(taken_per_arena, cuts_per_arena);
    assert_eq!(taken_none, standalone_cuts);
}

#[test]
fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
    use std::sync::atomic::AtomicUsize;

    // Mirrors the exact `FEED` + `QUEUED` protocol:
    // - Producers hold mutex, either coalesce into `last_mut()` or push and
    //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
    // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
    //   and drain via `mem::take`.
    struct MockFeed {
        flag: AtomicBool,
        queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
    }

    let feed = Arc::new(MockFeed {
        flag: AtomicBool::new(false),
        queue: Mutex::new(Vec::new()),
    });
    let stop = Arc::new(AtomicBool::new(false));
    let drained_pieces = Arc::new(AtomicUsize::new(0));

    const PRODUCERS: usize = 4;
    const ITEMS_PER_PRODUCER: usize = 4_000;

    let mut consumers = Vec::new();
    for _ in 0..2 {
        let f = Arc::clone(&feed);
        let stop = Arc::clone(&stop);
        let drained = Arc::clone(&drained_pieces);
        consumers.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                if f.flag.load(Ordering::Acquire) {
                    let batch = {
                        let mut q = f.queue.lock().unwrap();
                        f.flag.store(false, Ordering::Release);
                        if q.is_empty() {
                            continue;
                        }
                        std::mem::take(&mut *q)
                    };
                    let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                    drained.fetch_add(pieces, Ordering::Relaxed);
                } else {
                    std::thread::yield_now();
                }
            }
        }));
    }

    let mut producers = Vec::new();
    for tid in 0..PRODUCERS {
        let f = Arc::clone(&feed);
        producers.push(std::thread::spawn(move || {
            for i in 0..ITEMS_PER_PRODUCER {
                let mut q = f.queue.lock().unwrap();
                let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                if let Some(prev) = q.last_mut()
                    && prev.0 + prev.1 == at
                {
                    prev.1 += 256;
                    prev.2 += 1;
                } else {
                    let was_empty = q.is_empty();
                    q.push((at, 256, 1));
                    if was_empty {
                        f.flag.store(true, Ordering::Release);
                    }
                }
            }
        }));
    }

    for p in producers {
        p.join().unwrap();
    }
    stop.store(true, Ordering::Release);
    for c in consumers {
        c.join().unwrap();
    }

    // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
    // `flag` MUST be true (never hidden behind `false`).
    if feed.flag.load(Ordering::Acquire) {
        let batch = {
            let mut q = feed.queue.lock().unwrap();
            feed.flag.store(false, Ordering::Release);
            std::mem::take(&mut *q)
        };
        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
        drained_pieces.fetch_add(pieces, Ordering::Relaxed);
    }

    assert!(
        feed.queue.lock().unwrap().is_empty(),
        "non-empty queue was hidden behind QUEUED == false"
    );
    assert!(!feed.flag.load(Ordering::Acquire));
    assert_eq!(
        drained_pieces.load(Ordering::Relaxed),
        PRODUCERS * ITEMS_PER_PRODUCER
    );
}

#[test]
fn pad_fill_only_inside_the_heap_and_outside_the_card_own() {
    let end = 0x2000;
    let own = [(0x1F80, 0x1FA0)];
    // 20 bytes at 0x1FE0: 12 of pad, inside the heap and clear of the card's own.
    assert_eq!(pad_fillable(20, 0x1FE0, end, &own), Some(12));
    // The pad may end exactly where the card's own begins...
    assert_eq!(pad_fillable(20, 0x1F74, end, &own), Some(12));
    // ...or begin exactly where it ends.
    assert_eq!(pad_fillable(20, 0x1FA0, end, &own), Some(12));
    // The pad [0x1F90, 0x1F9C) meets the card's own.
    assert_eq!(pad_fillable(20, 0x1F90, end, &own), None);
    // The pad [0x1FF8, 0x2004) is past the heap's end.
    assert_eq!(pad_fillable(20, 0x1FF8, end, &own), None);
    // On the piece's bound: no pad.
    assert_eq!(pad_fillable(32, 0x1FE0, end, &own), None);
    assert_eq!(pad_fillable(0, 0x1FE0, end, &own), None);
}

#[test]
fn gap_fill_only_aligned_arena_backed_small_gaps_inside_the_heap_and_outside_the_card_own() {
    let (start, end) = (0x1000, 0x10000);
    // 4096 bytes (the most): filled; one more: not.
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x2000, 0x100, start, end, &[]),
        Some(0x1000)
    );
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x2001, 0x100, start, end, &[]),
        None
    );
    // Not on the cut's bound: its cut is longer than the gap, so the pad
    // would lie over the next copy's destination (never filled).
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x1011, 0x100, start, end, &[]),
        None
    );
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x101F, 0x100, start, end, &[]),
        None
    );
    // The copy before the gap is a buffer of its own: nothing to coalesce with.
    assert_eq!(
        gap_fillable(None, 0x1000, 0x2000, 0x100, start, end, &[]),
        None
    );
    // The copy after the gap is a buffer of its own (over `ARENA_PIECE_MOST`): the gap cannot join it.
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x2000, (4 << 20) + 1, start, end, &[]),
        None
    );
    // At `ARENA_PIECE_MOST` it is still an arena piece: filled.
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x2000, 4 << 20, start, end, &[]),
        Some(0x1000)
    );
    // Meets the card's own.
    assert_eq!(
        gap_fillable(
            Some(0),
            0x1000,
            0x1800,
            0x100,
            start,
            end,
            &[(0x1500, 0x1600)]
        ),
        None
    );
    // Clear of it.
    assert_eq!(
        gap_fillable(
            Some(0),
            0x1000,
            0x1800,
            0x100,
            start,
            end,
            &[(0x1900, 0x1A00)]
        ),
        Some(0x800)
    );
    // Outside the heap, or nothing to fill.
    assert_eq!(
        gap_fillable(Some(0), 0x0800, 0x1000, 0x100, start, end, &[]),
        None
    );
    assert_eq!(
        gap_fillable(Some(0), 0xFF00, 0x10010, 0x100, start, end, &[]),
        None
    );
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x1000, 0x100, start, end, &[]),
        None
    );
}

#[test]
fn gap_joins_only_a_same_arena_contiguous_cut() {
    // The gap's cut ends where the next piece begins, in one arena.
    assert!(gap_joins(Some(0), 0x100, 0x20, Some(0), 0x120));
    // Another arena.
    assert!(!gap_joins(Some(0), 0x100, 0x20, Some(1), 0x120));
    // The gap's cut has a pad between it and the next piece.
    assert!(!gap_joins(Some(0), 0x100, 0x18, Some(0), 0x120));
    // A buffer of its own.
    assert!(!gap_joins(None, 0x100, 0x20, None, 0x120));
    // The next piece is not right after it.
    assert!(!gap_joins(Some(0), 0x100, 0x20, Some(0), 0x140));
}

#[test]
fn pad_and_gap_fill_merge_announcements_into_one_copy() {
    // Mirrors `Feed::queue` on one arena: a run of announcements, each
    // behind a gap filled with `gap_fillable` (kept only if `gap_joins`)
    // and with its pad filled by `pad_fillable`, coalesced as
    // `push_queued` does. Everything is one entry at the end, its cuts
    // all accounted for.
    struct Entry {
        arena: Option<usize>,
        offset: u64,
        at: u64,
        len: u64,
        pieces: u32,
    }
    struct Sim {
        start: usize,
        end: usize,
        own: Vec<(usize, usize)>,
        queued: Vec<Entry>,
        used: u64,
        waiting: u32,
    }
    impl Sim {
        fn cut(&mut self, len: u64) -> u64 {
            let offset = self.used;
            self.used += Staging::piece(len);
            self.waiting += 1;
            offset
        }
        fn queue_cut(&mut self, offset: u64, at: u64, len: u64, pad: Option<usize>) {
            let queued_len = len + pad.unwrap_or(0) as u64;
            if let Some(prev) = self.queued.last_mut()
                && let Some(merged) = can_coalesce_span(
                    prev.arena,
                    prev.offset,
                    prev.at,
                    prev.len,
                    prev.pieces,
                    Some(0),
                    offset,
                    at,
                    queued_len,
                )
            {
                prev.len = merged;
                prev.pieces += 1;
                return;
            }
            self.queued.push(Entry {
                arena: Some(0),
                offset,
                at,
                len: queued_len,
                pieces: 1,
            });
        }
        fn announce(&mut self, from: usize, to: usize) {
            let last = self.queued.last().map(|e| {
                (
                    e.arena,
                    self.start + e.at as usize + e.len as usize,
                    e.offset,
                    e.len,
                )
            });
            if let Some((last_arena, last_end, last_offset, last_len)) = last
                && let Some(gap) = gap_fillable(
                    last_arena,
                    last_end,
                    from,
                    (to - from) as u64,
                    self.start,
                    self.end,
                    &self.own,
                )
            {
                let gap_offset = self.cut(gap as u64);
                if gap_continues(last_arena, last_offset, last_len, Some(0), gap_offset)
                    && gap_joins(Some(0), gap_offset, gap as u64, Some(0), self.used)
                {
                    self.queue_cut(gap_offset, (last_end - self.start) as u64, gap as u64, None);
                } else {
                    // Given back: the cut is not queued.
                    self.waiting -= 1;
                }
            }
            let offset = self.cut((to - from) as u64);
            let pad = pad_fillable((to - from) as u64, to, self.end, &self.own);
            self.queue_cut(offset, (from - self.start) as u64, (to - from) as u64, pad);
        }
    }
    let mut sim = Sim {
        start: 0x1000,
        end: 0x2000,
        own: Vec::new(),
        queued: Vec::new(),
        used: 0,
        waiting: 0,
    };
    // 16 bytes: no pad.
    sim.announce(0x1010, 0x1020);
    // 20 bytes: 12 of pad, which the next announcement begins on.
    sim.announce(0x1020, 0x1034);
    // A 16-byte gap and 16 bytes.
    sim.announce(0x1050, 0x1060);
    // A 32-byte gap and 16 bytes.
    sim.announce(0x1080, 0x1090);
    assert_eq!(sim.queued.len(), 1, "one copy");
    assert_eq!(sim.queued[0].offset, 0);
    assert_eq!(sim.queued[0].at, 0x10);
    assert_eq!(sim.queued[0].len, 0x80);
    assert_eq!(sim.queued[0].pieces, 6);
    assert_eq!(sim.waiting, 6);
}

#[test]
fn a_gap_that_does_not_join_is_given_back() {
    let (start, end) = (0x1000, 0x2000);
    // 25 bytes of gap: not on the cut's bound, so not filled at all now.
    assert_eq!(
        gap_fillable(Some(0), 0x1020, 0x1039, 0x100, start, end, &[]),
        None
    );
    // 32 bytes: the cut is all of it, and the piece begins where it ends.
    let gap = gap_fillable(Some(0), 0x1020, 0x1040, 0x100, start, end, &[]).unwrap();
    assert_eq!(gap, 0x20);
    assert!(gap_joins(
        Some(0),
        0x10,
        gap as u64,
        Some(0),
        0x10 + Staging::piece(gap as u64)
    ));
    // The announced piece rolled over into another arena: given back.
    assert!(!gap_joins(
        Some(0),
        0x10,
        gap as u64,
        Some(1),
        0x10 + Staging::piece(gap as u64)
    ));
}

#[test]
fn gap_continues_only_the_last_cut_of_its_arena() {
    // The gap's cut begins where the last copy's ends.
    assert!(gap_continues(Some(0), 0x100, 0x20, Some(0), 0x120));
    // Another arena (a rollover).
    assert!(!gap_continues(Some(0), 0x100, 0x20, Some(1), 0x120));
    // A pad of the last cut was not queued: its piece ends past its copy.
    assert!(!gap_continues(Some(0), 0x100, 0x18, Some(0), 0x120));
    // A buffer of its own on either side.
    assert!(!gap_continues(None, 0x100, 0x20, Some(0), 0x120));
    assert!(!gap_continues(Some(0), 0x100, 0x20, None, 0x120));
    // Overflow, not a gap after it.
    assert!(!gap_continues(Some(0), u64::MAX, 16, Some(0), 0));
    // The gap is not right after it.
    assert!(!gap_continues(Some(0), 0x100, 0x20, Some(0), 0x140));
}

#[test]
fn a_gap_across_an_arena_rollover_is_not_queued() {
    // The copy queued last is in arena 0, at 0x100 for 0x20 bytes.
    let (last_arena, last_offset, last_len) = (Some(0), 0x100u64, 0x20u64);
    // A rollover: the gap and the announced piece after it are cut in arena 1.
    let (gap_arena, gap_offset, gap_len) = (Some(1), 0x0u64, 0x20u64);
    let (piece_arena, piece_offset) = (Some(1), 0x20u64);
    // The gap joins the announced piece...
    assert!(gap_joins(
        gap_arena,
        gap_offset,
        gap_len,
        piece_arena,
        piece_offset
    ));
    // ...but not the copy before it: it is not queued.
    assert!(!gap_continues(
        last_arena,
        last_offset,
        last_len,
        gap_arena,
        gap_offset
    ));
    assert!(
        !(gap_continues(last_arena, last_offset, last_len, gap_arena, gap_offset)
            && gap_joins(gap_arena, gap_offset, gap_len, piece_arena, piece_offset))
    );
    // In one arena, both hold: queued.
    let gap_offset = 0x120;
    assert!(gap_continues(
        last_arena,
        last_offset,
        last_len,
        Some(0),
        gap_offset
    ));
    assert!(gap_joins(
        Some(0),
        gap_offset,
        gap_len,
        Some(0),
        gap_offset + gap_len
    ));
}

#[test]
fn a_made_buffer_is_held_for_the_piece_and_never_cut_for_a_gap() {
    let (start, end) = (0x1000, 0x10000);
    // An aligned gap inside the heap, after an arena copy: cut when there
    // is no made buffer (a rollover cut is given back if it does not join).
    assert_eq!(
        gap_fillable(Some(0), 0x1000, 0x2000, 0x100, start, end, &[]),
        Some(0x1000)
    );
    assert_eq!(
        gap_to_cut(false, Some(0), 0x1000, 0x2000, 0x100, start, end, &[]),
        Some(0x1000)
    );
    // With upload memory made for the copy after it, the gap is not cut:
    // the cut would come from made (a new arena, or one of its own), never
    // continuing the copy queued last, and made would be spent on a gap
    // then given back.
    assert_eq!(
        gap_to_cut(true, Some(0), 0x1000, 0x2000, 0x100, start, end, &[]),
        None
    );
    // Whatever the gap: made is never cut for it.
    assert_eq!(
        gap_to_cut(true, None, 0x1000, 0x2000, 0x100, start, end, &[]),
        None
    );
    assert_eq!(
        gap_to_cut(true, Some(0), 0x1000, 0x1011, 0x100, start, end, &[]),
        None
    );
}

#[test]
fn a_trimmed_copy_keeps_its_parts_in_order_and_their_upload_offsets() {
    // A queued copy [0x1140, 0x1180) reading upload memory from 0x800,
    // with the card owning [0x1150, 0x1160) now: two parts, the second's
    // upload offset as far on as its destination.
    let (at, len, start, offset) = (0x140u64, 0x40u64, 0x1000usize, 0x800u64);
    let own = [(0x1150usize, 0x1160usize)];
    let parts: Vec<(u64, u64, u64)> = copy_parts(at, len, start, &own)
        .into_iter()
        .map(|(a, b)| (a as u64, offset + a as u64 - at, (b - a) as u64))
        .collect();
    assert_eq!(parts, vec![(0x140, 0x800, 0x10), (0x160, 0x820, 0x20)]);
    // Wholly the card's own: nothing is sent.
    assert_eq!(copy_parts(0x150, 0x10, start, &own).into_iter().count(), 0);
    // Clear of it: one part, the whole copy.
    let parts: Vec<_> = copy_parts(0x100, 0x40, start, &own).into_iter().collect();
    assert_eq!(parts, vec![(0x100, 0x140)]);
}

#[test]
fn elide_overwritten_copies_is_bit_exact_and_preserves_staging_refcounts() {
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct FakeCopy {
        at: u64,
        offset: u64,
        len: u64,
        arena: Option<usize>,
        pieces: u32,
        data: Vec<u8>,
    }

    let apply = |copies: &[FakeCopy], size: usize| -> Vec<u8> {
        let mut dst = vec![0u8; size];
        for c in copies {
            let a = c.at as usize;
            let n = c.len as usize;
            let off = c.offset as usize;
            dst[a..a + n].copy_from_slice(&c.data[off..off + n]);
        }
        dst
    };

    // 1. Deterministic edge cases: full overwrite, left trim, right trim,
    //    middle split, and disjoint pass-through.
    let src = (0u8..=255).collect::<Vec<_>>();
    let batch = vec![
        // Fully overwritten by copy #3 [0..64)
        FakeCopy {
            at: 16,
            offset: 0,
            len: 16,
            arena: Some(0),
            pieces: 2,
            data: src.clone(),
        },
        // Split in middle by copy #3 [0..64) -> survives [64..96)
        FakeCopy {
            at: 32,
            offset: 32,
            len: 64,
            arena: Some(1),
            pieces: 1,
            data: src.clone(),
        },
        // Split into two pieces by copy #4 [110..120) -> [100..110) and [120..140)
        FakeCopy {
            at: 100,
            offset: 10,
            len: 40,
            arena: Some(2),
            pieces: 3,
            data: src.clone(),
        },
        // Overwrites [0..64)
        FakeCopy {
            at: 0,
            offset: 128,
            len: 64,
            arena: Some(0),
            pieces: 1,
            data: src.clone(),
        },
        // Overwrites [110..120)
        FakeCopy {
            at: 110,
            offset: 200,
            len: 10,
            arena: Some(3),
            pieces: 1,
            data: src.clone(),
        },
    ];
    let expected_bytes = apply(&batch, 160);
    let expected_pieces: u32 = batch.iter().map(|c| c.pieces).sum();
    let mut dropped_pieces = 0u32;
    let elided = elide_overwritten_copies(
        batch,
        |c| (c.at, c.len, c.arena, c.pieces),
        |c, new_at, new_len, pieces| FakeCopy {
            at: new_at,
            offset: c.offset + (new_at - c.at),
            len: new_len,
            arena: c.arena,
            pieces,
            data: c.data.clone(),
        },
        |_, pieces| dropped_pieces += pieces,
    );
    assert_eq!(apply(&elided, 160), expected_bytes);
    let kept_pieces: u32 = elided.iter().map(|c| c.pieces).sum();
    assert_eq!(kept_pieces + dropped_pieces, expected_pieces);
    assert_eq!(
        dropped_pieces, 2,
        "fully covered copy's 2 pieces must be accounted for"
    );
    // Verify surviving copies are mutually disjoint.
    let mut ranges: Vec<(u64, u64)> = elided.iter().map(|c| (c.at, c.at + c.len)).collect();
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        assert!(
            w[0].1 <= w[1].0,
            "surviving copies must be disjoint: {ranges:?}"
        );
    }

    // 2. Randomized fuzz (200 batches of overlapping writes).
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..200 {
        let count = 2 + (next() % 40) as usize;
        let mut copies = Vec::with_capacity(count);
        let mut total_pieces = 0u32;
        for k in 0..count {
            let at = next() % 220;
            let len = 1 + (next() % (256 - at));
            let pieces = 1 + (next() % 3) as u32;
            total_pieces += pieces;
            let fill = ((k as u8).wrapping_mul(37)).wrapping_add(case as u8);
            let data: Vec<u8> = (0..256).map(|i| fill.wrapping_add(i as u8)).collect();
            copies.push(FakeCopy {
                at,
                offset: next() % (256 - len + 1),
                len,
                arena: Some((next() % 4) as usize),
                pieces,
                data,
            });
        }
        let before = apply(&copies, 256);
        let mut dropped = 0u32;
        let after_copies = elide_overwritten_copies(
            copies,
            |c| (c.at, c.len, c.arena, c.pieces),
            |c, new_at, new_len, pieces| FakeCopy {
                at: new_at,
                offset: c.offset + (new_at - c.at),
                len: new_len,
                arena: c.arena,
                pieces,
                data: c.data.clone(),
            },
            |_, p| dropped += p,
        );
        assert_eq!(
            apply(&after_copies, 256),
            before,
            "case {case} byte mismatch"
        );
        let kept: u32 = after_copies.iter().map(|c| c.pieces).sum();
        assert_eq!(
            kept + dropped,
            total_pieces,
            "case {case} staging piece leak/double-free"
        );
        let mut ranges: Vec<(u64, u64)> =
            after_copies.iter().map(|c| (c.at, c.at + c.len)).collect();
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            assert!(
                w[0].1 <= w[1].0,
                "case {case} overlapping survivors: {ranges:?}"
            );
        }
    }
}

#[test]
fn coalesce_pending_blocks_merges_out_of_order_and_gaps_exact() {
    const BASE: usize = 0x10_0000;

    // 1. Out-of-order touching pieces coalesce into 1 block, while non-touching
    //    spans stay separate blocks (never pulling live title memory across gaps).
    let mut slab = Vec::new();
    let mut add = |pending: &mut Vec<Pending>, at: u64, bytes: &[u8]| {
        let slab_off = slab.len();
        slab.extend_from_slice(bytes);
        pending.push(Pending {
            at,
            len: bytes.len() as u64,
            slab_off,
        });
    };
    let mut pending = Vec::new();
    add(&mut pending, 64, &[2u8; 32]); // arrived before [0..64]
    add(&mut pending, 0, &[1u8; 64]); // touches [64..96] -> gap == 0!
    add(&mut pending, 128, &[3u8; 32]); // gap [96..128] -> stays separate block!
    add(&mut pending, 256, &[4u8; 32]); // gap [160..256] -> separate block!

    let cards_own = vec![(BASE + 200, BASE + 220)];
    let (spans, blocks) = coalesce_pending_blocks(pending, BASE, &cards_own, 1 << 20, 0);
    assert_eq!(
        blocks.len(),
        3,
        "expected 3 blocks: touching [0..96], [128..160], [256..288]"
    );
    assert_eq!((blocks[0].at, blocks[0].len), (0, 96));
    assert_eq!((blocks[1].at, blocks[1].len), (128, 32));
    assert_eq!((blocks[2].at, blocks[2].len), (256, 32));
    assert_eq!(spans.len(), 4);

    // 2. Respects `max_block` cap.
    let (spans_cap, blocks_cap) = coalesce_pending_blocks(
        vec![
            Pending {
                at: 0,
                len: 100,
                slab_off: 0,
            },
            Pending {
                at: 100,
                len: 100,
                slab_off: 100,
            },
        ],
        BASE,
        &[],
        150,
        super::feed::COALESCE_GAP,
    );
    assert_eq!(spans_cap.len(), 2);
    assert_eq!(blocks_cap.len(), 2);

    // 3. 200-case randomized byte-for-byte equivalence against sequential copies,
    //    including overlapping writes, out-of-order arrivals, small gaps, and cards_own.
    let mut seed = 0xA1B2_C3D4_E5F6_7891u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    const HEAP_LEN: usize = 8192;
    for case in 0..200 {
        // Backing title memory (used when bridging gaps outside cards_own) and card memory.
        let title_mem: Vec<u8> = (0..HEAP_LEN)
            .map(|i| ((i * 7 + case * 13) & 0xFF) as u8)
            .collect();
        let mut card_ref = title_mem.clone();
        let mut card_got = title_mem.clone();

        // Build 0..3 sorted disjoint cards_own ranges with sentinel bytes the GPU wrote.
        let mut own = Vec::new();
        let mut cur = (next() % 1000) as usize;
        for _ in 0..(next() % 3) {
            let len = 64 + (next() % 400) as usize;
            if cur + len < HEAP_LEN {
                own.push((BASE + cur, BASE + cur + len));
                for b in &mut card_ref[cur..cur + len] {
                    *b = 0xCC;
                }
                for b in &mut card_got[cur..cur + len] {
                    *b = 0xCC;
                }
                cur += len + 256 + (next() % 1000) as usize;
            }
        }

        let count = 3 + (next() % 50) as usize;
        let mut slab_r = Vec::new();
        let mut pending_r = Vec::with_capacity(count);
        for k in 0..count {
            let at = (next() as usize) % (HEAP_LEN - 64);
            let len = (1 + ((next() as usize) % 512)).min(HEAP_LEN - at);
            let fill = ((k as u8).wrapping_mul(29)).wrapping_add(case as u8);
            let slab_off = slab_r.len();
            for i in 0..len {
                slab_r.push(fill.wrapping_add(i as u8));
            }
            pending_r.push(Pending {
                at: at as u64,
                len: len as u64,
                slab_off,
            });
            // Reference: apply outside cards_own in exact arrival order.
            for (a, b) in crate::regions::gaps(BASE + at, BASE + at + len, &own) {
                let off = a - (BASE + at);
                card_ref[a - BASE..b - BASE]
                    .copy_from_slice(&slab_r[slab_off + off..slab_off + off + (b - a)]);
            }
        }

        let (spans, blocks) =
            coalesce_pending_blocks(pending_r, BASE, &own, 4096, super::feed::COALESCE_GAP);
        // Apply coalesced blocks to `card_got` (filling gaps from `title_mem`).
        for b in &blocks {
            let mut cursor = b.at as usize;
            for s in &spans[b.span_start..b.span_end] {
                let sat = s.at as usize;
                let slen = s.len as usize;
                assert!(
                    sat >= cursor,
                    "case {case} unsorted/overlapping spans in block"
                );
                if sat > cursor {
                    assert!(
                        disjoint(BASE + cursor, BASE + sat, &own),
                        "case {case} gap crossed cards_own"
                    );
                    card_got[cursor..sat].copy_from_slice(&title_mem[cursor..sat]);
                }
                card_got[sat..sat + slen].copy_from_slice(&slab_r[s.slab_off..s.slab_off + slen]);
                cursor = sat + slen;
            }
            assert_eq!(cursor as u64, b.at + b.len);
        }
        assert_eq!(
            card_got, card_ref,
            "case {case} coalesced blocks differed from sequential reference"
        );
        // Verify cards_own bytes were NEVER touched.
        for &(a, b) in &own {
            assert!(
                card_got[a - BASE..b - BASE].iter().all(|&x| x == 0xCC),
                "case {case} overwrote cards_own"
            );
        }
    }
}

#[test]
fn write_direct_pieces_skips_cards_own_and_writes_exact_offsets() {
    const BASE: usize = 0x1000_0000;
    const LEN: usize = 4096;
    let title: Vec<u8> = (0..LEN)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(3))
        .collect();
    let mut gpu = vec![0xAAu8; LEN];
    let own = vec![(BASE + 512, BASE + 1024), (BASE + 2048, BASE + 2560)];

    let copied = write_direct_pieces(
        BASE,
        gpu.as_mut_ptr(),
        BASE + 256,
        BASE + 3072,
        &own,
        |src, dst, n| {
            let off = src - BASE;
            // SAFETY: `dst` points into `gpu` within `[0, LEN)` for `n` bytes.
            unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(off), dst, n) };
        },
    );

    assert_eq!(copied, (3072 - 256) - (1024 - 512) - (2560 - 2048));
    assert!(gpu[..256].iter().all(|&b| b == 0xAA));
    assert_eq!(&gpu[256..512], &title[256..512]);
    assert!(gpu[512..1024].iter().all(|&b| b == 0xAA));
    assert_eq!(&gpu[1024..2048], &title[1024..2048]);
    assert!(gpu[2048..2560].iter().all(|&b| b == 0xAA));
    assert_eq!(&gpu[2560..3072], &title[2560..3072]);
    assert!(gpu[3072..].iter().all(|&b| b == 0xAA));
    wc_sfence();
}

#[test]
fn pending_over_cap_bounds_count_and_scratch_independently() {
    assert!(!pending_over_cap(0, 0, 16));
    assert!(!pending_over_cap(MAX_PENDING_WRITES - 1, 0, 16));
    assert!(pending_over_cap(MAX_PENDING_WRITES, 0, 16));
    assert!(!pending_over_cap(0, SCRATCH_CAP - 16, 16));
    assert!(pending_over_cap(0, SCRATCH_CAP - 15, 16));
    assert!(pending_over_cap(0, SCRATCH_CAP, 1));
}

#[test]
fn bridged_gaps_stop_at_the_total_budget_and_skip_cards_own() {
    const BASE: usize = 0x20_0000;
    let span = |at: u64, len: u64, slab_off: usize| Pending { at, len, slab_off };

    // A 512 B gap outside cards_own bridges; a gap crossing cards_own and a
    // 513 B gap do not.
    let own = vec![(BASE + 2000, BASE + 2100)];
    let pending = vec![
        span(0, 100, 0),
        span(612, 100, 100),  // gap 512 -> bridges
        span(2000, 100, 200), // gap 1288 -> separate (also crosses own)
        span(2212, 100, 300), // gap 112 crossing own [2000,2100)?? no: gap [2100,2212) outside own.. bridges if <=512
        span(2825, 100, 400), // gap 513 -> separate
    ];
    let (_spans, blocks) = coalesce_pending_blocks(pending, BASE, &own, 1 << 20, COALESCE_GAP);
    assert_eq!(blocks.len(), 3, "blocks: {blocks:?}");
    assert_eq!((blocks[0].at, blocks[0].len), (0, 712));
    // The [2000,2100) span lies wholly in cards_own: trimmed before grouping.
    assert_eq!((blocks[1].at, blocks[1].len), (2212, 100));
    assert_eq!((blocks[2].at, blocks[2].len), (2825, 100));

    // A gap intersecting cards_own never bridges.
    let own2 = vec![(BASE + 150, BASE + 250)];
    let pending2 = vec![span(0, 100, 0), span(400, 100, 100)];
    let (_s2, blocks2) = coalesce_pending_blocks(pending2, BASE, &own2, 1 << 20, COALESCE_GAP);
    assert_eq!(blocks2.len(), 2);

    // The bridged total stops at MAX_BRIDGED_GAP_BYTES: 1200 writes of 16 B
    // separated by 512 B gaps bridge the first 1024 gaps (512 KiB) and split
    // after that.
    let many: Vec<Pending> = (0..1200)
        .map(|i| span(i * 528, 16, (i * 16) as usize))
        .collect();
    let (_s3, blocks3) = coalesce_pending_blocks(many, BASE, &[], 1 << 22, COALESCE_GAP);
    assert!(
        blocks3.len() > 2,
        "bridging must stop at the total gap budget: {} blocks",
        blocks3.len()
    );
    assert!(blocks3[0].len > 100_000, "first block bridges many gaps");
}
