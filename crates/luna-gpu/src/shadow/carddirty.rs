use super::backline::*;
use super::cardmem::*;
use super::pieces::*;
use super::*;

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
/// Drains one card's `dirty` ranges into `sent`, prunes `sent` entries up to
/// `fetched`, and updates the lock-free `has_dirty` / `has_sent` / `active_sent`
/// hints. Caller must serialize per-card calls (e.g. under `CARDED`).
fn take_card_dirty(
    dirty: &Mutex<Vec<(usize, usize)>>,
    has_dirty: &AtomicBool,
    sent: &Mutex<Vec<(usize, usize, u64)>>,
    has_sent: &AtomicBool,
    active_sent: &AtomicUsize,
    fetched: u64,
    sent_as: u64,
) -> Vec<(usize, usize)> {
    let dirty_hint = has_dirty.load(Ordering::Acquire);
    let sent_hint = has_sent.load(Ordering::Acquire);
    if !dirty_hint && !sent_hint {
        return Vec::new();
    }
    let mut dirty_guard = dirty.lock_or_poison();
    has_dirty.store(false, Ordering::Release);
    let ranges = std::mem::take(&mut *dirty_guard);
    let mut sent_guard = sent.lock_or_poison();
    sent_guard.retain(|s| s.2 > fetched);
    sent_guard.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
    let now_sent = !sent_guard.is_empty();
    if now_sent != sent_hint {
        has_sent.store(now_sent, Ordering::Release);
        if now_sent {
            active_sent.fetch_add(1, Ordering::AcqRel);
        } else {
            active_sent.fetch_sub(1, Ordering::AcqRel);
        }
    }
    ranges
}

/// Notes `[from, to)` in a card's `dirty` (joined with the last range where
/// they touch), then sets the card's and the global lock-free hints, both
/// under `dirty`'s lock: a sweep that clears the global hint before this
/// store finds it set again at the next one ([`card_sweep_due`]).
pub(super) fn mark_card_dirty(
    dirty: &Mutex<Vec<(usize, usize)>>,
    has_dirty: &AtomicBool,
    any_dirty: &AtomicBool,
    from: usize,
    to: usize,
) {
    let mut dirty = dirty.lock_or_poison();
    match dirty.last_mut() {
        Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
        _ => dirty.push((from, to)),
    }
    has_dirty.store(true, Ordering::Release);
    any_dirty.store(true, Ordering::Release);
}

/// Whether a [`card_dirty`] sweep may find anything: a range marked, or
/// sent ranges not yet merged. `any_dirty` is cleared before the sweep: a
/// range marked after this is either taken by the sweep or sets the hint
/// again for the next one.
fn card_sweep_due(any_dirty: &AtomicBool, active_sent: &AtomicUsize) -> bool {
    if !any_dirty.load(Ordering::Acquire) && active_sent.load(Ordering::Acquire) == 0 {
        return false;
    }
    any_dirty.swap(false, Ordering::AcqRel);
    true
}

/// `RELAY_FETCHED` at the last prune-only sweep's run: pruning `sent`
/// against an unchanged fetched stamp changes nothing, so a prune-only
/// sweep (nothing newly dirty) at the same stamp is skipped outright.
static LAST_PRUNED_FETCHED: AtomicU64 = AtomicU64::new(0);

/// Pure predicate for [`card_dirty`]'s fast skip: whether a sweep has any
/// dirty ranges to take or active sent ranges whose prune stamp has advanced.
fn sweep_needed(dirty: bool, active_sent: usize, fetched: u64, last_pruned: u64) -> bool {
    dirty || (active_sent > 0 && fetched != last_pruned)
}

pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    let dirty = CARD_DIRTY_ANY.load(Ordering::Acquire);
    let active_sent = CARD_ACTIVE_SENT.load(Ordering::Acquire);
    if !sweep_needed(
        dirty,
        active_sent,
        fetched,
        LAST_PRUNED_FETCHED.load(Ordering::Relaxed),
    ) {
        return Vec::new();
    }
    if !card_sweep_due(&CARD_DIRTY_ANY, &CARD_ACTIVE_SENT) {
        return Vec::new();
    }
    LAST_PRUNED_FETCHED.store(fetched, Ordering::Relaxed);
    let mut out = Vec::new();
    let mut carded = CARDED.lock_or_poison();
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                take_card_dirty(
                    &c.dirty,
                    &c.has_dirty,
                    &c.sent,
                    &c.has_sent,
                    &CARD_ACTIVE_SENT,
                    fetched,
                    sent_as,
                )
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, joined(ranges)));
        }
        true
    });
    out
}

/// Ranges in order, those that overlap or touch as one.
pub(crate) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
pub(super) fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
pub(super) fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

#[cfg(test)]
mod card_dirty_tests {
    use super::*;

    #[test]
    fn take_card_dirty_tracks_dirty_sent_and_active_counter_lifecycle() {
        let dirty = Mutex::new(Vec::new());
        let has_dirty = AtomicBool::new(false);
        let sent = Mutex::new(Vec::new());
        let has_sent = AtomicBool::new(false);
        let active_sent = AtomicUsize::new(0);

        // Idle fast path: neither hint set -> returns empty and leaves counter 0.
        assert!(
            take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 1).is_empty()
        );
        assert_eq!(active_sent.load(Ordering::Acquire), 0);

        // Mark dirty -> drains ranges, moves them to `sent` stamped with sent_as=5,
        // clears `has_dirty`, sets `has_sent`, and increments `active_sent` once.
        dirty.lock_or_poison().push((0, 64));
        dirty.lock_or_poison().push((128, 256));
        has_dirty.store(true, Ordering::Release);

        let drained = take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 5);
        assert_eq!(drained, vec![(0, 64), (128, 256)]);
        assert!(!has_dirty.load(Ordering::Acquire));
        assert!(has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 1);

        // Second dirty while `has_sent` is already true must NOT double-increment `active_sent`.
        dirty.lock_or_poison().push((256, 320));
        has_dirty.store(true, Ordering::Release);
        let drained2 = take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 4, 6);
        assert_eq!(drained2, vec![(256, 320)]);
        assert!(has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 1);

        // Fetch advances to 5: entries at sent_as=5 expire, sent_as=6 remains -> active_sent stays 1.
        assert!(
            take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 5, 7).is_empty()
        );
        assert_eq!(sent.lock_or_poison().len(), 1);
        assert!(has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 1);

        // Fetch advances to 6: all `sent` entries expire -> clears `has_sent` and decrements back to 0.
        assert!(
            take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 6, 8).is_empty()
        );
        assert!(sent.lock_or_poison().is_empty());
        assert!(!has_sent.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), 0);
    }

    /// Writers on several threads mark disjoint ranges of several cards
    /// ([`mark_card_dirty`], as `Shadow::card_changed`) while a sweeper runs
    /// [`card_sweep_due`] then [`take_card_dirty`] over the cards as often as
    /// it can. With one more sweep after the writers are done, every range
    /// marked was taken exactly once: none was left behind a hint cleared
    /// under it, none taken twice. When the fetches catch up, the sent notes
    /// go and the active counter is back to 0.
    #[test]
    fn concurrent_marks_against_sweeps_lose_no_dirty_range() {
        struct TestCard {
            id: usize,
            dirty: Mutex<Vec<(usize, usize)>>,
            has_dirty: AtomicBool,
            sent: Mutex<Vec<(usize, usize, u64)>>,
            has_sent: AtomicBool,
        }
        const CARDS: usize = 4;
        const WRITERS: usize = 8;
        const MARKS: usize = 2_000;

        let any_dirty = AtomicBool::new(false);
        let active_sent = AtomicUsize::new(0);
        let cards: Vec<Arc<TestCard>> = (0..CARDS)
            .map(|id| {
                Arc::new(TestCard {
                    id,
                    dirty: Mutex::new(Vec::new()),
                    has_dirty: AtomicBool::new(false),
                    sent: Mutex::new(Vec::new()),
                    has_sent: AtomicBool::new(false),
                })
            })
            .collect();
        // One sweep as `card_dirty` makes it, sent as `sent_as`, the fetches
        // merged up to the sweep before: (card, range) taken.
        let sweep = |sent_as: u64| -> Vec<(usize, (usize, usize))> {
            if !card_sweep_due(&any_dirty, &active_sent) {
                return Vec::new();
            }
            let mut out = Vec::new();
            for c in &cards {
                let ranges = take_card_dirty(
                    &c.dirty,
                    &c.has_dirty,
                    &c.sent,
                    &c.has_sent,
                    &active_sent,
                    sent_as - 1,
                    sent_as,
                );
                out.extend(ranges.into_iter().map(|r| (c.id, r)));
            }
            out
        };

        let done = AtomicBool::new(false);
        // Writers and sweeper start together.
        let start = std::sync::Barrier::new(WRITERS + 1);
        let (mut taken, mut sweeps) = std::thread::scope(|s| {
            let writers: Vec<_> = (0..WRITERS)
                .map(|w| {
                    let (cards, any_dirty, start) = (&cards, &any_dirty, &start);
                    s.spawn(move || {
                        start.wait();
                        for i in 0..MARKS {
                            let n = w * MARKS + i;
                            let c = &cards[n % CARDS];
                            mark_card_dirty(&c.dirty, &c.has_dirty, any_dirty, n * 64, n * 64 + 16);
                        }
                    })
                })
                .collect();
            let sweeper = s.spawn(|| {
                let (mut taken, mut sweeps) = (Vec::new(), 1u64);
                start.wait();
                while !done.load(Ordering::Acquire) {
                    sweeps += 1;
                    taken.extend(sweep(sweeps));
                }
                (taken, sweeps)
            });
            for w in writers {
                w.join().expect("writer");
            }
            done.store(true, Ordering::Release);
            sweeper.join().expect("sweeper")
        });
        // The writers are done: the next sweep takes all that is left.
        sweeps += 1;
        taken.extend(sweep(sweeps));

        // Disjoint, non-touching ranges: none is joined with another.
        let mut expected: Vec<(usize, (usize, usize))> = (0..WRITERS * MARKS)
            .map(|n| (n % CARDS, (n * 64, n * 64 + 16)))
            .collect();
        expected.sort_unstable();
        taken.sort_unstable();
        assert_eq!(taken.len(), expected.len(), "ranges lost or taken twice");
        assert_eq!(taken, expected);
        assert!(!any_dirty.load(Ordering::Acquire));
        for c in &cards {
            assert!(!c.has_dirty.load(Ordering::Acquire));
            assert!(c.dirty.lock_or_poison().is_empty());
        }
        // Nothing was marked since: the next sweep finds nothing to take.
        assert!(sweep(sweeps + 1).is_empty());

        // Every fetch merged: the sent notes go, and the counter with them.
        for c in &cards {
            assert!(
                take_card_dirty(
                    &c.dirty,
                    &c.has_dirty,
                    &c.sent,
                    &c.has_sent,
                    &active_sent,
                    u64::MAX,
                    u64::MAX
                )
                .is_empty()
            );
        }
        assert_eq!(active_sent.load(Ordering::Acquire), 0);
        assert!(
            cards
                .iter()
                .all(|c| !c.has_sent.load(Ordering::Acquire) && c.sent.lock_or_poison().is_empty())
        );
    }

    #[test]
    fn sweep_needed_covers_all_eight_dirty_sent_and_fetched_combinations() {
        // (dirty, active_sent, fetched, last_pruned) -> expected
        let cases = [
            (false, 0, 5, 5, false),
            (false, 0, 6, 5, false),
            (false, 1, 5, 5, false),
            (false, 1, 6, 5, true),
            (true, 0, 5, 5, true),
            (true, 0, 6, 5, true),
            (true, 1, 5, 5, true),
            (true, 1, 6, 5, true),
        ];
        for (dirty, active_sent, fetched, last_pruned, expected) in cases {
            assert_eq!(
                sweep_needed(dirty, active_sent, fetched, last_pruned),
                expected,
                "dirty={dirty} active_sent={active_sent} fetched={fetched} last_pruned={last_pruned}"
            );
        }
    }
}
