use super::*;

/// A root SRV's dynamic slot in a list, the host copy it shows (none: a
/// null UAV was written), and the stage sequence at that writing: a
/// sticky-none slot retries its find once the sequence moves, so a copy
/// appearing later in the same list is picked up instead of staying null.
pub(super) struct RootSlot {
    pub(super) index: u32,
    pub(super) shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    pub(super) seq: u64,
}

/// Whether a cached none slot should be recreated: it showed nothing, the
/// stage sequence moved since, and the retry find now has a copy.
pub(super) fn root_uav_retry(
    cached_present: bool,
    seq_now: u64,
    slot_seq: u64,
    found_present: bool,
) -> bool {
    !cached_present && seq_now != slot_seq && found_present
}

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
pub(super) static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
pub(super) const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
#[derive(Clone)]
pub(super) struct Picked {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    pub(super) copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    pub(super) watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    pub(super) entry: Option<u32>,
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
#[derive(Default)]
pub(super) struct Picks {
    pub(super) passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    pub(super) seq: u64,
    pub(super) ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    pub(super) cursor: u32,
    pub(super) slots: crate::host::FastMap<u32, Picked>,
    /// (entry, slot) of the slots whose record names a table entry.
    pub(super) by_entry: std::collections::BTreeSet<(u32, u32)>,
    /// The slots of each watched range.
    pub(super) by_watch: crate::host::FastMap<(u64, u64), std::collections::BTreeSet<u32>>,
    /// Spatial bucket index (1 MiB buckets) of active keys in `by_watch` with
    /// `end - start <= WATCH_LARGE`, so per-frame `heap_buffers` change checks
    /// visit only buckets overlapping `changes` instead of scanning all tens of
    /// thousands of watched ranges.
    pub(super) by_bucket: std::collections::BTreeMap<u64, crate::host::FastSet<(u64, u64)>>,
    /// Active keys in `by_watch` with `end - start > WATCH_LARGE` (typically a
    /// tiny handful such as the graphics heap).
    pub(super) large_watches: crate::host::FastSet<(u64, u64)>,
    /// Reusable scratch set for deduplicating watched ranges visited across
    /// multiple buckets or disjoint `changes` intervals in [`Picks::slots_meeting`],
    /// avoiding fresh per-pass heap allocations.
    pub(super) seen_watches: crate::host::FastSet<(u64, u64)>,
    /// Per host copy that slots' views read (by the copy's address): what
    /// they read of it ([`Span`]). Kept as slots are taken and put: a pass
    /// refreshes each copy over the span its views cover, and working the
    /// spans out from every slot at every pass was most of the pass (some
    /// 80,000 slots for 6,400 copies, each hashed into a map made anew).
    pub(super) spans: crate::host::FastMap<usize, Span>,
    /// The slots whose view reads a copy.
    pub(super) views: u32,
    /// Untouched pre-reset slots skipped because their watched range overlapped
    /// a GPU-owned (`taken`) buffer with no registered buffer covering it
    /// (#3064). The mark is re-evaluated every pass (see
    /// [`resolve_stale_taken_skip`]): it clears when the title writes the slot,
    /// when the slot's host memory changed, or when the range is no longer
    /// stale. A skipped slot keeps its previous pick, so memory changes keep
    /// naming it; dropping the pick froze its descriptor on stale contents.
    pub(super) stale_taken_skipped: std::collections::HashSet<u32>,
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
pub(super) struct Span {
    pub(super) shadow: std::sync::Arc<crate::shadow::Shadow>,
    pub(super) from: std::collections::BTreeMap<u64, u32>,
    pub(super) to: std::collections::BTreeMap<u64, u32>,
}

/// Returns true when a heap-pass slot's previously watched range
/// `[watch.0, watch.1)` now overlaps a GPU-owned (`taken`) buffer (e.g. a
/// newly sized UAV buffer after a renderer reset, #3064), and no registered
/// buffer covers that range. Skipping `host.mirror` and
/// `buffer_copy_watched` for such untouched pre-reset slots avoids
/// creating/refreshing stale 4 MiB loose windows over GPU-owned memory; the
/// caller handles a slot the title wrote again (it mirrors normally), so
/// this helper only sees slots it did not write.
fn should_skip_stale_taken_slot(
    watch: (u64, u64),
    touches_taken: impl FnOnce() -> bool,
    has_registered: impl FnOnce() -> bool,
) -> bool {
    if watch.1 <= watch.0 {
        return false;
    }
    touches_taken() && !has_registered()
}

/// Evaluates and persists the stale-taken skip mark in `skipped`. The mark is
/// a cache of last pass's verdict, never a latch: it clears as soon as the
/// title writes `index` (`was_written`), the slot was named by a change of
/// its host memory this pass (`named_by_change` — contents move without the
/// view being rewritten, e.g. streaming uploads), or the watched range is no
/// longer stale (a registered buffer covers it now, or it no longer overlaps
/// a taken buffer). Only a slot still stale this pass stays skipped.
pub(super) fn resolve_stale_taken_skip(
    skipped: &mut std::collections::HashSet<u32>,
    index: u32,
    was_written: bool,
    named_by_change: bool,
    prev_watch: Option<(u64, u64)>,
    touches_taken: impl FnOnce(u64, u64) -> bool,
    has_registered: impl FnOnce(u64, u64) -> bool,
) -> bool {
    if was_written || named_by_change {
        skipped.remove(&index);
        return false;
    }
    let Some(watch) = prev_watch else {
        skipped.remove(&index);
        return false;
    };
    if should_skip_stale_taken_slot(
        watch,
        || touches_taken(watch.0, watch.1),
        || has_registered(watch.0, watch.1),
    ) {
        skipped.insert(index);
        true
    } else {
        skipped.remove(&index);
        false
    }
}

#[cfg(test)]
mod stale_taken_slot_tests {
    use super::{resolve_stale_taken_skip, root_uav_retry, should_skip_stale_taken_slot};
    use std::collections::HashSet;

    #[test]
    fn skips_untouched_slot_overlapping_taken_without_registered_buffer() {
        assert!(should_skip_stale_taken_slot(
            (0x1000, 0x2000),
            || true,
            || false
        ));
    }

    #[test]
    fn root_uav_retry_only_for_none_slot_after_seq_move_with_a_find() {
        assert!(!root_uav_retry(true, 2, 1, true));
        assert!(!root_uav_retry(false, 1, 1, true));
        assert!(root_uav_retry(false, 2, 1, true));
        assert!(!root_uav_retry(false, 2, 1, false));
    }

    #[test]
    fn preserves_slot_when_registered_buffer_covers_range() {
        assert!(!should_skip_stale_taken_slot(
            (0x1000, 0x2000),
            || true,
            || true
        ));
    }

    #[test]
    fn preserves_slot_when_range_does_not_touch_taken_without_locking_buffers() {
        let mut checked_reg = false;
        let skip = should_skip_stale_taken_slot(
            (0x1000, 0x2000),
            || false,
            || {
                checked_reg = true;
                false
            },
        );
        assert!(!skip);
        assert!(!checked_reg);
    }

    #[test]
    fn the_mark_is_re_evaluated_every_pass_and_resurrects_on_change() {
        let mut skipped = HashSet::new();
        let slot = 7;
        let watch = (0x1000, 0x2000);
        // Pass 1: stale (over taken, nothing registered): skipped, mark recorded.
        assert!(resolve_stale_taken_skip(
            &mut skipped,
            slot,
            false,
            false,
            Some(watch),
            |_, _| true,
            |_, _| false,
        ));
        assert!(skipped.contains(&slot));
        // Pass 2: still stale, still skipped; the mark is not a latch but the
        // verdict is recomputed, so the probes run again.
        assert!(resolve_stale_taken_skip(
            &mut skipped,
            slot,
            false,
            false,
            Some(watch),
            |_, _| true,
            |_, _| false,
        ));
        // Pass 3: a registered buffer covers the range now: resurrects.
        assert!(!resolve_stale_taken_skip(
            &mut skipped,
            slot,
            false,
            false,
            Some(watch),
            |_, _| true,
            |_, _| true,
        ));
        assert!(!skipped.contains(&slot));
        // Mark again, then resurrect by a change of the slot's host memory
        // (contents moved without the view being rewritten).
        assert!(resolve_stale_taken_skip(
            &mut skipped,
            slot,
            false,
            false,
            Some(watch),
            |_, _| true,
            |_, _| false,
        ));
        assert!(!resolve_stale_taken_skip(
            &mut skipped,
            slot,
            false,
            true,
            Some(watch),
            |_, _| unreachable!(),
            |_, _| unreachable!(),
        ));
        assert!(!skipped.contains(&slot));
        // Mark again, then resurrect by the title writing the slot.
        assert!(resolve_stale_taken_skip(
            &mut skipped,
            slot,
            false,
            false,
            Some(watch),
            |_, _| true,
            |_, _| false,
        ));
        assert!(!resolve_stale_taken_skip(
            &mut skipped,
            slot,
            true,
            false,
            Some(watch),
            |_, _| unreachable!(),
            |_, _| unreachable!(),
        ));
        assert!(!skipped.contains(&slot));
        // No previous watch: nothing to be stale over; never skipped.
        assert!(!resolve_stale_taken_skip(
            &mut skipped,
            slot,
            false,
            false,
            None,
            |_, _| unreachable!(),
            |_, _| unreachable!(),
        ));
    }
}

/// Per host view heap: what each slot's buffer view reads, kept from pass to
/// pass ([`Picks`]). A heap's entry is dropped with the heap
/// ([`forget_heap`]). Without that, entries for destroyed heaps outlive them
/// for the run, and a recycled `HostHeap` address would reuse stale passes,
/// slots, spans and copies — the stale state is the worse half of the bug.
pub(super) static HEAP_PICKS: std::sync::Mutex<Option<std::collections::HashMap<usize, Picks>>> =
    std::sync::Mutex::new(None);

/// [`forget_heap_at`]: registered with `descriptors::register_heap_drop_hook`
/// on first `HEAP_PICKS` insertion so `descriptors` never imports `draw`.
pub(super) fn forget_heap_at(host_ptr: usize) {
    // Take the entry out under the lock and drop it after: a large view
    // heap's `Picks` holds tens of thousands of entries and `Arc<Shadow>`s,
    // and every recording thread passes through this mutex.
    let gone = HEAP_PICKS
        .lock_or_poison()
        .as_mut()
        .and_then(|kept| kept.remove(&host_ptr));
    drop(gone);
}

/// Bucket granularity (1 MiB) and large-range threshold (4 MiB) for `Picks::by_bucket`.
pub(super) const WATCH_BUCKET_SHIFT: u32 = 20;
pub(super) const WATCH_LARGE: u64 = 4 << WATCH_BUCKET_SHIFT;

/// The buckets `[start, end)` with `end > start` lies in, by bucket
/// ([`WATCH_BUCKET_SHIFT`]).
fn watch_buckets(start: u64, end: u64) -> std::ops::RangeInclusive<u64> {
    (start >> WATCH_BUCKET_SHIFT)..=((end - 1) >> WATCH_BUCKET_SHIFT)
}

impl Picks {
    pub(super) fn index_watch(&mut self, watch: (u64, u64)) {
        let (start, end) = watch;
        if end <= start {
            return;
        }
        if end - start > WATCH_LARGE {
            self.large_watches.insert(watch);
        } else {
            for b in watch_buckets(start, end) {
                self.by_bucket.entry(b).or_default().insert(watch);
            }
        }
    }

    pub(super) fn unindex_watch(&mut self, watch: (u64, u64)) {
        let (start, end) = watch;
        if end <= start {
            return;
        }
        if end - start > WATCH_LARGE {
            self.large_watches.remove(&watch);
        } else {
            for b in watch_buckets(start, end) {
                let empty = if let Some(set) = self.by_bucket.get_mut(&b) {
                    set.remove(&watch);
                    set.is_empty()
                } else {
                    false
                };
                if empty {
                    self.by_bucket.remove(&b);
                }
            }
        }
    }

    /// Appends the slots watching `watch` to `out`, unless `seen` is
    /// given and already has `watch` (a watch seen on an earlier bucket
    /// or change). The caller checks the overlap first, so `seen` is
    /// only noted for a watch that meets a change.
    fn emit_watch(
        by_watch: &crate::host::FastMap<(u64, u64), std::collections::BTreeSet<u32>>,
        seen: Option<&mut crate::host::FastSet<(u64, u64)>>,
        watch: (u64, u64),
        out: &mut Vec<u32>,
    ) {
        if let Some(seen) = seen
            && !seen.insert(watch)
        {
            return;
        }
        if let Some(at) = by_watch.get(&watch) {
            out.extend(at.iter().copied());
        }
    }

    /// Appends every slot whose watched range meets any range in `changes`
    /// (which must be sorted and disjoint, as returned by [`joined`]),
    /// visiting each matching watched range at most once (matching the prior
    /// linear scan so `out` and `why[2]` are never inflated by multi-bucket or
    /// multi-change duplicates).
    pub(super) fn slots_meeting(&mut self, changes: &[(u64, u64)], out: &mut Vec<u32>) {
        if changes.is_empty() || self.by_watch.is_empty() {
            return;
        }
        for &watch in &self.large_watches {
            if meets(changes, watch) {
                Self::emit_watch(&self.by_watch, None, watch, out);
            }
        }
        if self.by_bucket.is_empty() {
            return;
        }
        // Single-range, single-bucket fast path: `by_bucket[b0]` is a set and
        // is disjoint from `large_watches`, so every matching watch is already
        // visited at most once without touching `seen_watches`.
        if let &[(c_start, c_end)] = changes {
            if c_end <= c_start {
                return;
            }
            let b0 = c_start >> WATCH_BUCKET_SHIFT;
            let b1 = (c_end - 1) >> WATCH_BUCKET_SHIFT;
            if b0 == b1 {
                if let Some(set) = self.by_bucket.get(&b0) {
                    for &watch in set {
                        if watch.0 < c_end && watch.1 > c_start {
                            Self::emit_watch(&self.by_watch, None, watch, out);
                        }
                    }
                }
                return;
            }
        }
        self.seen_watches.clear();
        for &(c_start, c_end) in changes {
            if c_end <= c_start {
                continue;
            }
            let b0 = c_start >> WATCH_BUCKET_SHIFT;
            let b1 = (c_end - 1) >> WATCH_BUCKET_SHIFT;
            if b0 == b1 {
                if let Some(set) = self.by_bucket.get(&b0) {
                    for &watch in set {
                        if watch.0 < c_end && watch.1 > c_start {
                            Self::emit_watch(
                                &self.by_watch,
                                Some(&mut self.seen_watches),
                                watch,
                                out,
                            );
                        }
                    }
                }
            } else {
                for (_, set) in self.by_bucket.range(b0..=b1) {
                    for &watch in set {
                        if watch.0 < c_end && watch.1 > c_start {
                            Self::emit_watch(
                                &self.by_watch,
                                Some(&mut self.seen_watches),
                                watch,
                                out,
                            );
                        }
                    }
                }
            }
        }
    }

    pub(super) fn take(&mut self, slot: u32) -> Option<Picked> {
        let was = self.slots.remove(&slot)?;
        if let Some(entry) = was.entry {
            self.by_entry.remove(&(entry, slot));
        }
        if let Some((shadow, from, to)) = &was.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                for (ends, at) in [(&mut span.from, from), (&mut span.to, to)] {
                    if let Some(n) = ends.get_mut(at) {
                        *n -= 1;
                        if *n == 0 {
                            ends.remove(at);
                        }
                    }
                }
                if span.from.is_empty() {
                    self.spans.remove(&key);
                }
                self.views -= 1;
            }
        }
        let emptied = if let Some(at) = self.by_watch.get_mut(&was.watch) {
            at.remove(&slot);
            if at.is_empty() {
                self.by_watch.remove(&was.watch);
                true
            } else {
                false
            }
        } else {
            false
        };
        if emptied {
            self.unindex_watch(was.watch);
        }
        Some(was)
    }

    pub(super) fn put(&mut self, slot: u32, picked: Picked) {
        if let Some(entry) = picked.entry {
            self.by_entry.insert((entry, slot));
        }
        if let Some((shadow, from, to)) = &picked.copy {
            let span = self
                .spans
                .entry(std::sync::Arc::as_ptr(shadow) as usize)
                .or_insert_with(|| Span {
                    shadow: shadow.clone(),
                    from: Default::default(),
                    to: Default::default(),
                });
            *span.from.entry(*from).or_default() += 1;
            *span.to.entry(*to).or_default() += 1;
            self.views += 1;
        }
        let watch = picked.watch;
        let is_new = match self.by_watch.entry(watch) {
            std::collections::hash_map::Entry::Occupied(mut o) => {
                o.get_mut().insert(slot);
                false
            }
            std::collections::hash_map::Entry::Vacant(v) => {
                let mut set = std::collections::BTreeSet::new();
                set.insert(slot);
                v.insert(set);
                true
            }
        };
        if is_new {
            self.index_watch(watch);
        }
        self.slots.insert(slot, picked);
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    pub(super) fn unheard(
        before: Option<&Picked>,
        alive: bool,
        now: Option<&Picked>,
    ) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
pub(super) fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut write = 0;
    for read in 0..ranges.len() {
        let (start, end) = ranges[read];
        if write > 0 && start <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(end);
        } else {
            ranges[write] = (start, end);
            write += 1;
        }
    }
    ranges.truncate(write);
    ranges
}

/// Merges the sorted slot lists `written` and `rest` into `out_slots`
/// (sorted, deduplicated), with `out_flags[i]` holding whether that slot
/// was written / named by a memory change: the three-pointer walk that
/// replaces per-slot binary searches over both lists in the heap pass.
/// Lists must be sorted; repeats within one list are skipped.
pub(super) fn merge_walk(
    written: &[u32],
    rest: &[u32],
    changed: &[u32],
    out_slots: &mut Vec<u32>,
    out_flags: &mut Vec<(bool, bool)>,
) {
    out_slots.clear();
    out_flags.clear();
    let distinct = |list: &[u32], at: &mut usize| -> Option<u32> {
        let v = *list.get(*at)?;
        while list.get(*at) == Some(&v) {
            *at += 1;
        }
        Some(v)
    };
    let (mut wi, mut ri, mut ci) = (0, 0, 0);
    let (mut w, mut r) = (distinct(written, &mut wi), distinct(rest, &mut ri));
    let mut c = distinct(changed, &mut ci);
    while w.is_some() || r.is_some() {
        let slot = match (w, r) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => unreachable!(),
        };
        let was_written = w == Some(slot);
        if was_written {
            w = distinct(written, &mut wi);
        }
        if r == Some(slot) {
            r = distinct(rest, &mut ri);
        }
        while c.is_some_and(|x| x < slot) {
            c = distinct(changed, &mut ci);
        }
        let named_by_change = c == Some(slot);
        if named_by_change {
            c = distinct(changed, &mut ci);
        }
        out_slots.push(slot);
        out_flags.push((was_written, named_by_change));
    }
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
pub(super) fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}

#[cfg(test)]
mod merge_walk_tests {
    use super::merge_walk;

    #[test]
    fn merge_walk_matches_sort_dedup_and_binary_search_flags() {
        // Deterministic pseudo-random sorted lists, with repeats.
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % 300
        };
        for _ in 0..200 {
            let mut written: Vec<u32> = (0..next() % 60).map(|_| next()).collect();
            let mut rest: Vec<u32> = (0..next() % 60).map(|_| next()).collect();
            let mut changed: Vec<u32> = (0..next() % 40).map(|_| next()).collect();
            written.sort_unstable();
            rest.sort_unstable();
            changed.sort_unstable();
            let (mut slots, mut flags) = (vec![9u32; 3], vec![(true, true)]);
            merge_walk(&written, &rest, &changed, &mut slots, &mut flags);
            let mut expected = written.clone();
            expected.extend(rest.iter().copied());
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(slots, expected);
            assert_eq!(flags.len(), expected.len());
            for (slot, &(was, named)) in expected.iter().zip(&flags) {
                assert_eq!(was, written.binary_search(slot).is_ok(), "slot {slot}");
                assert_eq!(named, changed.binary_search(slot).is_ok(), "slot {slot}");
            }
        }
        let (mut slots, mut flags) = (Vec::new(), Vec::new());
        merge_walk(&[], &[], &[], &mut slots, &mut flags);
        assert!(slots.is_empty() && flags.is_empty());
    }
}
