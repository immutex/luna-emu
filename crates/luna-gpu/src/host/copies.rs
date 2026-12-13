use super::*;

/// The graphics queue's lists of the layer's sends ([`Host::small_list`]:
/// readback objects' bytes up to their copies, [`Host::small_send`]; the
/// texture events' uploads; title lists' waits
/// recorded anew), each with the submission it went in, the lease of the
/// allocator it was recorded from and the copies it names, held until that
/// submission has finished ([`FINISHED`]); then the lease goes back and the
/// list is used again.
pub(super) type SmallList = (
    u64,
    Option<crate::allocators::Lease>,
    ID3D12GraphicsCommandList,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);
pub(super) static SMALL_LISTS: Mutex<Vec<SmallList>> = Mutex::new(Vec::new());

/// The copy queue's lists ([`Host::copy_send`]), each with the submission
/// it went ahead of and the lease of the allocator it was recorded from:
/// given back, and the list used again, once that submission has finished
/// ([`FINISHED`]), which its queue ran behind the list's copies.
pub(super) type CopyList = SmallList;
pub(super) static COPY_LISTS: Mutex<Vec<CopyList>> = Mutex::new(Vec::new());

/// Keeps `small`, closed and sent ahead of submission `number`, with the
/// copies it names ([`SMALL_LISTS`]).
pub(crate) fn keep_small(
    number: u64,
    (lease, list): Small,
    held: Vec<std::sync::Arc<crate::shadow::Shadow>>,
) {
    lease.closed();
    SMALL_LISTS
        .lock_or_poison()
        .push((number, Some(lease), list, held));
}

/// Keeps `copy`, closed and sent ahead of submission `number` on the copy
/// queue ([`COPY_LISTS`]).
pub(super) fn keep_copy(number: u64, (lease, list): Small) {
    lease.closed();
    COPY_LISTS
        .lock_or_poison()
        .push((number, Some(lease), list, Vec::new()));
}

/// Copies were sent to the copy queue ([`Host::copy_send`]) that its fence
/// is not yet signalled behind: signalled where the next host submission's
/// queue goes behind them ([`Host::behind_copies`]).
pub(super) static COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Since the last frame line: host submissions whose queue was to go behind
/// copies of the copy queue it was not behind yet ([`Host::behind_copies`]),
/// and of them those for which the copy queue had not reached them (a wait
/// was put on the queue).
pub(super) static COPY_WAITS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line: per [`CopyClass`], the copies the copy queue
/// was sent and their bytes; then its lists (each an `ExecuteCommandLists`
/// call of its own) and its fence signals.
pub(super) static COPY_COUNTS: [std::sync::atomic::AtomicU64; 2 * COPY_CLASSES + 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 * COPY_CLASSES + 2];
pub(super) const COPY_LIST_COUNT: usize = 2 * COPY_CLASSES;

/// Flushes one copy list's local counts into [`COPY_COUNTS`] and marks the
/// copy fence unsignalled behind it.
pub(super) fn flush_copy_counts(local: [u64; 2 * COPY_CLASSES]) {
    for (idx, val) in local.into_iter().enumerate() {
        if val != 0 {
            COPY_COUNTS[idx].fetch_add(val, Ordering::Relaxed);
        }
    }
    COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
    COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
}
pub(super) const COPY_SIGNAL_COUNT: usize = 2 * COPY_CLASSES + 1;

/// What a copy on the copy queue carries (for the counts only).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum CopyClass {
    /// The fed graphics heap (`crate::heapfeed`).
    Heap = 0,
    /// A buffer object's bytes (`crate::bufobj`, `crate::shadow::owned_sends`).
    Object = 1,
    /// A taken buffer's bytes (`crate::wcheap`, `crate::shadow::owned_sends`).
    Taken = 2,
    /// Pieces' bytes (`crate::pieces`, [`Host::pieces_send`]).
    Pieces = 3,
}

/// How many [`CopyClass`]es there are.
pub(super) const COPY_CLASSES: usize = 4;

/// A copy the copy queue makes ([`Host::copy_send`]): `len` bytes from
/// `offset` of upload buffer `from` to offset `at` of buffer `to` in the
/// card's memory.
pub(crate) struct CopyUp {
    pub(crate) class: CopyClass,
    pub(crate) to: ID3D12Resource,
    pub(crate) from: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
    pub(crate) arena: Option<usize>,
}

/// Disjoint ranges `[from, to)` of one buffer by their start, those that
/// touch joined.
/// Borrowed equivalent of [`CopyUp`] so callers can submit without cloning
/// `ID3D12Resource` COM pointers per copy.
pub(crate) struct CopyRef<'a> {
    pub(crate) class: CopyClass,
    pub(crate) to: &'a ID3D12Resource,
    pub(crate) from: &'a ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

#[derive(Default)]
pub(super) struct Spans(std::collections::BTreeMap<u64, u64>);

impl Spans {
    /// Add the bytes only if later writes do not already cover all of them.
    /// Reuse the predecessor found by the coverage check. A touching range
    /// on the left can usually grow in place.
    pub(super) fn add_if_uncovered(
        &mut self,
        from: u64,
        mut to: u64,
        scratch: &mut Vec<u64>,
    ) -> bool {
        use std::ops::Bound::{Excluded, Included};

        let mut extended = None;
        if let Some((&left, end)) = self.0.range_mut(..=from).next_back() {
            if *end >= to {
                return false;
            }
            if *end >= from {
                *end = to;
                extended = Some(left);
            }
        }
        // The predecessor already accounts for a key at `from`. Existing
        // spans never touch, so absorbing a successor cannot reach another.
        scratch.clear();
        scratch.extend(
            self.0
                .range((Excluded(from), Included(to)))
                .map(|(&a, _)| a),
        );
        if extended.is_some() && scratch.is_empty() {
            return true;
        }
        for &a in scratch.iter() {
            to = to.max(self.0.remove(&a).unwrap());
        }
        self.0.insert(extended.unwrap_or(from), to);
        true
    }

    /// A conflicting write starts a new run. Leave this run untouched on
    /// failure. Otherwise only the two immediate neighbours can touch.
    pub(super) fn try_add_disjoint(&mut self, from: u64, mut to: u64) -> bool {
        let start = match self.0.range(..to).next_back() {
            Some((_, &end)) if end > from => return false,
            Some((&left, &end)) if end == from => left,
            _ => from,
        };
        if let Some(right) = self.0.remove(&to) {
            to = right;
        }
        self.0.insert(start, to);
        true
    }

    /// Emptied for the next use, let go past [`KEEP_BYTES`] of entries
    /// (the map's guarded shrink, as `BTreeSet` reuse thresholds it).
    pub(super) fn reuse(&mut self) {
        self.0.reuse();
    }
}

// Keep the straightforward, independent operations for the reference planner.
#[cfg(test)]
impl Spans {
    /// Whether one range holds all of `[from, to)`.
    pub(super) fn covers(&self, from: u64, to: u64) -> bool {
        self.0
            .range(..=from)
            .next_back()
            .is_some_and(|(_, &end)| end >= to)
    }

    /// Whether a range shares a byte with `[from, to)`.
    pub(super) fn meets(&self, from: u64, to: u64) -> bool {
        self.0
            .range(..to)
            .next_back()
            .is_some_and(|(_, &end)| end > from)
    }

    pub(super) fn add(&mut self, mut from: u64, mut to: u64, scratch: &mut Vec<u64>) {
        if let Some((&a, &b)) = self.0.range(..=from).next_back()
            && b >= from
        {
            from = a;
            to = to.max(b);
        }
        scratch.clear();
        scratch.extend(self.0.range(from..=to).map(|(&a, _)| a));
        for &a in scratch.iter() {
            if let Some(b) = self.0.remove(&a) {
                to = to.max(b);
            }
        }
        self.0.insert(from, to);
    }
}

/// The copies `copies` in the order they were taken, as the copy
/// queue's runs: indices into `copies`, in order. The same bytes are the
/// same offsets of the same buffer (the destinations are buffers of their
/// own: no two alias). A copy all of whose bytes later copies write is left
/// out (those hold later bytes); a copy that writes a byte an earlier copy
/// of the run writes begins the next run, which the queue runs after it.
pub(super) fn copy_runs(copies: &[CopyRef<'_>]) -> Vec<Vec<usize>> {
    copy_runs_core(copies.len(), |i| {
        let c = &copies[i];
        (c.to.as_raw() as usize, c.at, c.len)
    })
}

#[derive(Default)]
pub(super) struct GenSpans {
    pub(super) gen_id: u32,
    pub(super) spans: Spans,
}

// Adapted from CNF-Larp (72dadfb). Prove that each destination is written
// in ascending, disjoint spans. Different buffers may be interleaved.
// Bound the scan's per-item work and keep the existing planner for all
// other cases, including empty and overflowing spans.
pub(super) fn ordered_copies(items: &[(usize, u64, u64, u32)]) -> bool {
    let mut ends = [(0usize, 0u64); 8];
    let mut used = 0;
    for &(id, at, end, _) in items {
        if end <= at || end == u64::MAX {
            return false;
        }
        if let Some((_, last)) = ends[..used].iter_mut().find(|(key, _)| *key == id) {
            if at < *last {
                return false;
            }
            *last = end;
        } else {
            if used == ends.len() {
                return false;
            }
            ends[used] = (id, end);
            used += 1;
        }
    }
    true
}

pub(super) fn copy_runs_core(
    n: usize,
    get: impl Fn(usize) -> (usize, u64, u64),
) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    thread_local! {
        static COPY_RUNS_SCRATCH: std::cell::RefCell<(
            Vec<(usize, u64, u64, u32)>,
            Vec<u8>,
            Spans,
            FastMap<usize, GenSpans>,
            Vec<u64>,
            u32,
        )> = std::cell::RefCell::new((
            Vec::new(),
            Vec::new(),
            Spans::default(),
            FastMap::default(),
            Vec::new(),
            0,
        ));
    }
    COPY_RUNS_SCRATCH.with(|cell| {
        let (items, state, cluster_spans, run_map, scratch, gen_ctr) = &mut *cell.borrow_mut();
        items.clear();
        if items.capacity() < n {
            items.reserve(n - items.capacity());
        }
        let mut any_zero = false;
        for i in 0..n {
            let (to, at, len) = get(i);
            if len == 0 {
                any_zero = true;
            }
            items.push((to, at, at.saturating_add(len), i as u32));
        }
        if n >= 16 && ordered_copies(items) {
            items.reuse();
            state.reuse();
            scratch.reuse();
            cluster_spans.reuse();
            return vec![(0..n).collect()];
        }
        // Sort by (buffer, start offset) so overlapping intervals on the same
        // buffer are contiguous connected components.
        items.sort_unstable_by_key(|&(to, at, _, _)| (to, at));

        // 0 = dropped (covered by later copies), 1 = kept & disjoint, 2 = kept & clustered.
        state.clear();
        state.resize(n, 1);
        let mut any_clustered = false;
        let mut kept_count = n;

        let mut start = 0usize;
        while start < n {
            let to = items[start].0;
            let mut max_end = items[start].2;
            let mut end = start + 1;
            while end < n && items[end].0 == to {
                let cur_at = items[end].1;
                if cur_at < max_end || (any_zero && cur_at <= max_end) {
                    if items[end].2 > max_end {
                        max_end = items[end].2;
                    }
                    end += 1;
                } else {
                    break;
                }
            }
            let clen = end - start;
            if clen == 1 {
                // Singleton: cannot be covered by or conflict with any other copy.
            } else if clen == 2 && !any_zero {
                let mut a = items[start];
                let mut b = items[start + 1];
                if a.3 > b.3 {
                    std::mem::swap(&mut a, &mut b);
                }
                // `a` is earlier than `b`.
                if b.1 <= a.1 && b.2 >= a.2 {
                    state[a.3 as usize] = 0;
                    kept_count -= 1;
                    // `b` is now alone in this component; stays `1` (disjoint).
                } else {
                    state[a.3 as usize] = 2;
                    state[b.3 as usize] = 2;
                    any_clustered = true;
                }
            } else if !any_zero
                && items[start].1 == items[end - 1].1
                && max_end != u64::MAX
                && items[start..end].iter().all(|item| item.2 == max_end)
            {
                // Sorted starts agree at both ends, and every write ends at
                // max_end. Only the last input write survives. The sort is
                // unstable, so take the greatest original index explicitly.
                let mut last = 0;
                for &(_, _, _, idx) in &items[start..end] {
                    state[idx as usize] = 0;
                    last = last.max(idx as usize);
                }
                state[last] = 1;
                kept_count -= clen - 1;
            } else {
                let cluster = &mut items[start..end];
                cluster.sort_unstable_by_key(|a| std::cmp::Reverse(a.3));
                cluster_spans.0.clear();
                let mut survivors = 0usize;
                let mut last_survivor = 0usize;
                for &(_, at, end_at, idx) in cluster.iter() {
                    if cluster_spans.add_if_uncovered(at, end_at, scratch) {
                        survivors += 1;
                        last_survivor = idx as usize;
                    } else {
                        state[idx as usize] = 0;
                        kept_count -= 1;
                    }
                }
                if survivors >= 2 {
                    for &(_, _, _, idx) in cluster.iter() {
                        if state[idx as usize] != 0 {
                            state[idx as usize] = 2;
                        }
                    }
                    any_clustered = true;
                } else if survivors == 1 {
                    // Only one copy survived in this component: disjoint in pass 2.
                    state[last_survivor] = 1;
                }
            }
            start = end;
        }

        if kept_count == 0 {
            items.reuse();
            state.reuse();
            scratch.reuse();
            cluster_spans.reuse();
            return Vec::new();
        }
        if !any_clustered {
            let mut only = Vec::with_capacity(kept_count);
            for (i, &st) in state.iter().enumerate() {
                if st != 0 {
                    only.push(i);
                }
            }
            items.reuse();
            state.reuse();
            scratch.reuse();
            cluster_spans.reuse();
            return vec![only];
        }

        // General pass 2: only clustered copies (`state == 2`) touch `run_map`.
        // Generation tagging avoids freeing `BTreeMap`s on every run split.
        *gen_ctr = gen_ctr.wrapping_add(1);
        if *gen_ctr == 0 {
            run_map.clear();
            *gen_ctr = 1;
        }
        // At least one copy survived pass 1.
        let mut runs = vec![Vec::new()];
        for i in 0..n {
            let st = state[i];
            if st == 0 {
                continue;
            }
            if st == 2 {
                let (to, at, len) = get(i);
                let end_at = at.saturating_add(len);
                let entry = run_map.entry(to).or_default();
                if entry.gen_id != *gen_ctr {
                    entry.spans.0.clear();
                    entry.gen_id = *gen_ctr;
                }
                if !entry.spans.try_add_disjoint(at, end_at) {
                    runs.push(Vec::new());
                    *gen_ctr = gen_ctr.wrapping_add(1);
                    if *gen_ctr == 0 {
                        run_map.clear();
                        *gen_ctr = 1;
                    }
                    let first = run_map.entry(to).or_default();
                    first.gen_id = *gen_ctr;
                    first.spans.0.clear();
                    first.spans.0.insert(at, end_at);
                }
            }
            runs.last_mut().unwrap().push(i);
        }
        if run_map
            .capacity()
            .saturating_mul(std::mem::size_of::<(usize, GenSpans)>())
            > KEEP_BYTES
        {
            run_map.clear();
            run_map.shrink_to_fit();
        }
        items.reuse();
        state.reuse();
        scratch.reuse();
        cluster_spans.reuse();
        runs
    })
}

#[cfg(test)]
mod oversized_generation_tests {
    use super::{downscaled, oversized_generation_warning};

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn an_output_larger_than_its_window_names_the_downscale() {
        // #2445: 4K frames in a 1440p window (a 1440p monitor's whole
        // screen, or a 1440p window on a 4K monitor): two thirds each way,
        // 56% more pixels made than shown.
        let (kw, kh, surplus) = downscaled((3840, 2160), (2560, 1440)).unwrap();
        assert!(close(kw, 2.0 / 3.0) && close(kh, 2.0 / 3.0) && close(surplus, 5.0 / 9.0));
        let said = oversized_generation_warning((3840, 2160), (2560, 1440)).unwrap();
        assert!(
            said.starts_with(
                "frame generation is making 3840x2160 frames shown in a 2560x1440 window, which scales them down (to 67% of their width and 67% of their height): 56% of each generated frame's pixels"
            ),
            "{said}"
        );
        assert!(said.contains("LARP_RESOLUTION=2560x1440"), "{said}");
        // 4K in a 1080p window: three quarters.
        assert!(close(
            downscaled((3840, 2160), (1920, 1080)).unwrap().2,
            0.75
        ));
    }

    #[test]
    fn a_stretched_window_scales_down_only_one_axis() {
        // 4K stretched across a 5120x1440 ultrawide client: scaled up across
        // (all its columns' samples shown), two thirds down.
        let (kw, kh, surplus) = downscaled((3840, 2160), (5120, 1440)).unwrap();
        assert!(close(kw, 1.0) && close(kh, 2.0 / 3.0) && close(surplus, 1.0 / 3.0));
        let said = oversized_generation_warning((3840, 2160), (5120, 1440)).unwrap();
        assert!(
            said.contains("(to 100% of their width and 67% of their height): 33%"),
            "{said}"
        );
        // A 5120x1440 output in a 3440x1440 window: across only.
        let (kw, kh, _) = downscaled((5120, 1440), (3440, 1440)).unwrap();
        assert!(close(kw, 3440.0 / 5120.0) && close(kh, 1.0));
    }

    #[test]
    fn an_output_that_fits_its_window_or_an_unknown_size_says_nothing() {
        assert_eq!(downscaled((2560, 1440), (2560, 1440)), None);
        // A 1440p output in a 4K window is scaled up: nothing to say.
        assert_eq!(downscaled((2560, 1440), (3840, 2160)), None);
        assert_eq!(downscaled((3840, 2160), (0, 0)), None);
        assert_eq!(
            oversized_generation_warning((1920, 1080), (2560, 1440)),
            None
        );
    }
}

#[cfg(test)]
mod copy_runs_tests {
    use super::*;

    #[test]
    fn copy_spans_bridge_neighbours_and_reject_conflicts_without_mutating() {
        let mut spans = Spans::default();
        let mut scratch = Vec::new();
        for start in [0, 8, 16, 24] {
            assert!(spans.try_add_disjoint(start, start + 4));
        }
        assert!(spans.try_add_disjoint(4, 8));
        assert!(!spans.try_add_disjoint(11, 16));
        assert_eq!(spans.0, [(0, 12), (16, 20), (24, 28)].into());
        assert!(spans.add_if_uncovered(10, 24, &mut scratch));
        assert!(!spans.add_if_uncovered(0, 28, &mut scratch));
        assert_eq!(spans.0, [(0, 28)].into());
    }

    #[test]
    fn repeated_copy_spans_keep_the_last_input_index() {
        let mut batch = Vec::new();
        for _ in 0..32 {
            batch.extend([(1, 12, 7), (2, 12, 7), (1, 19, 7)]);
        }
        let runs = copy_runs_core(batch.len(), |i| batch[i]);
        assert_eq!(runs, vec![vec![93, 94, 95]]);
        assert_eq!(runs, copy_runs_ref(&batch));

        // A shorter write at the same start, a partial overlap, and
        // an empty span must retain the general planner's semantics.
        for tail in [(1, 12, 5), (1, 18, 3), (1, 19, 0)] {
            batch.push(tail);
            assert_eq!(
                copy_runs_core(batch.len(), |i| batch[i]),
                copy_runs_ref(&batch)
            );
            batch.pop();
        }
    }

    fn copy_runs_ref(copies: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
        if copies.is_empty() {
            return Vec::new();
        }
        if copies.len() == 1 {
            return vec![vec![0]];
        }
        let mut later: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        let mut kept = vec![false; copies.len()];
        let mut scratch = Vec::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().rev() {
            let later = later.entry(to).or_default();
            if !later.covers(at, at + len) {
                kept[i] = true;
                later.add(at, at + len, &mut scratch);
            }
        }
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut run: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().filter(|(i, _)| kept[*i]) {
            if runs.is_empty() || run.get(&to).is_some_and(|s| s.meets(at, at + len)) {
                runs.push(Vec::new());
                run.clear();
            }
            run.entry(to).or_default().add(at, at + len, &mut scratch);
            if let Some(last) = runs.last_mut() {
                last.push(i);
            }
        }
        runs
    }

    #[test]
    fn ordered_copies_preserve_interleaved_destinations_and_reject_ambiguity() {
        let mut batch: Vec<_> = (0..128u64)
            .map(|i| ((i % 8) as usize, i / 8 * 4, 4))
            .collect();
        let check = |batch: &[(usize, u64, u64)], ordered| {
            let items: Vec<_> = batch
                .iter()
                .enumerate()
                .map(|(i, &(id, at, len))| (id, at, at.saturating_add(len), i as u32))
                .collect();
            assert_eq!(ordered_copies(&items), ordered);
            assert_eq!(
                copy_runs_core(batch.len(), |i| batch[i]),
                copy_runs_ref(batch)
            );
        };
        check(&batch, true);
        for tail in [(0, 63, 4), (0, 0, 4), (8, 64, 4), (0, 64, 0)] {
            batch.push(tail);
            check(&batch, false);
            batch.pop();
        }
        assert!(!ordered_copies(&[(0, u64::MAX - 1, u64::MAX, 0)]));
    }

    #[test]
    fn copy_runs_matches_reference_fuzz() {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let fixed: Vec<Vec<(usize, u64, u64)>> = vec![
            vec![],
            vec![(1, 0, 16)],
            vec![(1, 0, 20), (1, 0, 10), (1, 10, 10)],
            vec![(1, 5, 10), (1, 0, 10), (1, 10, 10)],
            vec![(1, 0, 10), (1, 10, 10), (1, 5, 10)],
            vec![(1, 5, 0), (1, 0, 5), (1, 5, 10)],
            vec![(1, 0, 5), (1, 5, 0), (1, 5, 10)],
            vec![(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
        ];
        for case in &fixed {
            let expected = copy_runs_ref(case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fixed case failed: {case:?}");
        }
        for _ in 0..2000 {
            let n = (next() % 40) as usize;
            let bufs = 1 + (next() % 5) as usize;
            let max_off = 1 + (next() % 64);
            let mut case = Vec::with_capacity(n);
            for _ in 0..n {
                let to = 1 + (next() as usize % bufs);
                let at = next() % max_off;
                let len = if next() % 20 == 0 {
                    0
                } else {
                    1 + (next() % 16)
                };
                case.push((to, at, len));
            }
            let expected = copy_runs_ref(&case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fuzz case failed: {case:?}");
        }
    }
}

/// The report's line of the copy queue, per frame: copies and
/// megabytes by [`CopyClass`], lists and fence signals, and the host
/// submissions put behind it ([`Host::behind_copies`]) with those it had
/// not reached. Said only when there is something to say.
pub(crate) fn copy_line(frames: f64) {
    let c: [u64; 2 * COPY_CLASSES + 2] =
        std::array::from_fn(|i| COPY_COUNTS[i].swap(0, Ordering::Relaxed));
    let waits = COPY_WAITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if c.iter().all(|&v| v == 0) && waits == [0, 0] {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let class = |k: CopyClass| (n(c[2 * k as usize]), mb(c[2 * k as usize + 1]));
    let [h, o, t, w] = [
        CopyClass::Heap,
        CopyClass::Object,
        CopyClass::Taken,
        CopyClass::Pieces,
    ]
    .map(class);
    // With `LARP_CARD_TIMES` an INFO line: what the copy queue carries over the bus each frame.
    macro_rules! copy_say {
        ($($t:tt)*) => {
            if crate::cardzones::times() { tracing::info!($($t)*) } else { tracing::debug!($($t)*) }
        };
    }
    copy_say!(
        "the copy queue per frame: copies sent (MB) of the fed graphics heap {:.1} ({:.2}), of buffer objects {:.1} \
         ({:.2}), of taken buffers {:.1} ({:.2}), of pieces {:.1} ({:.2}); {:.1} lists, {:.1} fence \
         signals; host submissions put behind it {:.1}, of them {:.1} it had not reached",
        h.0,
        h.1,
        o.0,
        o.1,
        t.0,
        t.1,
        w.0,
        w.1,
        n(c[COPY_LIST_COUNT]),
        n(c[COPY_SIGNAL_COUNT]),
        n(waits[0]),
        n(waits[1]),
    );
}

/// Collects leases and held shadows from every finished entry in `pool`
/// (`submission <= finished`), removing every finished entry but the
/// one list kept for immediate reuse (the first finished, in pool
/// order); unfinished entries keep their order. Finished lists past
/// the reused one are dropped here, not left in the pool as zombies
/// with neither lease nor held shadows; the caller offloads leases
/// and held shadows to the reaper, off the submit path.
pub(super) fn take_finished_small<Le, Li, H>(
    pool: &mut Vec<(u64, Option<Le>, Li, Vec<H>)>,
    finished: u64,
) -> (Option<Li>, Vec<Le>, Vec<H>) {
    let mut dropped_leases = Vec::new();
    let mut dropped_held = Vec::new();
    let mut kept = None;
    let mut i = 0;
    while i < pool.len() {
        if pool[i].0 <= finished {
            let (_, lease, list, held) = pool.remove(i);
            if let Some(l) = lease {
                dropped_leases.push(l);
            }
            if !held.is_empty() {
                dropped_held.extend(held);
            }
            if kept.is_none() {
                kept = Some(list);
            }
        } else {
            i += 1;
        }
    }
    (kept, dropped_leases, dropped_held)
}

/// Sums the byte footprint of finished `held` shadows for the reaper's
/// budget accounting (`REAPER_BYTE_BUDGET`). Saturates on overflow so an
/// oversized batch always takes the over-budget inline drop path.
pub(super) fn held_shadow_bytes<S>(held: &[S], len_of: impl Fn(&S) -> u64) -> usize {
    held.iter().fold(0usize, |acc, s| {
        acc.saturating_add(usize::try_from(len_of(s)).unwrap_or(usize::MAX))
    })
}

#[cfg(test)]
mod tests {
    use super::{held_shadow_bytes, take_finished_small};

    #[test]
    fn take_finished_small_drains_all_finished_leases_and_held_while_reusing_one_list() {
        let mut pool = vec![
            (
                10u64,
                Some("lease-10"),
                "list-10",
                vec!["shadow-10a", "shadow-10b"],
            ),
            (12u64, Some("lease-12"), "list-12", vec!["shadow-12"]),
            (15u64, Some("lease-15"), "list-15", vec!["shadow-15"]),
        ];

        // When nothing has finished yet, pool is untouched.
        let (kept0, leases0, held0) = take_finished_small(&mut pool, 9);
        assert_eq!(kept0, None);
        assert!(leases0.is_empty());
        assert!(held0.is_empty());
        assert_eq!(pool.len(), 3);

        let (kept, leases, held) = take_finished_small(&mut pool, 12);
        assert_eq!(kept, Some("list-10"));
        assert_eq!(leases, vec!["lease-10", "lease-12"]);
        assert_eq!(held, vec!["shadow-10a", "shadow-10b", "shadow-12"]);

        // Finished entries leave the pool (no lease-less zombies):
        // only in-flight entry 15 remains, untouched.
        assert_eq!(pool.len(), 1);
        assert!(
            pool.iter().all(|(n, ..)| *n != 12),
            "finished entry 12 is drained, not kept as a zombie"
        );
        let e15 = pool
            .iter()
            .find(|(n, ..)| *n == 15)
            .expect("in-flight entry 15 untouched");
        assert_eq!(e15.1, Some("lease-15"));
        assert_eq!(e15.3, vec!["shadow-15"]);

        // Once 15 finishes, it too drains (its list is the reused one).
        let (kept, leases, held) = take_finished_small(&mut pool, 15);
        assert_eq!(kept, Some("list-15"));
        assert_eq!(leases, vec!["lease-15"]);
        assert_eq!(held, vec!["shadow-15"]);
        assert!(pool.is_empty());
    }

    #[test]
    fn held_shadow_bytes_sums_and_saturates_for_reaper_budget() {
        assert_eq!(held_shadow_bytes::<u64>(&[], |&b| b), 0);
        assert_eq!(
            held_shadow_bytes(&[4096u64, 16 << 20, 8 << 20], |&b| b),
            4096 + (24 << 20)
        );
        assert_eq!(held_shadow_bytes(&[u64::MAX, 16u64], |&b| b), usize::MAX);
    }
}
