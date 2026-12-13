use super::ask::*;
use super::guards::*;
use super::journal::*;
use super::*;

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
pub(super) const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
pub(super) const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Each group of sorted page ranges `pieces` ([`AHEAD_GAP`] and
/// [`AHEAD_MAX`] grouping, conditions verbatim — including `last +
/// AHEAD_GAP` as written): `each` gets the group slice and its first and
/// last pages. Groups partition `pieces` in order.
pub(super) fn each_ahead_group(
    pieces: &[(usize, usize)],
    mut each: impl FnMut(&[(usize, usize)], usize, usize),
) {
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        each(&pieces[i..k], first, last);
        i = k;
    }
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in one run). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    if kept() {
        return;
    }
    let _zone = luna_tracy::zone!("write watch: ask ahead");
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    // Known views would fail the asking of every run they are in: left to
    // `writes`, which guards them.
    {
        let g = guards();
        let before = pieces.len();
        pieces.retain(|p| !known_view(&g, p.0));
        for _ in pieces.len()..before {
            crate::vmcalls::spared();
        }
    }
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = journal_write();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    let j = &mut *j;
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    each_ahead_group(&pieces, |group, _, _| ask_run(j, group));
    #[cfg(feature = "diagnostics")]
    calls::covering(&j.ahead, ranges);
    normalize_ahead(&mut j.ahead);
}

/// Sorts and merges overlapping or adjacent `[first, last)` page runs in
/// `ahead` so `ahead_covers` can answer queries in O(log K) via binary search.
/// Merging is sound because every run in `ahead` was queried under the same
/// `Journal::ahead_asked` timestamp, so the union of `ahead` is the exact set
/// of pages whose `Journal::written` entries are current for `ahead_asked`.
pub(super) fn normalize_ahead(ahead: &mut Vec<(usize, usize)>) {
    if ahead.len() <= 1 {
        return;
    }
    ahead.sort_unstable();
    let mut write = 0usize;
    for read in 1..ahead.len() {
        let (start, end) = ahead[read];
        if start <= ahead[write].1 {
            ahead[write].1 = ahead[write].1.max(end);
        } else {
            write += 1;
            ahead[write] = (start, end);
        }
    }
    ahead.truncate(write + 1);
}

/// Inserts `[first, last)` into an already-normalized (sorted, disjoint,
/// non-adjacent) `ahead` vector, merging any overlapping or adjacent runs in
/// place so `ahead_covers` remains valid immediately after every insert.
pub(super) fn insert_ahead_run(ahead: &mut Vec<(usize, usize)>, mut first: usize, mut last: usize) {
    if first >= last {
        return;
    }
    // First index whose end >= first (could overlap or touch on the left).
    let lo = ahead.partition_point(|&(_, b)| b < first);
    let mut hi = lo;
    while hi < ahead.len() && ahead[hi].0 <= last {
        first = first.min(ahead[hi].0);
        last = last.max(ahead[hi].1);
        hi += 1;
    }
    if lo == hi {
        ahead.insert(lo, (first, last));
    } else {
        ahead[lo] = (first, last);
        if hi > lo + 1 {
            ahead.drain(lo + 1..hi);
        }
    }
}

/// Whether the normalized (sorted, disjoint) page runs in `ahead` cover
/// `[first, last)`.
#[inline]
pub(super) fn ahead_covers(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let i = ahead.partition_point(|&(a, _)| a <= first);
    i > 0 && first <= last && last <= ahead[i - 1].1
}

/// Asks about any non-view byte ranges in `ranges` not yet covered by `ahead`
/// (already normalized), merging each successful ask into `ahead` immediately
/// so later ranges covered by the union of earlier asks in the same batch do
/// not trigger redundant kernel calls. Returns the raw `(first, last)` page
/// pairs passed to `ask` for `calls::covering` diagnostics.
pub(super) fn ask_once_uncovered(
    ahead: &mut Vec<(usize, usize)>,
    ranges: &[(usize, usize)],
    mut is_known_view: impl FnMut(usize) -> bool,
    mut ask: impl FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    // Phase A: the uncovered page ranges. Phase B: sort and group them
    // (`ask_ahead`'s grouping) so close ranges take one kernel ask and
    // one insert instead of an ask and a memmove each; a run whose ask
    // fails (or whose first page is known view memory) falls back to
    // the per-range asks below, preserving the old granularity.
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !ahead_covers(ahead, first, last) {
            candidates.push((first, last));
        }
    }
    candidates.sort_unstable();
    let mut added = Vec::new();
    each_ahead_group(&candidates, |run, first, last| {
        if is_known_view(first) {
            ask_ranges(ahead, run, &mut is_known_view, &mut ask, &mut added);
        } else if ask(first, last) {
            added.push((first, last));
            insert_ahead_run(ahead, first, last);
        } else {
            ask_ranges(ahead, run, &mut is_known_view, &mut ask, &mut added);
        }
    });
    added
}

/// Per-range asks of `ask_once_uncovered`'s fallback (and its original
/// form): covered and known-view ranges are skipped, the rest asked
/// and merged into `ahead` at once.
fn ask_ranges(
    ahead: &mut Vec<(usize, usize)>,
    run: &[(usize, usize)],
    is_known_view: &mut impl FnMut(usize) -> bool,
    ask: &mut impl FnMut(usize, usize) -> bool,
    added: &mut Vec<(usize, usize)>,
) {
    for &(first, last) in run {
        if ahead_covers(ahead, first, last) || is_known_view(first) {
            continue;
        }
        if ask(first, last) {
            added.push((first, last));
            insert_ahead_run(ahead, first, last);
        }
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in one run the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
pub(super) static SLOW: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
pub(super) fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if kept() {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        j.ahead.clear();
    }
}

/// A submission asks the kernel once, before its first refresh, about
/// every range its lists refresh: asks about `ranges` as [`ask_ahead`]
/// does, and lets that asking stand until [`ask_once_end`].
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. The journal answers all of them from one asking made when
/// the submission starts (one run, with card buffers: 375-450 ms a frame
/// against 573-647, the picture unchanged over four minutes).
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    let _zone = luna_tracy::zone!("write watch: one asking");
    ask_once_end();
    ask_ahead(ranges);
    let mut j = journal_write();
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (one run: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    let mut ahead = std::mem::take(&mut j.ahead);
    // One guards lock for the whole uncovered pass (snapshot semantics:
    // a page becoming view memory mid-pass fails its ask harmlessly, a
    // remapped-to-watched page is re-checked by `writes` itself).
    let guards = guards();
    let added = ask_once_uncovered(
        &mut ahead,
        ranges,
        |first| {
            if known_view(&guards, first) {
                crate::vmcalls::spared();
                true
            } else {
                false
            }
        },
        |first, last| ask_kernel(j, first, last),
    );
    j.ahead = ahead;
    #[cfg(feature = "diagnostics")]
    if !added.is_empty() {
        calls::covering(&added, ranges);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = added;
    j.kept = !j.ahead.is_empty();
    KEPT.store(j.kept, Ordering::Release);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !kept() {
        return;
    }
    let mut j = journal_write();
    if j.kept {
        j.kept = false;
        KEPT.store(false, Ordering::Release);
        j.ahead.clear();
    }
}
