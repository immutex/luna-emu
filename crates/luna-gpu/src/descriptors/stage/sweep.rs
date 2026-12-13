use super::consts::*;
use super::counts::*;
use super::kept::*;
use super::live::*;
use super::mine::*;
use super::order::*;
use super::ranged::*;
use super::shared::*;
use super::table::*;
use super::*;

/// Sweeps up to `ceil(allocated / 16)` allocated pages of `table` starting at
/// `*cursor` (wrapping around `0..PAGES`), collecting expired `Ended::Kept`
/// entries into `retired` outside `e.kept` locks while synchronizing
/// `ranged.remove()` under `e.kept` only when `kept.range.is_some()`.
pub(super) fn sweep_table_incremental(
    table: &Table,
    ranged: &Mutex<Option<Ranged<u32, u32>>>,
    let_go: N,
    cursor: &AtomicUsize,
    now: u64,
    retired: &mut Vec<Ended>,
) -> usize {
    let alloc_count = table.0.iter().filter(|p| p.get().is_some()).count();
    if alloc_count == 0 {
        return 0;
    }
    // A quarter of the pages per sweep touched ~36 MB of entries at
    // ~125 pages; a sixteenth still recycles every page within ~64
    // frames (sweeps run every SWEEP_FRAMES) at a quarter of the cost.
    let budget = alloc_count.div_ceil(16);
    let start = cursor.load(Relaxed) % PAGES;
    let mut swept = 0usize;
    let mut next_cursor = start;
    for offset in 0..PAGES {
        let p = (start + offset) % PAGES;
        next_cursor = (p + 1) % PAGES;
        let Some(page) = table.0[p].get() else {
            continue;
        };
        for (n, e) in page.iter().enumerate() {
            let used = e.used.load(Relaxed);
            if used == 0 {
                continue;
            }
            let key = e.key.load(Acquire);
            if key != 0 && used + IDLE_FRAMES >= now {
                continue;
            }
            // (Busy: a making; looked at again next time.) The idle
            // re-read and the key clear happen under the lock: a maker
            // between the loads above would pair stale `used` with its
            // fresh key and evict the view it just made.
            let Ok(mut held) = e.kept.try_lock() else {
                continue;
            };
            let key = e.key.load(Acquire);
            if key != 0 {
                if e.used.load(Relaxed) + IDLE_FRAMES >= now
                    || e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_err()
                {
                    continue;
                }
                moved_now();
            }
            if e.key.load(Acquire) != 0 {
                continue;
            }
            e.used.store(0, Relaxed);
            // Its key cleared, then its place: it answers no more, and
            // ends.
            e.view.store(std::ptr::null_mut(), Release);
            if let Some(kept) = held.take() {
                count(let_go);
                if kept.range.is_some()
                    && let Some(ranged) = ranged.lock_or_poison().as_mut()
                {
                    ranged.remove((p * PAGE + n) as u32);
                }
                retired.push(Ended::Kept(kept));
            }
        }
        swept += 1;
        if swept >= budget {
            break;
        }
    }
    cursor.store(next_cursor, Relaxed);
    swept
}

/// Every [`SWEEP_FRAMES`] frames: lets go of the kept views no list used
/// for [`IDLE_FRAMES`] frames and of those that answer no more, and ends
/// the sets of threads that make views no more. Called before a submission
/// starts, by the thread that submits.
pub(crate) fn sweep() {
    static SWEPT: AtomicU64 = AtomicU64::new(0);
    static TABLE_CURSOR: AtomicUsize = AtomicUsize::new(0);
    static PLACED_CURSOR: AtomicUsize = AtomicUsize::new(0);
    let frame = crate::frame::current();
    let last = SWEPT.load(Relaxed);
    if frame < last + SWEEP_FRAMES
        || SWEPT
            .compare_exchange(last, frame, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let now = frame + 1;
    let mut retired: Vec<Ended> = Vec::new();
    for (table, ranged, let_go, cursor) in [
        (&TABLE, &RANGED, N::LetGo, &TABLE_CURSOR),
        (
            &PLACED_TABLE,
            &RANGED_ENTRIES,
            N::LetGoPlaced,
            &PLACED_CURSOR,
        ),
    ] {
        sweep_table_incremental(table, ranged, let_go, cursor, now, &mut retired);
    }
    // 16 of the 64 SHARED shards per sweep (full cycle 4 sweeps ≈ 16
    // frames): scanning every shard here made the submitter lock and
    // walk all shared views every SWEEP_FRAMES.
    static SHARED_CURSOR: AtomicUsize = AtomicUsize::new(0);
    let shards = 16.min(SHARED.len());
    let start = SHARED_CURSOR.load(Relaxed) % SHARED.len();
    SHARED_CURSOR.store((start + shards) % SHARED.len(), Relaxed);
    for i in 0..shards {
        let shared = &SHARED[(start + i) % SHARED.len()];
        // (Retired and let go after the locks, batched with table sweeps.)
        let mut gone: Vec<Arc<Kept>> = Vec::new();
        let mut unindexed: Vec<Arc<Kept>> = Vec::new();
        if let Some(shared) = shared.lock_or_poison().as_mut() {
            let idle: Vec<u64> = shared
                .iter()
                .filter(|(_, view)| view.used.load(Relaxed) + IDLE_FRAMES < now)
                .map(|(key, _)| *key)
                .collect();
            gone.extend(idle.iter().filter_map(|key| shared.remove(key)));
            if gone.iter().any(|view| view.range.is_some())
                && let Some(ranged) = RANGED_PLACED.lock_or_poison().as_mut()
            {
                unindexed.extend(
                    gone.iter()
                        .filter(|view| view.range.is_some())
                        .filter_map(|view| ranged.remove(view.key)),
                );
            }
            count_n(N::LetGoPlaced, gone.len() as u64);
        }
        // Out of their map and its index, move into `retired` before dropping `unindexed`
        // so the last `Arc` ref stays alive until the batched `retire_all` below.
        retired.extend(gone.into_iter().map(Ended::Kept));
        drop(unindexed);
    }
    if !retired.is_empty() {
        retire_all(retired);
    }
    // Threads that make views of per-frame memory no more: their sets end.
    // Dead threads (their `Mine` dropped with them, slots returned in
    // `Mine::drop`) leave no entry behind.
    let mines: Vec<Arc<Mutex<Mine>>> = {
        let mut all = MINES.lock_or_poison();
        all.retain(|m| m.strong_count() > 0);
        all.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    for mine in mines {
        let Ok(mut mine) = mine.try_lock() else {
            continue;
        };
        if frame >= mine.framed_in + 4 * SWEEP_FRAMES {
            mine.next_set(frame);
            mine.give_back_slots();
        }
    }
}

/// What [`carry`] made of a placed buffer view named whole in its record,
/// at the title's call: bytes of the fed heap, or why not.
#[derive(Clone, Copy)]
pub(crate) enum Way {
    /// Bytes of the fed heap: the record carries their place and no view
    /// is made.
    Bytes,
    /// Made as a view: typed; unordered access; its buffer or bytes not
    /// wholly in the fed heap (outside the graphics heap, or no heap fed).
    Typed,
    Unordered,
    Outside,
}
