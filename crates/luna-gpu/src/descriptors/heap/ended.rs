use super::dropheap::*;
use super::heapimpl::*;
use super::shaderheaps::*;
use super::stripes::*;
use super::viewsmeta::*;
use super::waiting::*;
use super::*;

/// Table entries whose view a release ended ([`forget`]): the last
/// [`ENDED_LOG`] of them as (count after it, entry), and in [`ENDED_COUNT`]
/// how many there were. For what keeps, from one frame to the next, what a
/// slot's view reads without a draw naming the slot (`crate::draw`'s pass
/// over the buffer views shaders pick by index): it hears of a release
/// here. A table's entry hears of it at once (`stage::forgot`).
pub(super) static ENDED: std::sync::Mutex<std::collections::VecDeque<(u64, u32)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
pub(super) static ENDED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Entries [`ENDED`] keeps: after more releases than this between two asks,
/// the asker is told that it does not have them all, and the pass looks at
/// every buffer slot of the heap. A streaming burst (aiming, upstream
/// #3919: 14,000-16,000 streamed buffers made a frame, 34,000-42,000 views)
/// can end more than the 65,536 the log kept when the title lets the
/// buffers it streamed before go. 262,144 holds such a frame several times
/// over; at 16 bytes an entry the log holds 4 MiB once full.
pub(super) const ENDED_LOG: usize = 1 << 18;

/// How many table entries releases have ended so far. A record read after
/// this count names a view a later release ends only with a later count.
pub(crate) fn ended_count() -> u64 {
    ENDED_COUNT.load(std::sync::atomic::Ordering::SeqCst)
}

/// Periodic sweeper: clears static shader-visible descriptor slots whose
/// view-table entry was forgotten by [`forget`], writing a type-matched null
/// descriptor and retiring the pinned `ID3D12Resource` COM reference via
/// `host::retire`.
///
/// The descriptor-heap overwrite itself is deferred via `stage::Order` until
/// every command list that was live when the `VIEWS` generations snapshot was
/// taken has finished and been reset (`stage::order_passed(stamp)`), so no
/// pre-forget command list can observe a null descriptor where it expected the
/// forgotten resource.
pub(crate) fn sweep_stale_kept() -> usize {
    sweep_stale_kept_with(false)
}

/// Synchronous [`sweep_stale_kept`] for frame-reset reclamation
/// (`host::flights::settling::reclaim_for_frame_reset`): called only after
/// `settle_for_suspend` has drained all in-flight GPU work, so it bypasses the
/// `stage::order_passed` deferral and immediately clears every forgotten view's
/// pinned `ID3D12Resource` reference (releasing old alias-pool heaps before the
/// title allocates the new resolution's render targets).
pub(crate) fn sweep_stale_kept_for_reset() -> usize {
    sweep_stale_kept_with(true)
}

fn sweep_stale_kept_with(force: bool) -> usize {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    static LAST_ENDED: AtomicU64 = AtomicU64::new(0);
    static PENDING: Mutex<Option<(u64, Vec<u32>)>> = Mutex::new(None);

    let ready_generations = {
        let mut pending = PENDING.lock_or_poison();
        if force {
            // Discard any stale pre-reset snapshot so we sweep against the
            // current `VIEWS` generations after the title's reset releases.
            pending.take();
            None
        } else if let Some((stamp, _)) = pending.as_ref() {
            if stage::order_passed(*stamp) {
                pending.take().map(|(_, gens)| gens)
            } else {
                return 0;
            }
        } else {
            None
        }
    };

    let generations = match ready_generations {
        Some(gens) => gens,
        None => {
            let ended = ENDED_COUNT.load(Ordering::Acquire);
            if !force && ended == LAST_ENDED.load(Ordering::Relaxed) {
                return 0;
            }
            LAST_ENDED.store(ended, Ordering::Relaxed);

            let generations: Vec<u32> = {
                let views = VIEWS.lock_or_poison();
                views.list.iter().map(|(_, g)| *g).collect()
            };
            if !force {
                // Take the list-order stamp *after* snapshotting generations so any
                // entry already forgotten in `generations` was forgotten strictly
                // before `stamp`.
                let stamp = stage::order_serial();
                if !stage::order_passed(stamp) {
                    *PENDING.lock_or_poison() = Some((stamp, generations));
                    return 0;
                }
            }
            generations
        }
    };

    let heaps = SHADER_HEAPS.read_or_poison();
    let mut cleared = 0usize;
    for &(start, _, at) in heaps.iter() {
        // SAFETY: SHADER_HEAPS read lock keeps every listed Heap alive until
        // after we drop the guard.
        let heap = unsafe { &*(at as *const Heap) };
        if heap.samplers() {
            continue;
        }
        let Some(Some(host)) = heap.host.get() else {
            continue;
        };
        let Some(step) = increment(heap.desc.kind) else {
            continue;
        };
        cleared += host.sweep_stale_kept(start, u64::from(step), &generations);
    }
    if cleared > 0 {
        static CLEARED_WINDOW: AtomicU64 = AtomicU64::new(0);
        static CLEARED_TOTAL: AtomicU64 = AtomicU64::new(0);
        static LAST_INFO: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        CLEARED_WINDOW.fetch_add(cleared as u64, Ordering::Relaxed);
        let total = CLEARED_TOTAL.fetch_add(cleared as u64, Ordering::Relaxed) + cleared as u64;
        let now = std::time::Instant::now();
        let should_log = {
            let mut last = LAST_INFO.lock_or_poison();
            if last.is_none_or(|t| now.duration_since(t) >= std::time::Duration::from_secs(60)) {
                *last = Some(now);
                true
            } else {
                false
            }
        };
        if should_log {
            let window = CLEARED_WINDOW.swap(0, Ordering::Relaxed);
            tracing::info!(
                unpinned_window = window,
                unpinned_total = total,
                "descriptor sweep: unpinned {window} stale static kept slots ({total} total)"
            );
        } else {
            tracing::debug!(
                cleared,
                "descriptor sweep: unpinned stale static kept slots"
            );
        }
    }
    cleared
}

/// The table entries whose views releases ended with counts in
/// `(after, upto]`; `None` if the log no longer has them all.
pub(crate) fn ended_in(after: u64, upto: u64) -> Option<Vec<u32>> {
    if upto <= after {
        return Some(Vec::new());
    }
    ended_from(&ENDED.lock_or_poison(), after, upto)
}

/// [`ended_in`] of `log`.
pub(super) fn ended_from(
    log: &std::collections::VecDeque<(u64, u32)>,
    after: u64,
    upto: u64,
) -> Option<Vec<u32>> {
    super::log_range(log, after, upto, |e| (e.0, e.1))
}

/// Adds `ended` (count after it, entry) to `log`, which keeps the last
/// [`ENDED_LOG`].
pub(super) fn log_ended(log: &mut std::collections::VecDeque<(u64, u32)>, ended: (u64, u32)) {
    super::log_push(log, ENDED_LOG, ended);
}

/// The table entry the record at `handle` names, if it names one: a view of
/// a resource object, which that resource's release ends ([`forget`]). A
/// view its record holds whole is of no resource object.
pub(crate) fn entry_at(handle: u64) -> Option<u32> {
    if handle == 0 {
        return None;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    (tag == VIEW_TAG && generation >> KIND_SHIFT == 0).then_some(i)
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    WAITING.lock_or_poison().remove(&resource);
    let mut views = VIEWS.lock_or_poison();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    // Under the views' lock, after the generation is changed: a record read
    // after a count names no view this release ended at or before it.
    let mut ended = ENDED.lock_or_poison();
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        // (The count is given under the log's lock: the log's are in order.)
        log_ended(
            &mut ended,
            (
                ENDED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1,
                i,
            ),
        );
        // Under the lock: a staged view made of the entry after this asks
        // for its generation and finds the new one.
        stage::forgot(i, generation);
    }
}
