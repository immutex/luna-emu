use super::line::*;
use super::relay::*;
use super::relaymark::*;
use super::*;

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
    // Kept held across the settle, as the submission lock is by `submit`'s
    // callers: the landing thread never takes it.
    let _submitted = host.submitted.lock_or_poison();
    drop(locking);
    host.settle(why);
}

/// [`settle_now`] for a fence the title blocks on.
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// [`settle_now`] for a queue the title suspends (`crate::queue`): what it
/// was given has run when the call returns.
pub(crate) fn settle_for_suspend() {
    settle_now(WHY_SYNC);
}

/// Drains in-flight GPU work and synchronously reclaims transient/idle VRAM
/// before a title frame reset or upscaler toggle (`crate::dlss::resetting` /
/// `destroy_context`). Prevents transient double-allocation of old + new render
/// targets from crossing WDDM's VRAM budget and triggering permanent PCIe
/// demotion (3 FPS collapse).
pub(crate) fn reclaim_for_frame_reset() {
    crate::sharpen::clear_copy();
    if HOST.get().is_none() {
        bury(finished(), true);
        return;
    }
    settle_for_suspend();
    // Recycle any landed host lists inline so their kept COM/DLSS Feature refs
    // drop immediately instead of waiting on the async `larp-land` thread.
    let landed = {
        let mut l = line();
        std::mem::take(&mut l.landed)
    };
    crate::list::recycle_batch(landed);
    let fin = finished();
    bury(fin, true);
    crate::dlssfg::release_for_frame_reset();
    crate::hudless::clear_for_reset();
    let dropped_mips = crate::mips::drop_kept_for_reset();
    crate::descriptor::stage::sweep();
    let swept_kept = crate::descriptor::sweep_stale_kept_for_reset();
    let trimmed_pools = crate::poolheap::trim_freed_layouts();
    crate::shadow::let_go_idle();
    let now = now_ms();
    // Mark newly-reusable upload arenas with the real timestamp first, then
    // expire them past `staging::IDLE_MS` (5 s) without storing a future clock.
    let expire_now = now.saturating_add(60_000);
    for t in [now, expire_now] {
        crate::shadow::trim_uploads(fin, t);
        crate::heapfeed::trim_uploads(fin, t);
        crate::texevents::trim_uploads(fin, t);
        crate::pieces::trim_uploads(fin, t);
    }
    trim_host_list_spares(u64::MAX);
    crate::allocators::trim_idle(u64::MAX);
    // Drop everything retired by the sweeps above synchronously before the
    // title allocates its new render targets.
    bury(finished(), true);
    let mem = crate::cardmem::figures();
    tracing::info!(
        dropped_mips_mb = dropped_mips >> 20,
        swept_kept,
        trimmed_pools,
        used_mb = mem.map_or(0, |f| f.used >> 20),
        budget_mb = mem.map_or(0, |f| f.budget >> 20),
        "frame reset: drained GPU and reclaimed transient VRAM"
    );
}

/// For tests: marks the line as being landed (a settle then waits), or
/// done and tells the waiters, as the thread that lands flights does. The
/// line is the process's: a settle in another test running meanwhile waits
/// with it, for no longer than the landing lasts.
#[cfg(test)]
pub(crate) fn set_line_landing(landing: bool) {
    line().settling = landing;
    if !landing {
        LINE_LANDED.notify_all();
    }
}

/// Since the last frame-rate line, with [`late`]: the most host lists
/// waiting in [`Line::landed`] at once, and the longest time in
/// microseconds from a flight's landing to the reset of its lists.
pub(crate) static LAND_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The lander ([`late`]): resets the host lists of landed flights and keeps
/// them for reuse, as a queue does for the lists it ran
/// (`crate::list::recycle`: descriptor slots, scratch chunks, allocator
/// leases, each behind a lock of its own). A thread of its own, so that a
/// wait elsewhere (the helper's for the card or for a queue's release)
/// never leaves landed lists piling up with what they hold. It waits only
/// on the line's lock and [`LINE_LANDED`], and takes the whole list at
/// once; it is the only thread that takes from it, so nothing is given
/// back twice. No one waits for the list to drain: the count of lists in
/// the air ([`LATE_MOST`]) leaves landed lists out. It never ends; the
/// process ends it.
pub(crate) fn lander() {
    frame_thread();
    loop {
        let landed = {
            let mut line = line();
            while line.landed.is_empty() {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut line.landed)
        };
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Land);
        let earliest = landed.iter().map(|(at, _, _)| *at).min();
        crate::list::recycle_batch(landed);
        if let Some(at) = earliest {
            LAND_STATS[1].fetch_max(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

/// The thread that looks at what queues hold once something was landed
/// away from a queue's own calls ([`late`]; it takes locks a waiter may
/// hold). It never ends; the process ends it.
pub(crate) fn late_helper() {
    frame_thread();
    loop {
        {
            let mut line = line();
            while !line.poke {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.poke = false;
        }
        let _zone = luna_tracy::zone!("queues looked at after a landing");
        crate::queue::release_held(crate::queue::Releaser::Helper);
    }
}

/// Starts the threads of [`late`], once: the one that looks at what
/// queues hold, the lander, and the one that lands flights.
pub(crate) fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "submissions: no thread to look at what queues hold once flights land");
        }
        // Without it landed lists would never come back for reuse.
        if let Err(e) = std::thread::Builder::new().name("larp-land".into()).spawn(lander) {
            fail(format_args!("no thread to reset the lists of landed submissions: {e}"));
        }
        tracing::debug!("submissions: sent to the card without a wait for each, landed by a thread of their own");
        // Without it nothing would ever land.
        if let Err(e) = std::thread::Builder::new().name("larp-relay".into()).spawn(relay_worker) {
            fail(format_args!("no thread to land submissions sent ahead: {e}"));
        }
    });
}
