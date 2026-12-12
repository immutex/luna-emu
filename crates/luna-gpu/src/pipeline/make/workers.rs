use super::boost::*;
use super::done::*;
use super::pending::*;
use super::preconfig::*;
use super::progress::*;
use super::queues::*;
use super::watchdog::*;
use super::*;

pub(super) fn enqueue_shader_translations(shaders: Vec<Arc<Shader>>) {
    if shaders.is_empty() || !translation_workers() {
        return;
    }
    let mut q = TRANSLATION_QUEUE.lock_or_poison();
    q.push_batch(shaders);
    TRANSLATION_AVAILABLE.notify_all();
}

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
pub(super) fn start(p: &Arc<Pending>, priority: u8) {
    let _ = start_classified(p, priority, p.is_resident_candidate());
}

pub(super) fn start_classified(p: &Arc<Pending>, priority: u8, resident: bool) -> bool {
    // Already queued at this priority or higher (or being made): a
    // worker may be about to release it under the lock
    // ([`Pending::make`]); if that wins the race the next ask re-queues.
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return false;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
            return true;
        }
        return false;
    }
    let mut queue = QUEUE.lock_or_poison();
    if let Some(new) = queue.push_classified(p, priority, resident) {
        if new {
            let waiting = WAITING.fetch_add(1, Ordering::Relaxed) + 1;
            PEAK.fetch_max(waiting, Ordering::Relaxed);
            HOLD_PEAK.fetch_max(waiting, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
        return new;
    }
    false
}

pub(super) fn queue_batch(items: Vec<(Arc<Pending>, bool)>) {
    if items.is_empty() {
        return;
    }
    if !workers() {
        for (p, _) in items {
            if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
                p.make();
            }
        }
        return;
    }
    let mut queue = QUEUE.lock_or_poison();
    let mut added = 0u64;
    for (p, resident) in items {
        if p.queue_state.load(Ordering::Relaxed) >= QUEUED {
            continue;
        }
        if queue.push_classified(&p, QUEUED, resident) == Some(true) {
            added += 1;
        }
    }
    if added > 0 {
        let waiting = WAITING.fetch_add(added, Ordering::Relaxed) + added;
        PEAK.fetch_max(waiting, Ordering::Relaxed);
        HOLD_PEAK.fetch_max(waiting, Ordering::Relaxed);
        AVAILABLE.notify_all();
    }
}

/// Waits on `available` under `queue` until either `should_retire()` is true
/// (returning `None` immediately without claiming work) or `pop(&mut q)` yields
/// an item. Checking `should_retire()` before every `pop` — including after
/// every condvar wake — ensures sleeping excess workers retire on a phase
/// transition instead of claiming a post-transition burst item or sleeping
/// indefinitely.
pub(super) fn wait_or_retire<Q, T>(
    queue: &Mutex<Q>,
    available: &Condvar,
    mut should_retire: impl FnMut() -> bool,
    mut pop: impl FnMut(&mut Q) -> Option<T>,
) -> Option<T> {
    let mut q = queue.lock_or_poison();
    loop {
        if should_retire() {
            return None;
        }
        if let Some(item) = pop(&mut q) {
            return Some(item);
        }
        q = available.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

/// Publishes `flag = value` while holding `queue` and wakes every worker
/// sleeping on `available` so no waiter can miss the phase transition before
/// entering `available.wait` (and no retiring worker can swallow a later
/// `notify_one()`).
pub(super) fn publish_phase_flag<Q>(
    queue: &Mutex<Q>,
    available: &Condvar,
    flag: &AtomicBool,
    value: bool,
) {
    let _q = queue.lock_or_poison();
    flag.store(value, Ordering::Release);
    available.notify_all();
}

pub(super) fn next(
    worker: usize,
    steady: usize,
    in_play: usize,
    while_held: usize,
) -> Option<Popped> {
    wait_or_retire(
        &QUEUE,
        &AVAILABLE,
        || {
            leaves_for_phase(
                worker,
                steady,
                in_play,
                holding_input(),
                PHASES_DONE.load(Ordering::Acquire),
            )
        },
        |queue| {
            let allow_bg = pso_background_allowed(
                worker,
                while_held,
                TRANSLATORS_ACTIVE.load(Ordering::Acquire),
                holding_input(),
            );
            let cap = heavy_compute_cap(WORKERS.load(Ordering::Relaxed).max(1) as usize);
            queue.pop_with_cap_mode(worker, cap, allow_bg)
        },
    )
}

/// How many workers make pipelines: three quarters of the logical
/// processors, 2 to 24. A worker is busy for the whole of a compile (the
/// driver's compiler runs on the calling thread), and the whole set is
/// made while the title stands at its menu ([`holding_input`]), where it
/// has little to do itself. On a 32-thread PC (16 cores) the
/// driver's compiles run side by side, at a cost each: the 176 compute
/// pipelines over 0.2 s that one run made one or two at a time took 344 s
/// there, 427 s with eight in flight (1.24 times as long each)
/// and 710 s with 24 (an offline warm of that time on an empty cache, our
/// translation on the same threads, 2.06 times): 8 / 1.24 = 6.5 and
/// 24 / 2.06 = 11.7 compiles' worth at once. Offline, 32 threads made the
/// 83,579 listed pipelines anew in 253 s.
///
/// Fewer on a PC with less memory ([`default_workers_for`]), and more
/// while the title is held at its menu ([`hold_workers_for`]): the second
/// count, of which those past the first leave when the hold ends.
/// `LARP_PRELOAD_THREADS` (or `LARP_PRELOAD_CPU`) sets one count for both:
/// How many workers stay alive once world loading has finished
/// (`PHASES_DONE`). Keeping at most two `BELOW_NORMAL` compiler threads
/// during active gameplay avoids an 8-12 thread `nvgpucomp64.dll` CPU and
/// memory storm when newly encountered city pipelines compile in play.
pub(super) fn in_play_workers_for(steady: usize) -> usize {
    steady.min(2)
}

/// The worker count one asked-for value names, on `logical` processors:
/// `low`, `medium`, `high`, `max` scale with them (the environment
/// variables' modes, see [`worker_count`]), a number is clamped to 1–32,
/// and anything else — including `default` — names no count.
pub(super) fn asked_workers(value: Option<&str>, logical: usize) -> Option<usize> {
    match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 32)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 32)),
        None => None,
    }
}

/// The asked-for worker count: the environment's value when it names one,
/// else the settings file's (`preload_threads`, set by `luna run` before the
/// title starts; see [`configure_preload_threads`]).
pub(super) fn resolve_asked_workers(
    env: Option<&str>,
    setting: Option<&str>,
    logical: usize,
) -> Option<usize> {
    asked_workers(env, logical).or_else(|| asked_workers(setting, logical))
}

/// How many workers make pipelines: `(steady, while_held, in_play)`.
///
/// `LARP_PRELOAD_THREADS` / `LARP_PRELOAD_CPU` set the startup/hold worker
/// count with `low`, `medium`, `high`, `max` or a number; the in-play count is
/// independently capped to at most 2 so bundled launchers with
/// `LARP_PRELOAD_THREADS=high` also retire excess compiler workers in play.
pub(super) fn worker_count() -> (usize, usize, usize) {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let ram_gib = total_ram_gib();
    let default = default_workers_for(logical, ram_gib);
    let env_val = luna_core::config::env_var_result("PRELOAD_THREADS")
        .or_else(|_| luna_core::config::env_var_result("PRELOAD_CPU"))
        .ok();
    let asked = resolve_asked_workers(env_val.as_deref(), configured_preload_threads(), logical);
    let (workers, while_held, in_play) = match asked {
        Some(n) => (n, n, in_play_workers_for(n)),
        None => (
            default,
            hold_workers_for(logical, ram_gib),
            in_play_workers_for(default),
        ),
    };
    tracing::info!(workers, while_held, in_play, logical, ram_gib = ?ram_gib, "host pipeline workers: started");
    (workers, while_held, in_play)
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
pub(super) fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `dwLength` is initialized to the struct's exact size.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0 {
        Some(mem.ullTotalPhys >> 30)
    } else {
        None
    }
}

/// Default pipeline compiler worker count: scaled to CPU threads AND capped by
/// physical RAM so concurrent D3D12 driver compiles (~400–600 MB working set each)
/// do not exhaust system memory or thrash the pagefile on 16–32 GiB PCs.
///
/// Measured on 12 threads with 32 GiB, the whole set made anew (83,961
/// pipelines, the driver's own cache empty): 8 workers 2,104 s and 9.9 GB
/// private at most, 9 workers 1,854 s and 9.5 GB, 12 workers 1,723 s and
/// 11.5 GB with 13 GB of the PC's memory still free.
pub(super) fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    let cpu_target = (logical * 3 / 4).clamp(2, 24);
    cpu_target.min(memory_cap(ram_gib)).max(2)
}

/// The most workers a PC's memory lets compile at once.
pub(super) fn memory_cap(ram_gib: Option<u64>) -> usize {
    // (A PC sold with n GiB reports a little under it: 31 for 32.)
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// How many workers make pipelines while the title is held at its menu
/// ([`holding_input`]): one for each logical processor, up to 24 and to what
/// the memory lets ([`memory_cap`]). The title draws its menu and nothing
/// else then, and the workers stay below its threads' priority.
pub(super) fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical
        .clamp(2, 24)
        .min(memory_cap(ram_gib))
        .max(default_workers_for(logical, ram_gib))
}

/// Whether worker `index` leaves: one of those only the hold has
/// ([`hold_workers_for`]), once the hold is over.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

/// Whether worker `index` leaves given the current phase:
/// - While `holding`: all `while_held` workers stay.
/// - While `!holding && !phases_done`: workers `>= steady` leave.
/// - Once `!holding && phases_done` (in play): workers `>= in_play` leave.
pub(super) fn leaves_for_phase(
    index: usize,
    steady: usize,
    in_play: usize,
    holding: bool,
    phases_done: bool,
) -> bool {
    if holding {
        return false;
    }
    let cap = if phases_done { in_play } else { steady };
    index >= cap
}

/// The pipeline workers' stack size, if not the default (2 MiB).
///
/// The host driver compiles on these threads: under Wine, vkd3d-proton's
/// DXIL to SPIR-V translation recurses deep enough to pass 2 MiB on some of
/// the title's programs (taken from the Darner fork, `0a7cc751e`).
/// `LARP_WORKER_STACK_MB=<n>` sets it (`0`: the default); unset, 64 MiB
/// under Wine, the default elsewhere. Reserved, not committed: it costs
/// address space, not memory.
pub(super) fn worker_stack() -> Option<usize> {
    let mb = luna_core::config::env_var_result("WORKER_STACK_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
pub(super) fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let (steady, while_held, in_play) = worker_count();
        for i in 0..while_held {
            let mut builder = std::thread::Builder::new().name(format!("luna-pipelines-{i}"));
            if let Some(stack) = worker_stack() {
                builder = builder.stack_size(stack);
            }
            let spawned = builder.spawn(move || {
                    register_worker(i);
                    // Its lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]); a
                    // worker past them has its own, which no waiter raises by.
                    let spare = (Mutex::new(()), AtomicU8::new(BOOST_NONE));
                    let (lock, mark) = match (PRIORITY_LOCKS.get(i), BOOSTED.get(i)) {
                        (Some(lock), Some(mark)) => (lock, mark),
                        _ => (&spare.0, &spare.1),
                    };
                    let mut raised: Option<bool> = None;
                    loop {
                        let asked = Instant::now();
                        let Some(mut popped) = next(i, steady, in_play, while_held) else {
                            QUEUE.lock_or_poison().done(i);
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        };
                        if !popped.requested
                            && popped.pending.asked.load(Ordering::Relaxed) == u64::MAX
                            && popped.pending.has_translating_shader()
                            && popped.pending.try_defer()
                        {
                            let kept = {
                                let mut queue = QUEUE.lock_or_poison();
                                let res = queue.requeue_deferred(popped, i);
                                if res.is_none() && !queue.heavy_compute.is_empty() {
                                    AVAILABLE.notify_all();
                                }
                                res
                            };
                            raised = after_made(lock, mark, raised);
                            match kept {
                                None => continue,
                                Some(kept) => popped = kept,
                            }
                        }
                        struct HeavySlot(bool);
                        impl Drop for HeavySlot {
                            fn drop(&mut self) {
                                if self.0 {
                                    let mut queue = QUEUE.lock_or_poison();
                                    queue.finish_heavy();
                                    if !queue.heavy_compute.is_empty() || !queue.deferred.is_empty() {
                                        AVAILABLE.notify_all();
                                    }
                                }
                            }
                        }
                        let heavy_slot = popped.heavy_compute;
                        let p = popped.pending;
                        // A draw asked for it before this worker took it: a
                        // title thread may be waiting for it since it was
                        // queued, and found no maker to raise then
                        // ([`until_made`] raises at each wake, and the next
                        // wake may be this pipeline made). Raised from the
                        // start, and set back after it ([`after_made`]).
                        if boost_on_pop(lock, mark, &p, || set_own_thread_priority(true)) {
                            BOOSTS.fetch_add(1, Ordering::Relaxed);
                        }
                        // Below the title's own threads (loading, recording),
                        // but not while it is held at its menu, where it has
                        // little to do ([`raise_in_hold`]); not over a raise
                        // a waiter made meanwhile ([`set_own_priority`]).
                        let want = raised_now(holding_input(), raise_in_hold());
                        raised = set_own_priority(lock, mark, raised, want, |normal| {
                            set_own_thread_priority(normal);
                        });
                        let began = Instant::now();
                        BUSY.fetch_add(1, Ordering::Relaxed);
                        {
                            let _heavy = HeavySlot(heavy_slot);
                            // Cleared however `make` ends: no stale maker
                            // for a waiter to raise.
                            let _making = Making::new(&p.maker, worker_id(i));
                            // A panic in make must complete the pending as
                            // refused: without this, `done` is never set and
                            // the asking title thread waits forever.
                            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.make())).is_err() {
                                tracing::error!(pipeline = %p.key, "pipeline make panicked; completing it as refused so waiters wake");
                                p.finish_with(None);
                            }
                        }
                        BUSY.fetch_sub(1, Ordering::Relaxed);
                        // Raised by a waiter: only the worker sets itself
                        // back, at its next pipeline ([`after_made`]).
                        raised = after_made(lock, mark, raised);
                        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
                        WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
                        WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
                        finished();
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                WORKERS.fetch_add(1, Ordering::Relaxed);
                running = true;
            }
        }
        running
    })
}
