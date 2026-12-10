use super::budget::*;
use super::pending::*;
use super::queues::*;
use super::runwait::*;
use super::watchdog::*;
use super::workers::*;
use super::*;

/// Graphics pipelines kept for draws, including those retained at warmup, compute
/// pipelines (all kept), and the graphics pipelines released as soon as
/// made because nothing had asked ([`Pending::make`]).
pub(super) static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(super) static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
pub(super) static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Signalled whenever a worker has made a pipeline.
pub(super) static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
/// Active waiters sleeping on [`DONE`], updated with `SeqCst` so
/// [`notify_done`] skips locking [`DONE`] when 0 without losing a wakeup.
pub(super) static DONE_WAITERS: AtomicUsize = AtomicUsize::new(0);

pub(super) struct DoneWaiter<'a>(&'a AtomicUsize);

impl<'a> DoneWaiter<'a> {
    pub(super) fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

impl Drop for DoneWaiter<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) fn notify_done_in(waiters: &AtomicUsize, done: &(Mutex<()>, Condvar)) {
    if waiters.load(Ordering::SeqCst) != 0 {
        let (lock, cond) = done;
        let _held = lock.lock_or_poison();
        cond.notify_all();
    }
}

pub(super) fn notify_done() {
    notify_done_in(&DONE_WAITERS, &DONE);
}

/// Waiting allowed per title frame, over all threads.
pub(super) const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
pub(super) static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked
            .compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::super::created::note_quad(&base.key);
        }
        if !p.computes() {
            // The next start keeps it resident once made ([`drawn_before`]).
            super::super::created::note_drawn(&p.key);
        }
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        if crate::cullfirst::on() && p.shaders.iter().any(|s| s.cull) {
            // The culling chain waits for its pipelines however long they
            // take: a draw without one reads another frame's counts.
            wait_for(p, frame);
            return p.made.get()?.as_ref();
        }
        if super::budget::skips_new(p) {
            // New to the cache: a worker makes it, asked ahead of the queue
            // (`start` above). The driver's own cache makes most such in
            // about a millisecond, so this draw waits a few for that; on a
            // first compile it is skipped, not held for the compile.
            super::budget::wait_skip_new(p, frame);
            if p.made.get().is_none() {
                super::budget::note_skipped(p);
            }
            return p.made.get()?.as_ref();
        }
        match budgeted_wait(
            p.lasting(),
            p.base.is_some(),
            p.dropped_once.load(Ordering::Relaxed),
            pipeline_wait_budget(),
            quad_variant_waits(),
        ) {
            BudgetedWait::SkipQuadVariant => {
                // `quad_mask` variant: `draw::State::quad_pipeline` seamlessly falls
                // back to the already-compiled `base` pipeline while workers compile
                // this variant in the background. Spend 0 ms of the frame's wait
                // budget so normal pipelines keep the full budget.
            }
            BudgetedWait::Wait(budget) => {
                wait_budgeted(p, frame, budget);
                if p.made.get().is_none() {
                    // This pipeline has now lost a draw to the budget once;
                    // the next ask waits in full (below), so an unknown
                    // one-time draw can only be lost once, never forever.
                    p.dropped_once.store(true, Ordering::Relaxed);
                }
            }
            BudgetedWait::DefaultPath => {
                if waits_for_all() {
                    // Keep synchronous waits for every compute and skin-bake
                    // pipeline (`lasting()`) and during initial world load
                    // (`!PHASES_DONE` or `< 120` gameplay frames). Once in
                    // gameplay, non-lasting graphics pipelines allow a bounded
                    // 1-frame miss (`dropped_once`, or repeated async skips when
                    // `LARP_ASYNC_PIPELINES=1`) so background workers compile them
                    // without multi-second driving stalls.
                    let async_ok = should_skip_wait_in_play(
                        p.lasting(),
                        world_loaded(),
                        p.dropped_once.load(Ordering::Relaxed),
                        async_pipelines_opt_in(),
                    );
                    if async_ok {
                        p.dropped_once.store(true, Ordering::Relaxed);
                    } else {
                        wait_for(p, frame);
                    }
                } else {
                    wait(p, frame);
                    if p.made.get().is_none()
                        && p.lasting()
                        && p.asked.load(Ordering::Relaxed) == frame
                    {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    p.made.get()?.as_ref()
}
