use super::boost::*;
use super::pending::*;
use super::progress::*;
use super::watchdog::*;
use super::*;

/// Where a pipeline stands with the makers.
pub(super) const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
pub(super) const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
pub(super) const REQUESTED: u8 = 2;
pub(super) const MAKING: u8 = 3;

pub(super) const HEAVY_COMPUTE_MIN_BYTES: usize = 16 * 1024;
pub(super) const MAX_TRANSLATION_DEFERS: u8 = 8;

pub(super) fn heavy_compute_cap(workers: usize) -> usize {
    (workers / 3).max(2)
}

pub(super) struct HeavyComputeItem {
    pub(super) len: usize,
    pub(super) seq: u64,
    pub(super) pending: Arc<Pending>,
}

impl PartialEq for HeavyComputeItem {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.seq == other.seq
    }
}

impl Eq for HeavyComputeItem {}

impl PartialOrd for HeavyComputeItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeavyComputeItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.len
            .cmp(&other.len)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

pub(super) struct DeferredItem {
    pub(super) pending: Arc<Pending>,
    pub(super) heavy_compute: bool,
    pub(super) resident: bool,
}

pub(super) struct Popped {
    pub(super) pending: Arc<Pending>,
    pub(super) requested: bool,
    pub(super) heavy_compute: bool,
    pub(super) resident: bool,
}

/// How far into the graphics lane [`Queue::pop`] looks for a pipeline
/// whose new shaders no other worker is compiling: a material's variants
/// run to more than 64 in the world's load (a model of the queue over its
/// 22,882 pipelines left 441 such starts at 64, 4 at 256).
pub(super) const GRAPHICS_SCAN: usize = 256;

pub(super) struct Queue {
    /// Heavy compute pipelines (`container.len() >= 16 KiB`), ordered LPT
    /// (largest container first) and concurrency-capped so RT/volumetric
    /// compiles start at t=0 without 24-way L3/RAM thrashing.
    pub(super) heavy_compute: BinaryHeap<HeavyComputeItem>,
    pub(super) normal_compute: VecDeque<Arc<Pending>>,
    /// Previously drawn (`drawn-pipelines.txt`) and quad mask variants, kept
    /// ahead of cold graphics PSOs.
    pub(super) resident_queued: VecDeque<Arc<Pending>>,
    pub(super) queued: VecDeque<Arc<Pending>>,
    pub(super) requested: VecDeque<Arc<Pending>>,
    /// Non-requested PSOs temporarily deferred while a shader is translating.
    pub(super) deferred: VecDeque<DeferredItem>,
    pub(super) heavy_in_flight: usize,
    pub(super) next_seq: u64,
    pub(super) last_deferred_seq: u64,
    /// Every shader a popped pipeline had ([`Pending::stage_keys`]): the
    /// first pipeline with one has the driver compile it.
    pub(super) started: BTreeSet<usize>,
    /// Of those, the ones the first pipeline is still being made with, and
    /// by which worker: until that worker pops again ([`Queue::done`]).
    pub(super) compiling: Vec<(usize, usize)>,
}

impl Queue {
    pub(super) const fn new() -> Self {
        Self {
            heavy_compute: BinaryHeap::new(),
            normal_compute: VecDeque::new(),
            resident_queued: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            deferred: VecDeque::new(),
            heavy_in_flight: 0,
            next_seq: 0,
            last_deferred_seq: 0,
            started: BTreeSet::new(),
            compiling: Vec::new(),
        }
    }

    /// Worker `worker` made what it popped last (or leaves).
    pub(super) fn done(&mut self, worker: usize) {
        self.compiling.retain(|&(w, _)| w != worker);
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_classified(p, priority, p.is_resident_candidate())
    }

    pub(super) fn push_classified(
        &mut self,
        p: &Arc<Pending>,
        priority: u8,
        resident: bool,
    ) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if p.computes() {
            let len = p.compute_size();
            if len >= HEAVY_COMPUTE_MIN_BYTES {
                let seq = self.next_seq;
                self.next_seq = self.next_seq.wrapping_add(1);
                self.heavy_compute.push(HeavyComputeItem {
                    len,
                    seq,
                    pending: p.clone(),
                });
            } else {
                self.normal_compute.push_back(p.clone());
            }
        } else if resident {
            self.resident_queued.push_back(p.clone());
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    pub(super) fn promote_ready_deferred(&mut self) {
        let cur_seq = super::super::TRANSLATION_DONE_SEQ.load(Ordering::Acquire);
        if self.deferred.is_empty() || cur_seq == self.last_deferred_seq {
            return;
        }
        self.last_deferred_seq = cur_seq;
        let count = self.deferred.len();
        for _ in 0..count {
            let Some(item) = self.deferred.pop_front() else {
                break;
            };
            if item.pending.queue_state.load(Ordering::Relaxed) != QUEUED {
                continue;
            }
            if item.pending.has_translating_shader() {
                self.deferred.push_back(item);
                continue;
            }
            if item.heavy_compute {
                let seq = self.next_seq;
                self.next_seq = self.next_seq.wrapping_add(1);
                self.heavy_compute.push(HeavyComputeItem {
                    len: item.pending.compute_size(),
                    seq,
                    pending: item.pending,
                });
            } else if item.pending.computes() {
                self.normal_compute.push_back(item.pending);
            } else if item.resident {
                self.resident_queued.push_front(item.pending);
            } else {
                self.queued.push_front(item.pending);
            }
        }
    }

    /// The next pipeline for worker `worker` to make, marked as being made
    /// by it ([`Pending::maker`]) under the queue's lock.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
        let cap = heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize);
        self.pop_with_cap(worker, cap).map(|j| j.pending)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn pop_with_cap(&mut self, worker: usize, heavy_cap: usize) -> Option<Popped> {
        self.pop_with_cap_mode(worker, heavy_cap, true)
    }

    pub(super) fn pop_with_cap_mode(
        &mut self,
        worker: usize,
        heavy_cap: usize,
        allow_background: bool,
    ) -> Option<Popped> {
        self.done(worker);
        let popped = self.pop_with_cap_mode_inner(worker, heavy_cap, allow_background)?;
        for key in popped.pending.stage_keys() {
            if self.started.insert(key) {
                self.compiling.push((worker, key));
            }
        }
        Some(popped)
    }

    pub(super) fn pop_with_cap_mode_inner(
        &mut self,
        worker: usize,
        heavy_cap: usize,
        allow_background: bool,
    ) -> Option<Popped> {
        self.promote_ready_deferred();
        // A requested entry can have been claimed by a title thread ([`claim`]).
        if let Some(p) = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED)
        {
            let heavy = p.is_heavy_compute();
            if heavy {
                self.heavy_in_flight += 1;
            }
            let resident = p.base.is_some();
            p.queue_state.store(MAKING, Ordering::Relaxed);
            p.maker.store(worker_id(worker), Ordering::Release);
            return Some(Popped {
                pending: p,
                requested: true,
                heavy_compute: heavy,
                resident,
            });
        }
        if !allow_background {
            return None;
        }
        if self.heavy_in_flight < heavy_cap {
            while let Some(item) = self.heavy_compute.pop() {
                if item.pending.queue_state.load(Ordering::Relaxed) == QUEUED {
                    self.heavy_in_flight += 1;
                    item.pending.queue_state.store(MAKING, Ordering::Relaxed);
                    item.pending
                        .maker
                        .store(worker_id(worker), Ordering::Release);
                    return Some(Popped {
                        pending: item.pending,
                        requested: false,
                        heavy_compute: true,
                        resident: false,
                    });
                }
            }
        }
        if let Some(p) = std::iter::from_fn(|| self.normal_compute.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
        {
            p.queue_state.store(MAKING, Ordering::Relaxed);
            p.maker.store(worker_id(worker), Ordering::Release);
            return Some(Popped {
                pending: p,
                requested: false,
                heavy_compute: false,
                resident: false,
            });
        }
        if let Some(p) = std::iter::from_fn(|| self.resident_queued.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
        {
            p.queue_state.store(MAKING, Ordering::Relaxed);
            p.maker.store(worker_id(worker), Ordering::Release);
            return Some(Popped {
                pending: p,
                requested: false,
                heavy_compute: false,
                resident: true,
            });
        }
        if let Some(p) = self.pop_graphics() {
            p.queue_state.store(MAKING, Ordering::Relaxed);
            p.maker.store(worker_id(worker), Ordering::Release);
            return Some(Popped {
                pending: p,
                requested: false,
                heavy_compute: false,
                resident: false,
            });
        }
        // Fallback: drain deferred items when all non-deferred lanes have no work.
        let count = self.deferred.len();
        for _ in 0..count {
            let Some(item) = self.deferred.pop_front() else {
                break;
            };
            if item.pending.queue_state.load(Ordering::Relaxed) != QUEUED {
                continue;
            }
            if item.heavy_compute && self.heavy_in_flight >= heavy_cap {
                self.deferred.push_back(item);
                continue;
            }
            if item.heavy_compute {
                self.heavy_in_flight += 1;
            }
            item.pending.queue_state.store(MAKING, Ordering::Relaxed);
            item.pending
                .maker
                .store(worker_id(worker), Ordering::Release);
            return Some(Popped {
                pending: item.pending,
                requested: false,
                heavy_compute: item.heavy_compute,
                resident: item.resident,
            });
        }
        None
    }

    /// The first queued graphics pipeline none of whose shaders another
    /// worker is compiling for the first time, within [`GRAPHICS_SCAN`] of
    /// the front; else the front one. The host driver compiles each new
    /// shader at the pipeline it first comes with and reuses it whatever
    /// the partner or state (NVIDIA, cold cache: 5.0 s for a pipeline with
    /// a new mesh and pixel shader, 37 ms with both compiled), and the title
    /// creates a material's variants one after another. Taken in order,
    /// several workers started pipelines while one of their shaders was
    /// being compiled elsewhere, and the driver compiled it again. Only the
    /// order changes, never what is made.
    pub(super) fn pop_graphics(&mut self) -> Option<Arc<Pending>> {
        // A queued entry can have been asked for since, and claimed.
        while self
            .queued
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED)
        {
            self.queued.pop_front();
        }
        let compiling = &self.compiling;
        let at = if compiling.is_empty() {
            0
        } else {
            self.queued
                .iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p
                            .stage_keys()
                            .any(|k| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(0)
        };
        self.queued.remove(at)
    }

    pub(super) fn requeue_deferred(&mut self, popped: Popped, worker: usize) -> Option<Popped> {
        if popped.pending.asked.load(Ordering::Relaxed) != u64::MAX
            || popped.pending.queue_state.load(Ordering::Relaxed) != MAKING
        {
            return Some(popped);
        }
        let _ = popped.pending.maker.compare_exchange(
            worker_id(worker),
            0,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        if popped.heavy_compute {
            self.heavy_in_flight = self.heavy_in_flight.saturating_sub(1);
        }
        popped.pending.queue_state.store(QUEUED, Ordering::Relaxed);
        self.deferred.push_back(DeferredItem {
            pending: popped.pending,
            heavy_compute: popped.heavy_compute,
            resident: popped.resident,
        });
        None
    }

    pub(super) fn finish_heavy(&mut self) {
        self.heavy_in_flight = self.heavy_in_flight.saturating_sub(1);
    }
}
pub(super) static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
pub(super) static AVAILABLE: Condvar = Condvar::new();

pub(super) struct TranslationItem {
    pub(super) len: usize,
    pub(super) seq: u64,
    pub(super) shader: Arc<Shader>,
}

impl PartialEq for TranslationItem {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.seq == other.seq
    }
}

impl Eq for TranslationItem {}

impl PartialOrd for TranslationItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TranslationItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.len
            .cmp(&other.len)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

pub(super) struct TranslationQueue {
    pub(super) heap: BinaryHeap<TranslationItem>,
    pub(super) next_seq: u64,
}

impl TranslationQueue {
    pub(super) const fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            next_seq: 0,
        }
    }

    pub(super) fn push_batch(&mut self, shaders: Vec<Arc<Shader>>) {
        for shader in shaders {
            let len = shader.container.len();
            let seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);
            self.heap.push(TranslationItem { len, seq, shader });
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn pop(&mut self) -> Option<Arc<Shader>> {
        self.heap.pop().map(|item| item.shader)
    }
}

pub(super) static TRANSLATION_QUEUE: Mutex<TranslationQueue> = Mutex::new(TranslationQueue::new());
pub(super) static TRANSLATION_AVAILABLE: Condvar = Condvar::new();
/// Number of `luna-shader-translate` workers currently inside `shader.translated()`.
/// Used during the startup hold to share the CPU budget cleanly with PSO workers
/// (`active_translators + active_pso <= while_held`) instead of running 2x logical threads.
pub(super) static TRANSLATORS_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Number of dedicated background shader translation threads: half of logical
/// threads (capped at 1..=8), so shader translation and D3D12 PSO compilation
/// share the CPU without double-subscribing logical cores or thrashing L3 cache.
pub(super) fn translation_worker_count(logical: usize) -> usize {
    (logical / 2).clamp(1, 8)
}

/// Whether PSO worker `worker` may claim background (`QUEUED`) work while
/// `active_translators` translation threads are busy during startup hold.
/// Always leaves at least `2.min(while_held)` PSO workers active so translation
/// and PSO compilation overlap without ever starving or deadlocking, and once
/// translators drain, all `while_held` PSO workers run at full concurrency.
#[inline]
pub(super) fn pso_background_allowed(
    worker: usize,
    while_held: usize,
    active_translators: usize,
    holding: bool,
) -> bool {
    if !holding {
        return true;
    }
    let budget = while_held
        .saturating_sub(active_translators)
        .max(while_held.min(2));
    worker < budget
}

pub(super) fn translation_workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get()).max(1);
        let count = translation_worker_count(logical);
        let mut started = 0usize;
        for i in 0..count {
            let spawned = std::thread::Builder::new()
                .name(format!("luna-shader-translate-{i}"))
                .spawn(|| {
                    let mut raised: Option<bool> = None;
                    loop {
                        let shader = {
                            let mut q = TRANSLATION_QUEUE.lock_or_poison();
                            loop {
                                if let Some(item) = q.heap.pop() {
                                    break item.shader;
                                }
                                q = TRANSLATION_AVAILABLE.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        if shader.translation_state() == super::super::TRANSLATION_UNTRANSLATED {
                            let want = raised_now(holding_input(), raise_in_hold());
                            if raised != Some(want) {
                                set_own_thread_priority(want);
                                raised = Some(want);
                            }
                            struct ActiveTranslatorGuard;
                            impl Drop for ActiveTranslatorGuard {
                                fn drop(&mut self) {
                                    let _q = QUEUE.lock_or_poison();
                                    TRANSLATORS_ACTIVE.fetch_sub(1, Ordering::Release);
                                    AVAILABLE.notify_all();
                                }
                            }
                            TRANSLATORS_ACTIVE.fetch_add(1, Ordering::AcqRel);
                            let _active = ActiveTranslatorGuard;
                            // A lowering panic must not kill the worker (or
                            // strand the shader): the translation state was
                            // reset to untranslated on unwind, and the next
                            // asker retries. Log once per panic.
                            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let _ = shader.translated();
                            }))
                            .is_err()
                            {
                                tracing::error!(hash = %shader.hash, stage = shader.stage, "shader translation panicked; worker continues");
                            }
                        }
                    }
                });
            if spawned.is_ok() {
                started += 1;
            }
        }
        if started > 0 {
            tracing::info!(workers = started, logical, "shader translation workers: started");
        }
        started > 0
    })
}
