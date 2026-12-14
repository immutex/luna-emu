use super::done::*;
use super::leaveout::*;
use super::queues::*;
use super::residency::*;
use super::shared::*;
use super::*;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    pub(super) shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    pub(super) queue_state: AtomicU8,
    /// The worker making it now, as its index plus one; 0 while no worker
    /// is ([`Queue::pop`] sets it, the worker clears it when done): whose
    /// priority a thread that waits for it raises ([`boost_maker`]).
    pub(super) maker: AtomicU32,
    pub(super) made: Mutex<Option<Arc<HostPipeline>>>,
    /// Bumped every time [`made`] changes (store or evict): a draw
    /// state's cached host pipeline (`ready`'s caller-side cache) keys
    /// on it.
    pub(super) generation: AtomicU64,
    /// Its retained bytes in the driver shader heap (its shaders'
    /// containers), 0 while not retained: eviction accounting
    /// ([`evict_idle_to`]).
    pub(super) resident: AtomicU64,
    /// A make finished refused (no host pipeline), vs evicted (made
    /// once, let go under heap pressure): for diagnostics (`missing`).
    pub(super) made_failed: AtomicBool,
    /// What identifies it across runs (shader containers and state).
    pub(super) key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    pub(super) asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    pub(super) warmed: AtomicBool,
    /// Created by the title during its world's load (after the menu's hold,
    /// before the render phases): made and kept, since the world draws it
    /// within seconds ([`created`]).
    pub(super) world: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    pub(super) dropped: Mutex<Option<(u64, u64, u64)>>,
    /// A budgeted wait already dropped a draw or dispatch with this
    /// pipeline: never budget-drop it again (`ready` waits in full), so a
    /// one-time draw unknown to [`Pending::lasting`] can only be lost once
    /// per pipeline, not forever (#335).
    pub(super) dropped_once: AtomicBool,
    /// When ([`crate::host::now_ms`]) a draw with it was first skipped
    /// while a worker made it ([`super::budget::skips_new`]); `u64::MAX` before that.
    pub(super) skipped_since: AtomicU64,
    /// New to the cache, its draws were not skipped because a program of
    /// it can store ([`super::budget::may_skip`]); said once ([`super::budget::note_kept_for_stores`]).
    pub(super) kept_for_stores: AtomicBool,
    /// The frame a [`ready`] miss last asked for it (`u64::MAX` before
    /// that): eviction's least-recently-asked order ([`evict_sort_key`]),
    /// kept apart from [`asked`](Pending::asked)'s first-ask meaning.
    pub(super) last_asked: AtomicU64,
    /// Set (`SeqCst`) immediately after [`made`] is populated, paired with
    /// [`DONE_WAITERS`] so [`notify_done`] skips locking [`DONE`] with zero
    /// missed wakeups.
    pub(super) done: AtomicBool,
    /// Number of times this PSO has been deferred while one of its shaders
    /// is actively translating on another thread.
    pub(super) translation_defers: AtomicU8,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    pub(super) base: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

/// Bytes of live host pipelines in the driver shader heap, by their
/// shaders' containers: the retention budget's account (`heap_budget`).
pub(super) static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Every pipeline ever made this run, weakly: eviction's candidate set
/// (`evict_idle_to`), pruned as they die.
static REGISTRY: Mutex<Vec<std::sync::Weak<Pending>>> = Mutex::new(Vec::new());

/// The live-pipeline budget in bytes (`LARP_PIPELINE_HEAP_MB`, default
/// 896 MiB, below the 1024 MiB driver profile for headroom: freed
/// pipelines reload from their blobs on next ask).
pub(crate) fn heap_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        luna_core::config::env_var_result("PIPELINE_HEAP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|mb| *mb > 0)
            .unwrap_or(896)
            << 20
    })
}

/// Registers `p` for eviction (`evict_idle_to`). Callers track only a
/// freshly inserted pending (the insert-guarded sites in `shared`), so
/// each pending is registered once.
pub(crate) fn track(p: &Arc<Pending>) {
    REGISTRY.lock_or_poison().push(Arc::downgrade(p));
}

/// Lets go idle retained pipelines (least recently asked first, never
/// asked first of all) until live bytes are at most `target` or none
/// remain idle: an idle pipeline's only holder is its `Pending`, so
/// dropping it frees its driver shader heap; the next ask remakes it
/// from its blob (`ready`). Returns the bytes freed.
/// When (ms) and at what live bytes [`evict_idle_to`] last scanned:
/// while over budget with nothing idle, every make rescans and sorts
/// the whole registry for nothing, so scans are throttled to live
/// growth of 16 MiB or 250 ms.
static LAST_EVICT_SCAN_MS: AtomicU64 = AtomicU64::new(0);
static LAST_EVICT_LIVE: AtomicU64 = AtomicU64::new(0);

/// Eviction order for one last-asked frame: never asked (`u64::MAX`)
/// first, then the least recently asked; saturating, so no frame wraps.
pub(super) fn evict_sort_key(last_asked: u64) -> u64 {
    if last_asked == u64::MAX {
        0
    } else {
        last_asked.saturating_add(1)
    }
}

pub(crate) fn evict_idle_to(target: u64) -> u64 {
    let live = LIVE_BYTES.load(Ordering::Relaxed);
    let now = crate::host::now_ms();
    let last_at = LAST_EVICT_SCAN_MS.load(Ordering::Relaxed);
    let last_live = LAST_EVICT_LIVE.load(Ordering::Relaxed);
    if last_at != 0
        && live < last_live.saturating_add(16 << 20)
        && now.saturating_sub(last_at) < 250
    {
        return 0;
    }
    LAST_EVICT_SCAN_MS.store(now, Ordering::Relaxed);
    LAST_EVICT_LIVE.store(live, Ordering::Relaxed);
    let mut candidates: Vec<Arc<Pending>> = {
        let mut registry = REGISTRY.lock_or_poison();
        registry.retain(|w| w.upgrade().is_some());
        registry.iter().filter_map(|w| w.upgrade()).collect()
    };
    candidates.sort_by_key(|p| evict_sort_key(p.last_asked.load(Ordering::Relaxed)));
    let mut freed = 0u64;
    for p in &candidates {
        if LIVE_BYTES.load(Ordering::Relaxed) <= target {
            break;
        }
        if let Some(bytes) = p.evict_if_idle() {
            freed += bytes;
        }
    }
    if freed > 0 {
        tracing::warn!(
            freed_mb = freed >> 20,
            live_mb = LIVE_BYTES.load(Ordering::Relaxed) >> 20,
            "pipelines: let go idle host pipelines under shader-heap pressure (they reload from their blobs on next use)"
        );
    }
    freed
}

impl Drop for Pending {
    fn drop(&mut self) {
        // Bytes still charged at drop (a `Pending` the shared registry
        // evicted whole, never `evict_if_idle`d) go back to the account.
        let bytes = self.resident.swap(0, Ordering::Relaxed);
        if bytes > 0 {
            let _ = LIVE_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
                Some(live.saturating_sub(bytes))
            });
        }
    }
}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let described = graphics.as_deref().map(GraphicsState::describe);
        Self::new_described(shaders, graphics, described.as_deref().unwrap_or(""))
    }

    pub(crate) fn new_described(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        described: &str,
    ) -> Pending {
        let key = key_of_described(
            shaders.iter().map(|s| (s.stage, s.hash.as_str())),
            described,
        );
        Pending::bare(shaders, graphics, key, None)
    }

    /// A pending with every field at its start, for `shaders` of `key`
    /// (a quad mask variant's, over `base`, where it has one).
    fn bare(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        key: String,
        base: Option<Arc<Pending>>,
    ) -> Pending {
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: Mutex::new(None),
            generation: AtomicU64::new(0),
            resident: AtomicU64::new(0),
            made_failed: AtomicBool::new(false),
            key,
            asked: AtomicU64::new(u64::MAX),
            last_asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            world: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_once: AtomicBool::new(false),
            skipped_since: AtomicU64::new(u64::MAX),
            kept_for_stores: AtomicBool::new(false),
            done: AtomicBool::new(false),
            translation_defers: AtomicU8::new(0),
            base,
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending::bare(
            base.shaders.clone(),
            None,
            quad_key(&base.key),
            Some(base.clone()),
        )
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    pub(super) fn make(&self) {
        if self.made_present() {
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            self.finish_with(None);
            return;
        }
        let host = || match &self.base {
            None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
            Some(base) => {
                let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::super::blobs::unless_on_disk`): at a start after the
        // first, the listed ones were all read and created from their blobs
        // and released again, 102,687 in 43 to 47 s of the menu's hold
        // (two runs: 17 GB of blobs read). A draw asking for it
        // since makes it now; one asking later finds it released.
        // In resident mode an existing blob must still become a live D3D12
        // object during warmup, including for a quad-mask variant. Graphics
        // pipelines that draws asked for in earlier runs (`drawn-pipelines.txt`)
        // are also kept resident unless opted out or Windows commit headroom is low.
        let compute = self.computes();
        let keep_drawn = !compute && keep_drawn_pipeline(&self.key);
        // Loading draw history for the first time can publish a commit pause.
        let commit_low = DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
        // A quad mask variant is kept once made, under the same commit
        // guard as the drawn ones: the runs list a few hundred
        // (`super::super::created::note_quad`) and make them while the title is
        // held; released there, each was made again at its first draw, and
        // drawn whole with its base pipeline until then ([`ready`]), which
        // shows (dithered clouds flickering).
        let keep_quad = !compute && keeps_quad_variant(self.base.is_some(), commit_low);
        // One the title created during its world's load (`LARP_KEEP_WORLD_LOAD`)
        // is made and kept too, as if a draw had asked for it, under the same
        // commit guard as the drawn ones and the quad mask variants.
        let world =
            !compute && kept_under_commit_guard(self.world.load(Ordering::Relaxed), commit_low);
        let always_keep = compute || keep_graphics_pipelines();
        let guarded = keep_drawn || keep_quad || world;
        let keep_resident = always_keep || (guarded && !commit_low);
        let warming = self.needs_blob_only(keep_resident);
        // A pipeline made only for its blob, whose blob the warm manifest
        // names and is on disk, is passed over without being described
        // (`super::super::manifest`): no translation, no root signature.
        let expected = if warming {
            super::super::manifest::expected(&self.key)
        } else {
            None
        };
        let decision = super::super::manifest::warm_decision(
            super::super::manifest::mode(),
            warming,
            expected.is_some(),
            expected
                .as_deref()
                .is_some_and(super::super::blobs::on_disk),
        );
        let skip = decision == super::super::manifest::Warm::Skip;
        // One describing closure for both of `warm_or_make`'s makings: with
        // `pass_over`, through `unless_on_disk` (and the manifest verify);
        // without, the plain make `warm_or_make` falls back to. Both forget
        // what the last description left first, and taking the last name
        // unconditionally discards only what that forget (or the next
        // `pipeline_in`'s reset) would discard anyway.
        let describe = |pass_over: bool| {
            forget_described();
            let (made, passed) = if pass_over {
                super::super::blobs::unless_on_disk(warming, host)
            } else {
                (host(), false)
            };
            let name = super::super::blobs::take_last_name();
            if pass_over {
                let checked = match (decision, expected.as_deref()) {
                    (super::super::manifest::Warm::Verify, Some(expected)) => {
                        super::super::manifest::verified(&self.key, expected, name.as_deref())
                    }
                    _ => true,
                };
                if made.is_some() || passed {
                    super::super::manifest::note(
                        &self.key,
                        name,
                        super::super::samplers::take_run_own(),
                    );
                } else if !checked {
                    super::super::manifest::forget(&self.key);
                }
            } else if made.is_some() {
                super::super::manifest::note(
                    &self.key,
                    name,
                    super::super::samplers::take_run_own(),
                );
            }
            (made, passed)
        };
        let warmed = warm_or_make(
            skip,
            || describe(true),
            || self.release_if_unasked(keep_resident),
            || describe(false).0,
        );
        // Passed over and released: only now is it not made.
        let (passed_over, skipped) = passed_over_counted(skip, warmed.is_none());
        if passed_over {
            super::super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
        }
        if skipped {
            super::super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        let Some(made) = warmed else {
            notify_done();
            return;
        };
        // A worker or the progress thread can pause retention while the driver builds.
        // A draw that asked meanwhile still wins under the queue lock in release_if_unasked.
        // Under driver shader-heap pressure, idle pipelines are let go
        // first, and this one is not retained either while live bytes
        // fill the budget (its blob is saved; the next ask reloads it).
        if LIVE_BYTES.load(Ordering::Relaxed) >= heap_budget() {
            evict_idle_to(heap_budget() * 3 / 4);
        }
        let keep_finished = (always_keep
            || (made.is_some()
                && retain_built_graphics(
                    guarded,
                    &GUARDED_BUILDS,
                    &DRAWN_COMMIT_LOW,
                    refresh_drawn_commit_guard,
                )))
            && LIVE_BYTES.load(Ordering::Relaxed) < heap_budget();
        if made.is_none() || !self.release_if_unasked(keep_finished) {
            if world && keep_finished && made.is_some() {
                WORLD_LOAD_KEPT.fetch_add(1, Ordering::Relaxed);
            }
            let kept = if compute {
                &KEPT_COMPUTE
            } else {
                &KEPT_FOR_DRAWS
            };
            kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            self.store_made(made, super::super::blobs::take_last_blob_size());
            self.done.store(true, Ordering::SeqCst);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        notify_done();
        super::budget::note_made_after_skips(self);
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock_or_poison().take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// Leaves a disk-warmed pipeline available to be queued by its first
    /// draw. An ask racing the warmup observes this change under QUEUE.
    pub(crate) fn release_if_unasked(&self, keep_resident: bool) -> bool {
        if keep_resident {
            return false;
        }
        let _queue = QUEUE.lock_or_poison();
        if self.asked.load(Ordering::Relaxed) != u64::MAX {
            return false;
        }
        self.warmed.store(true, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        true
    }

    pub(crate) fn needs_blob_only(&self, keep_resident: bool) -> bool {
        !keep_resident && self.asked.load(Ordering::Relaxed) == u64::MAX
    }

    /// Whether it is a compute pipeline.
    pub(super) fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// What the host driver compiles for it, one key per shader ([`Queue::pop`]): the
    /// shared container (never freed), and the low bit for a quad mask variant's pixel
    /// stage, which is a program of its own.
    pub(super) fn stage_keys(&self) -> impl Iterator<Item = usize> + '_ {
        let quad = self.base.is_some();
        self.shaders
            .iter()
            .map(move |s| Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel"))
    }

    pub(super) fn compute_size(&self) -> usize {
        self.shaders.first().map_or(0, |s| s.container.len())
    }

    pub(super) fn is_heavy_compute(&self) -> bool {
        self.computes() && self.compute_size() >= HEAVY_COMPUTE_MIN_BYTES
    }

    pub(super) fn is_resident_candidate(&self) -> bool {
        !self.computes()
            && (self.base.is_some()
                || self.world.load(Ordering::Relaxed)
                || keep_drawn_pipeline(&self.key))
    }

    pub(super) fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    /// The retained host pipeline, if made and not evicted.
    pub(super) fn made_arc(&self) -> Option<Arc<HostPipeline>> {
        self.made.lock_or_poison().clone()
    }

    /// How often [`made`](Pending::made) changed (store or evict): the
    /// caller-side cache key (`crate::pipeline::pending_key`).
    pub(crate) fn made_generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Whether a host pipeline is retained (made and not evicted).
    pub(super) fn made_present(&self) -> bool {
        self.made.lock_or_poison().is_some()
    }

    /// Its shaders' containers in bytes: its share of the driver shader
    /// heap while retained.
    fn resident_bytes(&self) -> u64 {
        self.shaders.iter().map(|s| s.container_len() as u64).sum()
    }

    /// Stores `made` as the retained host pipeline (or its refusal for
    /// good), accounting its bytes live in the driver shader heap:
    /// `blob_bytes` when the make loaded or saved a blob (its size is
    /// the driver's own measure), else the shaders' containers.
    fn store_made(&self, made: Option<HostPipeline>, blob_bytes: u64) {
        let (arc, bytes) = match made {
            Some(made) => (
                Some(Arc::new(made)),
                if blob_bytes > 0 {
                    blob_bytes
                } else {
                    self.resident_bytes()
                },
            ),
            None => (None, 0),
        };
        self.made_failed.store(arc.is_none(), Ordering::Relaxed);
        // Swap-swap accounting: any bytes a previous store charged are
        // handed back first, so a re-store cannot leak into `LIVE_BYTES`.
        let previous = self.resident.swap(bytes, Ordering::Relaxed);
        if previous > 0 {
            let _ = LIVE_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
                Some(live.saturating_sub(previous))
            });
        }
        if bytes > 0 {
            LIVE_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
        *self.made.lock_or_poison() = arc;
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.translation_defers.store(0, Ordering::Relaxed);
    }

    /// Parameterised idle-eviction core so unit tests can exercise all branches
    /// with a safe `Arc<T>` instead of fabricating a COM `HostPipeline`.
    #[allow(clippy::too_many_arguments)]
    fn evict_if_idle_with<T, Q>(
        done: &AtomicBool,
        made: &Mutex<Option<Arc<T>>>,
        resident: &AtomicU64,
        live_bytes: &AtomicU64,
        generation: &AtomicU64,
        queue_state: &AtomicU8,
        queue_lock: &Mutex<Q>,
        notify: impl FnOnce(),
    ) -> Option<u64> {
        if !done.load(Ordering::SeqCst) {
            return None;
        }
        let bytes = {
            let mut made = made.lock_or_poison();
            match made.as_ref() {
                Some(arc) if Arc::strong_count(arc) == 1 => {
                    let bytes = resident.swap(0, Ordering::Relaxed);
                    *made = None;
                    bytes
                }
                _ => return None,
            }
        };
        let _ = live_bytes.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
            Some(live.saturating_sub(bytes))
        });
        generation.fetch_add(1, Ordering::AcqRel);
        // Reset for the next ask, mirroring `release_if_unasked`: without
        // it, `done` latched with `queue_state` at MAKING strands `ready`
        // on a permanent None (the next ask must requeue and remake).
        // `done` clears inside the lock, before NOT_QUEUED is visible:
        // storing it after the unlock could clobber a fresh remake's
        // `done=true` that a new maker set in between.
        {
            let _queue = queue_lock.lock_or_poison();
            done.store(false, Ordering::SeqCst);
            queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        }
        notify();
        Some(bytes)
    }

    /// Lets go the retained host pipeline if nothing else holds it (no
    /// in-flight list kept it): its driver shader heap is freed and the
    /// next ask remakes it from its blob. Returns bytes freed.
    fn evict_if_idle(&self) -> Option<u64> {
        Self::evict_if_idle_with(
            &self.done,
            &self.made,
            &self.resident,
            &LIVE_BYTES,
            &self.generation,
            &self.queue_state,
            &QUEUE,
            notify_done,
        )
    }

    /// [`make`](Pending::make) with the panic guard shared by the worker
    /// loop and `make_here`: a panic anywhere in the make completes the
    /// pending as refused, so a title thread waiting in `ready` wakes
    /// instead of hanging (or the process aborting across the draw hook).
    pub(super) fn make_or_refuse(&self) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.make())).is_err() {
            tracing::error!(pipeline = %self.key, "pipeline make panicked; completing it as refused so waiters wake");
            self.finish_with(None);
        }
    }

    pub(super) fn finish_with(&self, made: Option<HostPipeline>) {
        self.store_made(made, 0);
        self.done.store(true, Ordering::SeqCst);
        notify_done();
    }

    pub(super) fn has_translating_shader(&self) -> bool {
        self.shaders
            .iter()
            .any(|s| s.translation_state() == super::super::TRANSLATION_TRANSLATING)
    }

    pub(super) fn try_defer(&self) -> bool {
        self.translation_defers
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                (cur < MAX_TRANSLATION_DEFERS).then_some(cur + 1)
            })
            .is_ok()
    }

    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    pub(super) fn lasting(&self) -> bool {
        self.computes()
            || self
                .shaders
                .iter()
                .any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(super) fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| {
                let name = s
                    .container_bytes()
                    .and_then(|b| entry_name(&b).map(str::to_owned));
                format!("{} {} {}", s.stage, s.hash, name.as_deref().unwrap_or("?"))
            })
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and a preformatted `GraphicsState::describe()` string.
pub(crate) fn key_of_described<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)>,
    described: &str,
) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(described.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock_or_poison();
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match &*p.made.lock_or_poison() {
        Some(_) => None,
        None if !p.done.load(Ordering::SeqCst) => Some("being made".into()),
        None if !p.made_failed.load(Ordering::Relaxed) => {
            Some("evicted under shader-heap pressure".into())
        }
        None => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

#[cfg(test)]
mod evict_if_idle_tests {
    use super::*;

    #[test]
    fn evict_if_idle_with_enforces_done_refcount_and_resets_accounting() {
        let done = AtomicBool::new(false);
        let made = Mutex::new(Some(Arc::new(1u8)));
        let resident = AtomicU64::new(4096);
        let live_bytes = AtomicU64::new(10_000);
        let generation = AtomicU64::new(3);
        let queue_state = AtomicU8::new(MAKING);
        let queue_lock = Mutex::new(());
        let mut notified = 0usize;

        // Not done yet -> refused without touching state.
        assert_eq!(
            Pending::evict_if_idle_with(
                &done,
                &made,
                &resident,
                &live_bytes,
                &generation,
                &queue_state,
                &queue_lock,
                || notified += 1,
            ),
            None
        );
        assert_eq!(notified, 0);

        // Done, but another holder (in-flight list) retains an Arc clone -> refused.
        done.store(true, Ordering::SeqCst);
        let held = Arc::clone(made.lock().unwrap().as_ref().unwrap());
        assert_eq!(
            Pending::evict_if_idle_with(
                &done,
                &made,
                &resident,
                &live_bytes,
                &generation,
                &queue_state,
                &queue_lock,
                || notified += 1,
            ),
            None
        );
        assert_eq!(live_bytes.load(Ordering::Relaxed), 10_000);
        assert_eq!(notified, 0);

        // Drop the in-flight clone -> idle eviction succeeds and resets all state.
        drop(held);
        assert_eq!(
            Pending::evict_if_idle_with(
                &done,
                &made,
                &resident,
                &live_bytes,
                &generation,
                &queue_state,
                &queue_lock,
                || notified += 1,
            ),
            Some(4096)
        );
        assert!(made.lock().unwrap().is_none());
        assert_eq!(resident.load(Ordering::Relaxed), 0);
        assert_eq!(live_bytes.load(Ordering::Relaxed), 10_000 - 4096);
        assert_eq!(generation.load(Ordering::Acquire), 4);
        assert!(!done.load(Ordering::SeqCst));
        assert_eq!(queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(notified, 1);

        // Second eviction with `made == None` and `done == true` is a no-op.
        done.store(true, Ordering::SeqCst);
        assert_eq!(
            Pending::evict_if_idle_with(
                &done,
                &made,
                &resident,
                &live_bytes,
                &generation,
                &queue_state,
                &queue_lock,
                || notified += 1,
            ),
            None
        );
        assert_eq!(notified, 1);
    }
}
