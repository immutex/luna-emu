use super::leaveout::*;
use super::pending::*;
use super::progress::*;
use super::queues::*;
use super::residency::*;
use super::runwait::*;
use super::workers::*;
use super::*;

/// The key of the quad mask variant of the pipeline with `key`.
pub(super) fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
pub(super) static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// Bound on [`SHARED`] entries: past it, a completed pipeline nothing
/// else holds (strong count 1 is the map alone) is let go — its blob on
/// disk remakes it in milliseconds on its next creation — where work in
/// flight holds clones and is never evicted. Without a bound the map (and
/// every resident pipeline in it) grew for the whole run.
pub(super) const SHARED_CAP: usize = 16_384;
/// Completed pipelines one eviction pass lets go at most.
pub(super) const SHARED_EVICT_BATCH: usize = 512;
/// Entries one eviction pass scans at most for completed pipelines.
pub(super) const SHARED_EVICT_SCAN: usize = 4096;
/// Completed pipelines let go by [`evict_completed`], in all.
pub(super) static SHARED_EVICTED: AtomicU64 = AtomicU64::new(0);
/// New-key insertions into [`SHARED`] since the last eviction scan:
/// scans are throttled (a scan walks every entry; the map can sit far
/// past [`SHARED_CAP`] because the listed batch bypasses the cap).
pub(super) static SHARED_SINCE_SCAN: AtomicU64 = AtomicU64::new(0);

/// Lets go the map's entries that are made (or warmed: made from its
/// blob and released, equally remakable) and held by nobody else,
/// returning the evicted so the caller drops them after releasing
/// [`SHARED`] (their drops take other locks).
pub(super) fn evict_completed(map: &mut HashMap<String, Arc<Pending>>) -> Vec<Arc<Pending>> {
    // Bounded: scan at most [`SHARED_EVICT_SCAN`] entries, take at most
    // [`SHARED_EVICT_BATCH`] of them, then remove those keys. Compute
    // pipelines are never let go here: `Pending::make` always keeps a
    // compute's host pipeline, so a completed compute in the map is the
    // retained answer dispatches expect, and its remake (the heavy
    // RT/volumetric compiles) is no millisecond blob load. A warmed
    // graphics pipeline's blob remakes it in milliseconds.
    let keys: Vec<String> = map
        .iter()
        .take(SHARED_EVICT_SCAN)
        .filter(|(_, p)| {
            Arc::strong_count(p) == 1
                && (p.is_done() || p.warmed.load(Ordering::Relaxed))
                && !p.computes()
        })
        .take(SHARED_EVICT_BATCH)
        .map(|(key, _)| key.clone())
        .collect();
    let mut evicted: Vec<Arc<Pending>> = Vec::with_capacity(keys.len());
    for key in keys {
        if let Some(p) = map.remove(&key) {
            evicted.push(p);
        }
    }
    if !evicted.is_empty() {
        SHARED_EVICTED.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        tracing::debug!(
            evicted = evicted.len(),
            kept = map.len(),
            "pipelines: let go completed pipelines nobody holds past the shared cap"
        );
    }
    evicted
}

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut evicted = Vec::new();
    let pending = {
        let mut shared = SHARED.lock_or_poison();
        let map = shared.get_or_insert_with(HashMap::new);
        if let Some(existing) = map.get(&p.key) {
            return existing.clone();
        }
        if map.len() >= SHARED_CAP {
            let since = SHARED_SINCE_SCAN.load(Ordering::Relaxed);
            if since >= SHARED_EVICT_SCAN as u64 {
                SHARED_SINCE_SCAN.store(0, Ordering::Relaxed);
                evicted = evict_completed(map);
            }
        }
        let pending = Arc::new(p);
        track(&pending);
        map.insert(pending.key.clone(), pending.clone());
        SHARED_SINCE_SCAN.fetch_add(1, Ordering::Relaxed);
        pending
    };
    drop(evicted);
    pending
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
pub(super) fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it,
    // unless the title created it during its world's load: a blob on disk
    // is not a live pipeline, so that one is made and kept now.
    if queue_skips_warmed(
        p.warmed.load(Ordering::Relaxed),
        p.world.load(Ordering::Relaxed),
    ) {
        return;
    }
    if super::super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        let resident = p.is_resident_candidate();
        if start_classified(p, QUEUED, resident)
            && LISTED_QUEUED.load(Ordering::Relaxed)
            && left_out(&p.shaders).is_none()
            && !manifest_would_skip(p, resident)
        {
            let shaders: Vec<Arc<Shader>> = p
                .shaders
                .iter()
                .filter(|s| s.claim_prequeue())
                .cloned()
                .collect();
            enqueue_shader_translations(shaders);
        }
    }
}

/// Whether [`queue`] leaves a pipeline to its first draw: one warmed from
/// its blob and released, unless it is kept for the world's load.
pub(super) fn queue_skips_warmed(warmed: bool, world: bool) -> bool {
    warmed && !world
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    // The world's load (after the menu's hold, before the render phases):
    // kept once made (`LARP_KEEP_WORLD_LOAD=1`, opt-in). Otherwise these
    // are made and let go with nothing asking, and the world's first frames
    // make them again at their draws (139 in the first second of one run, a
    // 1.6 s frame).
    if keep_world_load()
        && !p.computes()
        && in_world_load(
            PHASES_HOOKED.load(Ordering::Relaxed),
            HOLD.load(Ordering::Relaxed),
            PHASES_DONE.load(Ordering::Relaxed),
            HOLD_ENDED_MS.load(Ordering::Relaxed),
            crate::host::now_ms(),
        )
        && world_load_admits(&p)
    {
        p.world.store(true, Ordering::Relaxed);
    }
    let resident = p.is_resident_candidate();
    if should_preload_pipeline(preload_drawn_only(), p.computes(), p.lasting(), resident) {
        queue(&p);
    }
    // `LARP_QUAD_PREWARM`: a creation before the render phases (the menu's
    // set, the world's load) has its quad mask variant queued with it, so
    // that the hold and the load make both, and keep it (`keeps_quad_variant`,
    // under the commit guard). Without it, on a start with no list of
    // variants (a new install) each variant's first draw finds none: drawn
    // whole with its base pipeline until the workers have made it
    // (`BudgetedWait::SkipQuadVariant`, the dithered fade-in flickering), or
    // made on the draw thread with `LARP_QUAD_VARIANT_WAIT=1`. `shared` and
    // the queue hand back the one already queued or made, so a variant is
    // never queued twice.
    if quad_prewarm()
        && !PHASES_DONE.load(Ordering::Relaxed)
        && let Some(g) = p.graphics.as_deref()
        && g.takes_quad_mask()
    {
        let q = shared(Pending::quad_of(&p));
        if !q.made_present() {
            queue(&q);
            QUAD_AT_CREATION.fetch_add(1, Ordering::Relaxed);
        }
    }
    p
}

/// Pipelines made and kept because the title created them during its
/// world's load ([`Pending::world`]).
pub(super) static WORLD_LOAD_KEPT: AtomicU64 = AtomicU64::new(0);

/// The most creations the world's load marks to keep: the world's first
/// second made 139 at their draws in one run, so this covers the entry burst
/// while bounding what an 8-12 GB card or a 16-32 GB PC holds extra.
pub(super) const WORLD_LOAD_MAX: u64 = 256;

/// Creations the world's load has marked ([`world_load_admits`]).
pub(super) static WORLD_LOAD_MARKED: AtomicU64 = AtomicU64::new(0);

/// Whether one more creation in the world's load may be marked to keep: not
/// past [`WORLD_LOAD_MAX`], and not once Windows commit headroom is low (the
/// same 4 GiB floor that pauses drawn-pipeline retention).
pub(super) fn world_load_admits(p: &Pending) -> bool {
    if p.world.load(Ordering::Relaxed) {
        return true;
    }
    let marked = WORLD_LOAD_MARKED.load(Ordering::Relaxed);
    if marked.is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE) {
        refresh_drawn_commit_guard();
    }
    if !world_load_may_mark(marked, DRAWN_COMMIT_LOW.load(Ordering::Relaxed)) {
        return false;
    }
    WORLD_LOAD_MARKED.fetch_add(1, Ordering::Relaxed) < WORLD_LOAD_MAX
}

/// [`world_load_admits`] for `marked` creations so far and the commit guard.
pub(super) fn world_load_may_mark(marked: u64, commit_low: bool) -> bool {
    kept_under_commit_guard(marked < WORLD_LOAD_MAX, commit_low)
}

/// Whether `LARP_KEEP_WORLD_LOAD` keeps the pipelines made for the world's
/// load: opt-in, only when it is `1`.
pub(super) fn parse_keep_world_load(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

pub(super) fn keep_world_load() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_keep_world_load(
            luna_core::config::env_var_result("KEEP_WORLD_LOAD")
                .ok()
                .as_deref(),
        )
    })
}

/// The detour of the title's render-phase build is placed
/// ([`render_phases_hooked`]): only then does [`wait_until_all_made`] run,
/// so only then can [`PHASES_DONE`] close the world-load window.
pub(super) static PHASES_HOOKED: AtomicBool = AtomicBool::new(false);

/// When (host ms) the menu's hold ended; 0 while it has not.
pub(super) static HOLD_ENDED_MS: AtomicU64 = AtomicU64::new(0);

/// The longest the world-load window stays open after the hold, in case the
/// render phases are never built (a title left at its menu).
pub(super) const WORLD_LOAD_WINDOW_MS: u64 = 600_000;

/// The menu's hold ended: opens the world-load window ([`in_world_load`]).
/// The clock is read only with `LARP_KEEP_WORLD_LOAD=1`.
pub(super) fn note_hold_ended() {
    if keep_world_load() {
        HOLD_ENDED_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
    }
}

/// Called when the detour of the title's render-phase build is placed.
pub(crate) fn render_phases_hooked() {
    PHASES_HOOKED.store(true, Ordering::Relaxed);
}

/// Whether a creation now falls in the world's load: the render-phase
/// detour is placed, the hold is over, the phases are not built yet, and
/// the hold ended less than [`WORLD_LOAD_WINDOW_MS`] ago. Without the
/// detour nothing would close the window, so it never opens.
pub(super) fn in_world_load(
    hooked: bool,
    hold: bool,
    phases_done: bool,
    hold_ended_ms: u64,
    now_ms: u64,
) -> bool {
    hooked
        && !hold
        && !phases_done
        && hold_ended_ms != 0
        && now_ms.saturating_sub(hold_ended_ms) < WORLD_LOAD_WINDOW_MS
}

/// Queues every pipeline the list of earlier runs names
/// (`super::super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
/// `LARP_QUAD_PREWARM=1` ([`quad_prewarm`]) adds the variant of every
/// pipeline that can take the mask.
pub(super) const LISTED_BATCH_SIZE: usize = 512;

pub(super) fn batch_shared_with_quads(
    batch: Vec<Pending>,
    with_variant: &std::collections::HashSet<String>,
    prewarm_quads: bool,
) -> (Vec<Arc<Pending>>, Vec<Arc<Pending>>) {
    let mut shared = SHARED.lock_or_poison();
    let map = shared.get_or_insert_with(HashMap::new);
    let mut bases = Vec::with_capacity(batch.len());
    let mut quads = Vec::new();
    for p in batch {
        let base = match map.entry(p.key.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let a = Arc::new(p);
                track(&a);
                SHARED_SINCE_SCAN.fetch_add(1, Ordering::Relaxed);
                e.insert(a).clone()
            }
        };
        let needs_quad = base.graphics.as_deref().is_some_and(|g| {
            with_variant.contains(base.key()) || (prewarm_quads && g.takes_quad_mask())
        });
        if needs_quad {
            let q = Pending::quad_of(&base);
            let quad = match map.entry(q.key.clone()) {
                std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let a = Arc::new(q);
                    track(&a);
                    SHARED_SINCE_SCAN.fetch_add(1, Ordering::Relaxed);
                    e.insert(a).clone()
                }
            };
            quads.push(quad);
        }
        bases.push(base);
    }
    (bases, quads)
}

pub(super) fn manifest_would_skip(p: &Pending, resident: bool) -> bool {
    if p.computes()
        || resident
        || keep_graphics_pipelines()
        || p.asked.load(Ordering::Relaxed) != u64::MAX
        || super::super::manifest::mode() != super::super::manifest::Mode::On
    {
        return false;
    }
    super::super::manifest::contains(p.key())
}

pub(super) fn collect_pretranslate_shaders(
    pipelines: &[(Arc<Pending>, bool)],
    manifest_on: bool,
    keep_all_gfx: bool,
) -> Vec<Arc<Shader>> {
    collect_pretranslate_shaders_with(
        pipelines,
        manifest_on,
        keep_all_gfx,
        super::super::manifest::contains_batch,
    )
}

pub(super) fn collect_pretranslate_shaders_with(
    pipelines: &[(Arc<Pending>, bool)],
    manifest_on: bool,
    keep_all_gfx: bool,
    mut in_manifest_fn: impl FnMut(&[&str], &mut [bool]),
) -> Vec<Arc<Shader>> {
    let mut skip_pretranslate = vec![false; pipelines.len()];
    for (idx, (p, _)) in pipelines.iter().enumerate() {
        if left_out(&p.shaders).is_some() {
            skip_pretranslate[idx] = true;
        }
    }
    if manifest_on && !keep_all_gfx {
        let mut check_indices = Vec::new();
        let mut check_keys = Vec::new();
        for (idx, (p, resident)) in pipelines.iter().enumerate() {
            if !skip_pretranslate[idx]
                && !*resident
                && !p.computes()
                && p.asked.load(Ordering::Relaxed) == u64::MAX
            {
                check_indices.push(idx);
                check_keys.push(p.key());
            }
        }
        if !check_keys.is_empty() {
            let mut in_manifest = vec![false; check_keys.len()];
            in_manifest_fn(&check_keys, &mut in_manifest);
            for (idx, present) in check_indices.into_iter().zip(in_manifest) {
                if present {
                    skip_pretranslate[idx] = true;
                }
            }
        }
    }
    let mut shaders = Vec::new();
    for ((p, _), skip) in pipelines.iter().zip(skip_pretranslate) {
        if skip {
            continue;
        }
        for s in &p.shaders {
            if s.claim_prequeue() {
                shaders.push(Arc::clone(s));
            }
        }
    }
    shaders
}

pub(super) fn listed() {
    HOLD.store(true, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name("luna-pipelines-listed".into())
        .spawn(|| {
            // Panic-safe release: a panic in the listing must still let
            // the hold end, or the title sits at the menu forever.
            struct ListedDone;
            impl Drop for ListedDone {
                fn drop(&mut self) {
                    LISTED_QUEUED.store(true, Ordering::Relaxed);
                }
            }
            let _done = ListedDone;
            let began = Instant::now();
            // Before any listed pipeline is queued: those it names are then
            // passed over undescribed (`Pending::make`).
            super::super::manifest::load();
            let with_variant = super::super::created::quads();
            let prewarm_quads = quad_prewarm();
            let manifest_on = super::super::manifest::mode() == super::super::manifest::Mode::On;
            let keep_all_gfx = keep_graphics_pipelines();
            let drawn_only = preload_drawn_only();
            let [mut queued, mut variants, mut deferred_unused] = [0u64; 3];
            // What is read here is also what the first save of the list needs
            // of the files (`super::super::created::seed`), so that the blobs' writer
            // does not read and key them again; only when both read whole.
            let read = super::super::blobs::dir().map(|dir| {
                super::super::created::read_listed_batched(dir, LISTED_BATCH_SIZE, |batch| {
                    let (bases, quads) =
                        batch_shared_with_quads(batch, &with_variant, prewarm_quads);
                    queued += bases.len() as u64;
                    variants += quads.len() as u64;
                    let mut to_queue = Vec::with_capacity(bases.len() + quads.len());
                    for p in bases.into_iter().chain(quads) {
                        if queue_skips_warmed(
                            p.warmed.load(Ordering::Relaxed),
                            p.world.load(Ordering::Relaxed),
                        ) {
                            continue;
                        }
                        if super::super::skipped_shader(&p.shaders).is_some()
                            || p.shaders.is_empty()
                        {
                            continue;
                        }
                        let resident = p.is_resident_candidate();
                        if !should_preload_pipeline(drawn_only, p.computes(), p.lasting(), resident)
                        {
                            deferred_unused += 1;
                            continue;
                        }
                        to_queue.push((p, resident));
                    }
                    if !to_queue.is_empty() {
                        let shaders =
                            collect_pretranslate_shaders(&to_queue, manifest_on, keep_all_gfx);
                        enqueue_shader_translations(shaders);
                        queue_batch(to_queue);
                    }
                })
            });
            let without_shader = match read {
                Some(Ok(read)) => {
                    let n = read.without_shader;
                    super::super::created::seed(read);
                    n
                }
                Some(Err(e)) => {
                    tracing::warn!(error = %e, "pipelines: the listed creations could not be read");
                    0
                }
                None => 0,
            };
            tracing::info!(
                listed = queued + without_shader,
                queued = queued.saturating_sub(deferred_unused),
                deferred_unused,
                quad_mask_variants = variants,
                without_a_stored_shader = without_shader,
                ms = began.elapsed().as_millis() as u64,
                "pipelines: those of the title's creations in earlier runs are queued"
            );
            LISTED_QUEUED.store(true, Ordering::Relaxed);
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}
