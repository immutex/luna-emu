use super::leaveout::*;
use super::preconfig::*;
use super::*;

pub(super) static KEEP_GRAPHICS_PIPELINES: OnceLock<bool> = OnceLock::new();

// The resident gameplay run reached about 65 GiB of process private commit.
// Warn about comparable workloads at startup without imposing a hard limit.
pub(super) const STARTUP_COMMIT_HEADROOM_BYTES: u64 = 64 << 30;
pub(super) const LOW_COMMIT_HEADROOM_BYTES: u64 = 8 << 30;
/// Stop retaining additional previously-drawn graphics pipelines once Windows
/// commit headroom drops below 4 GiB so 16-32 GiB PCs cannot OOM.
pub(super) const DRAWN_LOW_COMMIT_HEADROOM_BYTES: u64 = 4 << 30;
/// Resume that retention once the headroom is back to 6 GiB or more: 2 GiB
/// of hysteresis, so a reading hovering at the floor does not flap the guard.
pub(super) const DRAWN_RESUME_COMMIT_HEADROOM_BYTES: u64 = 6 << 30;
pub(super) const DRAWN_COMMIT_CHECK_STRIDE: u64 = 64;
pub(super) const COMMIT_SAMPLE_INTERVAL: Duration = Duration::from_secs(30);

pub(super) static GUARDED_BUILDS: AtomicU64 = AtomicU64::new(0);
pub(super) static DRAWN_COMMIT_LOW: AtomicBool = AtomicBool::new(false);
pub(super) static DRAWN_COMMIT_WARNED: AtomicBool = AtomicBool::new(false);

pub(super) fn parse_keep_drawn_pipelines(value: Option<&str>) -> bool {
    luna_core::config::parse_bool_default_on(value)
}

pub(super) fn keep_drawn_pipelines_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        // The same reading as the preload run's own check (`preload_asked`),
        // so `LARP_PRELOAD=0 ` (cmd keeps the space) is a normal run here too.
        let preload = preload_asked(luna_core::config::env_var_result("PRELOAD").ok().as_deref());
        !preload
            && parse_keep_drawn_pipelines(
                luna_core::config::env_var_result("KEEP_DRAWN_PIPELINES")
                    .ok()
                    .as_deref(),
            )
    })
}

pub(super) fn drawn_commit_headroom_low(headroom_bytes: u64) -> bool {
    headroom_bytes < DRAWN_LOW_COMMIT_HEADROOM_BYTES
}

/// Whether a commit sample is wanted this tick: a keeper asks, and a
/// paused guard is looked at whatever the settings (a quad mask variant's
/// worker pauses it with drawn-pipeline retention off).
pub(super) fn commit_sample_wanted(keep_graphics: bool, keep_drawn: bool, paused: bool) -> bool {
    keep_graphics || keep_drawn || paused
}

/// Whether the drawn-pipeline retention is paused after a reading of
/// `headroom_bytes`, given whether it was (`paused`): it pauses below the
/// floor, and resumes only from [`DRAWN_RESUME_COMMIT_HEADROOM_BYTES`] up.
/// A pause used to last the rest of the run, so one low reading (a browser
/// opening, or a page file Windows had not grown yet) stopped retention for
/// the whole session (#2446).
pub(super) fn drawn_commit_paused(paused: bool, headroom_bytes: u64) -> bool {
    match paused {
        true => headroom_bytes < DRAWN_RESUME_COMMIT_HEADROOM_BYTES,
        false => drawn_commit_headroom_low(headroom_bytes),
    }
}

/// Serializes [`refresh_drawn_commit_guard`] (and the progress thread's
/// sampling, which takes it too before applying).
pub(super) static GUARD_REFRESH: Mutex<()> = Mutex::new(());

/// The pause or resume [`drawn_commit_paused`] gives for `commit`, said in
/// the log when it changes. Called with [`GUARD_REFRESH`] held.
pub(super) fn apply_drawn_commit_guard(commit: &SystemCommit) {
    let was = DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
    let paused = drawn_commit_paused(was, commit.headroom());
    if paused == was {
        return;
    }
    DRAWN_COMMIT_LOW.store(paused, Ordering::Relaxed);
    if paused && !DRAWN_COMMIT_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            used_mib = commit.used >> 20,
            limit_mib = commit.limit >> 20,
            page_file_can_grow_mib = commit.growable() >> 20,
            headroom_mib = commit.headroom() >> 20,
            floor_mib = DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 20,
            resume_mib = DRAWN_RESUME_COMMIT_HEADROOM_BYTES >> 20,
            "pipelines: Windows commit headroom fell below 4 GiB; pausing drawn-pipeline and quad mask variant retention to avoid OOM until it is back to 6 GiB"
        );
    } else {
        tracing::info!(
            used_mib = commit.used >> 20,
            limit_mib = commit.limit >> 20,
            headroom_mib = commit.headroom() >> 20,
            "pipelines: drawn-pipeline and quad mask variant retention {}",
            if paused {
                "paused again (Windows commit headroom below 4 GiB)"
            } else {
                "resumed (Windows commit headroom back to 6 GiB or more)"
            }
        );
    }
}

/// Count only candidates subject to the commit guard. An ordinary draw on every
/// stride boundary of the overall graphics counter used to suppress every sample.
pub(super) fn retain_built_graphics(
    guarded: bool,
    builds: &AtomicU64,
    low: &AtomicBool,
    refresh: impl FnOnce(),
) -> bool {
    if !guarded || low.load(Ordering::Relaxed) {
        return false;
    }
    let previous = builds.fetch_add(1, Ordering::Relaxed);
    if previous % DRAWN_COMMIT_CHECK_STRIDE == DRAWN_COMMIT_CHECK_STRIDE - 1 {
        refresh();
    }
    !low.load(Ordering::Relaxed)
}

/// Reads the system commit and pauses or resumes the drawn-pipeline and
/// quad mask variant retention ([`drawn_commit_paused`]).
pub(super) fn refresh_drawn_commit_guard() {
    // One refresh at a time, the sample taken under the lock: two callers
    // (workers, the progress thread) could otherwise store readings of
    // different moments out of order, and an older one clear a newer pause.
    let _one = GUARD_REFRESH.lock_or_poison();
    let Some(commit) = SystemCommit::sample() else {
        return;
    };
    apply_drawn_commit_guard(&commit);
}

pub(super) fn drawn_set() -> &'static std::collections::HashSet<String> {
    static DRAWN: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DRAWN.get_or_init(|| {
        refresh_drawn_commit_guard();
        let drawn = super::super::created::drawn();
        tracing::info!(
            count = drawn.len(),
            "pipelines: graphics pipelines draws asked for in earlier runs are kept resident (LARP_KEEP_DRAWN_PIPELINES=0 to disable)"
        );
        drawn
    })
}

pub(super) fn drawn_before(key: &str) -> bool {
    drawn_set().contains(key)
}

/// Parses `LARP_PRELOAD_DRAWN_ONLY`: `1`/`on`/`true`/`yes` enables fast startup
/// preloading (pre-compiling only compute, lasting, and previously drawn
/// graphics pipelines instead of ~87,000 never-drawn graphics pipelines).
pub(super) fn parse_preload_drawn_only(value: Option<&str>) -> bool {
    luna_core::config::parse_bool_default_off(value)
}

/// Whether `LARP_PRELOAD_DRAWN_ONLY` is active for this run: disabled during
/// explicit `LARP_PRELOAD=1` full cache-warming runs and automatically falls
/// back to full preload when `drawn.bin` is empty (first-ever launch).
pub(super) fn preload_drawn_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if preload_asked(luna_core::config::env_var_result("PRELOAD").ok().as_deref()) {
            return false;
        }
        if !parse_preload_drawn_only(luna_core::config::env_var_result("PRELOAD_DRAWN_ONLY").ok().as_deref()) {
            return false;
        }
        let drawn_count = drawn_set().len();
        if drawn_count == 0 {
            tracing::info!(
                "pipelines: LARP_PRELOAD_DRAWN_ONLY=1 requested, but drawn history is empty; falling back to full preload"
            );
            return false;
        }
        tracing::info!(
            drawn_graphics = drawn_count,
            "pipelines: fast startup preload active (LARP_PRELOAD_DRAWN_ONLY=1); pre-compiling compute, lasting, and previously drawn graphics pipelines only"
        );
        true
    })
}

/// Whether a pipeline should be eagerly queued at startup / creation time.
/// Under `LARP_PRELOAD_DRAWN_ONLY=1`, compute, lasting (skin-bake), and
/// resident-candidate (previously drawn / quad-mask / world-load) pipelines
/// are prewarmed up front while never-drawn graphics pipelines defer until
/// first draw (at which point `ready()` compiles and records them for future runs).
#[inline]
pub(super) fn should_preload_pipeline(
    drawn_only: bool,
    computes: bool,
    lasting: bool,
    resident: bool,
) -> bool {
    !drawn_only || computes || lasting || resident
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None`
/// if it was passed over for its blob and released ([`Pending::release_if_unasked`]).
///
/// `skip`: the warm manifest passes it over (`super::super::manifest::Warm::Skip`)
/// without describing it; otherwise `describe` makes it, loads it or passes
/// it over for its blob on disk (`super::super::blobs::unless_on_disk`), returning
/// what it made and whether it passed it over. Passed over either way, it is
/// released only if nothing asked for it meanwhile: the warming decision was
/// taken before (`Pending::needs_blob_only`), and a draw that asked since
/// then, under the queue's lock, makes `release` refuse, so the pipeline is
/// made here (`host`) rather than left unmade for a draw waiting for it.
pub(super) fn warm_or_make<T>(
    skip: bool,
    describe: impl FnOnce() -> (Option<T>, bool),
    release: impl FnOnce() -> bool,
    host: impl FnOnce() -> Option<T>,
) -> Option<Option<T>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if !passed {
        return Some(made);
    }
    if release() {
        return None;
    }
    Some(host())
}

/// Which counters a pipeline [`warm_or_make`] passed over adds to:
/// `super::super::blobs::PASSED_OVER`, and `super::super::manifest::SKIPPED` when the warm
/// manifest passed it over (`skip`). Neither unless it was `released`: one a
/// draw asked for meanwhile is made after all, and is counted as made.
pub(super) fn passed_over_counted(skip: bool, released: bool) -> (bool, bool) {
    (released, released && skip)
}

/// Forgets what this thread's last description left for the warm manifest
/// (`super::super::blobs::take_last_name`, `super::super::samplers::take_run_own`), before
/// [`Pending::make`] describes a pipeline: what it notes is that pipeline's.
pub(super) fn forget_described() {
    let _ = super::super::blobs::take_last_name();
    let _ = super::super::samplers::take_run_own();
}

/// Whether a quad mask variant is kept resident once made: yes, unless the
/// Windows commit headroom fell below the drawn-pipeline floor
/// ([`refresh_drawn_commit_guard`]), which pauses this retention as it does
/// the drawn pipelines'.
pub(super) fn keeps_quad_variant(is_quad_variant: bool, commit_low: bool) -> bool {
    kept_under_commit_guard(is_quad_variant, commit_low)
}

/// Whether a pipeline `wanted` resident is kept: not while the Windows
/// commit headroom is below the drawn-pipeline floor
/// ([`refresh_drawn_commit_guard`]). The one guard of the quad mask variants
/// ([`keeps_quad_variant`]) and of the world's load (`LARP_KEEP_WORLD_LOAD`,
/// [`world_load_may_mark`]).
pub(super) fn kept_under_commit_guard(wanted: bool, commit_low: bool) -> bool {
    wanted && !commit_low
}

pub(super) fn keep_drawn_pipeline(key: &str) -> bool {
    keep_drawn_pipelines_enabled() && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) && drawn_before(key)
}

/// Sets the startup policy before any host pipelines are created.
pub fn configure_graphics_pipeline_residency(keep: bool) {
    if KEEP_GRAPHICS_PIPELINES.set(keep).is_ok() {
        tracing::info!(
            keep_graphics_pipelines = keep,
            "pipelines: graphics pipeline residency"
        );
        if keep {
            if let Some(commit) = SystemCommit::sample() {
                commit.report(STARTUP_COMMIT_HEADROOM_BYTES, "startup");
            } else {
                tracing::warn!("resident graphics pipelines: could not read Windows system commit");
            }
        }
    }
}

pub(super) fn keep_graphics_pipelines() -> bool {
    KEEP_GRAPHICS_PIPELINES.get().copied().unwrap_or(false)
}
