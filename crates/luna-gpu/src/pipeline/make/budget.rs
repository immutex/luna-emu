use super::progress::*;
use super::runwait::run_with_frame_budget;
use super::shared::PHASES_HOOKED;
use super::watchdog::until_made;
use super::workers::workers;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BudgetedWait {
    SkipQuadVariant,
    Wait(Duration),
    DefaultPath,
}

/// A quad mask variant that is not lasting is never waited for unless
/// `LARP_QUAD_VARIANT_WAIT=1` ([`quad_variant_waits`]), with or without a
/// wait budget: its draw has the base pipeline meanwhile
/// (`draw::State::quad_pipeline`). A lasting one (its pixel program bakes
/// into a target kept across frames) keeps the default wait: drawn whole
/// there, the pixels the mask leaves out would stay.
pub(super) fn budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    budget: Option<Duration>,
    quad_variant_waits: bool,
) -> BudgetedWait {
    if lasting {
        return BudgetedWait::DefaultPath;
    }
    if is_quad_variant && !quad_variant_waits {
        return BudgetedWait::SkipQuadVariant;
    }
    // The budget is per frame, not per pipeline: a prior dropped draw must
    // not make later frames wait without a limit. A quad variant the
    // caller waits for (`quad_variant_waits`) waits within the budget
    // like any pipeline — before, any budget at all skipped it anyway,
    // silently undoing `LARP_QUAD_VARIANT_WAIT=1`.
    match budget {
        Some(d) => BudgetedWait::Wait(d),
        None => BudgetedWait::DefaultPath,
    }
}

/// Whether a draw waits for its quad mask variant (`Pending::quad_of`)
/// being made, `LARP_QUAD_VARIANT_WAIT=1` (the earlier behaviour). By
/// default it does not: a variant not made yet is made on the thread that
/// waits for it, the title's, a graphics compile of up to 2.7 s in one run
/// at sea with the whole frame held. Drawn with its base pipeline meanwhile,
/// the draw covers the pixels the mask would leave out, for the frames until
/// the workers have made the variant.
pub(super) fn quad_variant_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = luna_core::config::env_var_result("QUAD_VARIANT_WAIT").as_deref() == Ok("1");
        if on {
            tracing::info!("pipelines: draws wait for their quad mask variant being made (LARP_QUAD_VARIANT_WAIT)");
        }
        on
    })
}

pub(super) fn parse_wait_budget(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// Opt-in per-frame wait budget (`LARP_PIPELINE_WAIT_MS=<ms>`) for
/// non-lasting graphics pipelines. The budget applies again on each frame
/// until the pipeline is ready; a previously dropped draw does not disable
/// later frame budgets. Unset or 0 keeps the default wait path.
pub(super) fn pipeline_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = parse_wait_budget(luna_core::config::env_var_result("PIPELINE_WAIT_MS").ok().as_deref());
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: graphics pipelines use opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// Gameplay frames (>= 500 draws) rendered in the current world. Once a world
/// has finished loading (120 gameplay frames), non-lasting graphics pipelines
/// build asynchronously on background workers. Returning to a menu/loading
/// screen (3 consecutive <500-draw windows) resets the counter so a newly
/// loaded world/mission gets synchronous first-frame waits again.
pub(super) static GAMEPLAY_FRAMES: AtomicU64 = AtomicU64::new(0);
pub(super) static NON_GAMEPLAY_WINDOWS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_gameplay_frames(frames: u64) {
    NON_GAMEPLAY_WINDOWS.store(0, Ordering::Relaxed);
    GAMEPLAY_FRAMES.fetch_add(frames, Ordering::Relaxed);
}

pub(crate) fn note_non_gameplay_window() {
    if NON_GAMEPLAY_WINDOWS.fetch_add(1, Ordering::Relaxed) + 1 >= 3 {
        GAMEPLAY_FRAMES.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn world_loaded() -> bool {
    PHASES_DONE.load(Ordering::Relaxed) && GAMEPLAY_FRAMES.load(Ordering::Relaxed) >= 120
}

pub(super) fn async_pipelines_opt_in() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        luna_core::config::parse_bool_default_off(
            luna_core::config::env_var("ASYNC_PIPELINES").as_deref(),
        )
    })
}

/// Opt-in (`LARP_PIPELINE_SKIP_NEW_MS=<ms>`; unset or 0 keeps the default
/// waits): in play (the title's render phases built), a draw whose
/// graphics pipeline is new to the cache is skipped while a worker makes
/// it, for up to `<ms>` from its first skip, and waits as before after
/// that. See [`may_skip`].
pub(super) fn skip_new_for() -> Option<Duration> {
    static FOR: OnceLock<Option<Duration>> = OnceLock::new();
    *FOR.get_or_init(|| {
        let limit = parse_wait_budget(
            luna_core::config::env_var_result("PIPELINE_SKIP_NEW_MS")
                .ok()
                .as_deref(),
        );
        if let Some(d) = limit {
            tracing::info!(
                limit_ms = d.as_millis() as u64,
                "pipelines: in play, draws with a pipeline new to the cache are skipped while a worker makes it \
                 (LARP_PIPELINE_SKIP_NEW_MS)"
            );
        }
        limit
    })
}

/// What a frame's draws with new pipelines wait, in all, for workers before
/// they are skipped ([`skips_new`]).
const SKIP_NEW_WAIT: Duration = Duration::from_millis(4);

/// Waits up to [`SKIP_NEW_WAIT`] per title frame (all threads) for a worker
/// to finish `p`: a budget of its own, not `LARP_PIPELINE_WAIT_MS`'s
/// ([`wait_budgeted`]), so neither switch spends the other's.
pub(super) fn wait_skip_new(p: &Pending, frame: u64) {
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    run_with_frame_budget(&SPENT, SKIP_NEW_WAIT, frame, |left| {
        until_made(p, left);
    });
}

/// Whether skipping a draw with `p` is allowed `now_ms` when its first skip
/// was `first_ms` (`u64::MAX`: none yet) and skips may last `limit_ms`.
pub(super) fn skip_window_open(first_ms: u64, now_ms: u64, limit_ms: u64) -> bool {
    first_ms == u64::MAX || now_ms.saturating_sub(first_ms) < limit_ms
}

/// Whether this draw with `p`, not made yet, may be skipped
/// ([`skip_new_for`]) after its short wait.
pub(super) fn skips_new(p: &Pending) -> bool {
    let Some(limit) = skip_new_for() else {
        return false;
    };
    if p.base.is_some() || super::super::holding_input() || !workers() {
        return false;
    }
    if !PHASES_DONE.load(Ordering::Relaxed) {
        if !PHASES_HOOKED.load(Ordering::Relaxed) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    "pipelines: LARP_PIPELINE_SKIP_NEW_MS skips nothing in this run: the title's render-phase \
                     build is not detoured, so play is not told apart from the world's load"
                );
            });
        }
        return false;
    }
    if !may_skip(p) {
        if !p.lasting()
            && !p.warmed.load(Ordering::Relaxed)
            && p.shaders.iter().any(|s| s.stores_anything())
        {
            note_kept_for_stores(p);
        }
        return false;
    }
    let first = p.skipped_since.load(Ordering::Relaxed);
    skip_window_open(first, crate::host::now_ms(), limit.as_millis() as u64)
}

/// Whether a draw with `p` may be skipped at all while it is made
/// ([`skips_new`]): new to the cache (not [`Pending::warmed`], and no
/// blob of it named by the warm manifest, [`super::super::manifest::contains`]:
/// one made from its blob in under a millisecond waits), not
/// [`Pending::lasting`], and no program of it can store anything
/// ([`Shader::stores_anything`]). A skipped draw then leaves nothing out
/// but its pixels in its targets.
pub(super) fn may_skip(p: &Pending) -> bool {
    // The culling chain is never skipped (its draws would read another
    // frame's counts): `crate::cullfirst`.
    !(crate::cullfirst::on() && p.shaders.iter().any(|s| s.cull))
        && !p.lasting()
        && !p.warmed.load(Ordering::Relaxed)
        && !p.shaders.iter().any(|s| s.stores_anything())
        && !super::super::manifest::contains(&p.key)
}

/// Pipelines new to the cache whose draws waited, not skipped, because a
/// program of them can store ([`may_skip`]).
static KEPT_FOR_STORES: AtomicU64 = AtomicU64::new(0);

/// Says, for the first 16 and then at each power of two, a pipeline new to
/// the cache whose draws wait for it because a program of it can store.
pub(super) fn note_kept_for_stores(p: &Pending) {
    if p.kept_for_stores.swap(true, Ordering::Relaxed) {
        return;
    }
    let nth = KEPT_FOR_STORES.fetch_add(1, Ordering::Relaxed) + 1;
    if nth <= 16 || nth.is_power_of_two() {
        tracing::info!(
            shaders = ?p.shaders,
            nth,
            "pipeline: draws with a new pipeline wait for it, not skipped: a program of it can store"
        );
    }
}

/// A draw with `p` is skipped: the first one starts its window.
pub(super) fn note_skipped(p: &Pending) {
    let now = crate::host::now_ms();
    if p.skipped_since
        .compare_exchange(u64::MAX, now, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        SKIPPED_NEW.fetch_add(1, Ordering::Relaxed);
    }
}

/// Pipelines new to the cache whose draws were skipped while a worker made
/// them ([`skips_new`]), and those made since (said as they are made).
static SKIPPED_NEW: AtomicU64 = AtomicU64::new(0);
static SKIPPED_NEW_MADE: AtomicU64 = AtomicU64::new(0);

/// Says, for the first 16 and then at each power of two, how long draws
/// with a new pipeline were skipped before a worker made it.
pub(super) fn note_made_after_skips(p: &Pending) {
    let first = p.skipped_since.load(Ordering::Relaxed);
    if first == u64::MAX {
        return;
    }
    let nth = SKIPPED_NEW_MADE.fetch_add(1, Ordering::Relaxed) + 1;
    if nth <= 16 || nth.is_power_of_two() {
        tracing::info!(
            ms = crate::host::now_ms().saturating_sub(first),
            made = p.made.get().is_some_and(Option::is_some),
            shaders = ?p.shaders,
            nth,
            new_pipelines_skipped = SKIPPED_NEW.load(Ordering::Relaxed),
            new_pipelines_kept_for_stores = KEPT_FOR_STORES.load(Ordering::Relaxed),
            shared_pipelines_let_go = super::shared::SHARED_EVICTED.load(Ordering::Relaxed),
            "pipeline: draws with a new pipeline were skipped while a worker made it"
        );
    }
}

pub(super) fn should_skip_wait_in_play(
    lasting: bool,
    loaded: bool,
    dropped_once: bool,
    repeat_opt_in: bool,
) -> bool {
    !lasting && loaded && (repeat_opt_in || !dropped_once)
}
