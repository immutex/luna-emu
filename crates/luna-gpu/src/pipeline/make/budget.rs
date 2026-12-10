use super::progress::*;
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
    _dropped_once: bool,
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
    // not make later frames wait without a limit.
    match budget {
        Some(_) if is_quad_variant => BudgetedWait::SkipQuadVariant,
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

pub(super) fn should_skip_wait_in_play(
    lasting: bool,
    loaded: bool,
    dropped_once: bool,
    repeat_opt_in: bool,
) -> bool {
    !lasting && loaded && (repeat_opt_in || !dropped_once)
}
