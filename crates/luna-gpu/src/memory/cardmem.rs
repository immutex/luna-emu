//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!(
            "card memory: budget {} MB (--card-budget); the lower of it and the system's holds",
            b >> 20
        );
    }
    if trim_capped() {
        tracing::info!(
            "card memory: the kept textures' trim asks the heaps for no more free space than the reserve \
             (LARP_TRIM_CAP=1; unset or 0 keeps the old ask, the whole overshoot)"
        );
    } else {
        tracing::info!(
            "card memory: the kept textures' trim asks for the whole overshoot past the target \
             (the default; LARP_TRIM_CAP=1 caps it at the reserve)"
        );
    }
    if trim_v2() {
        tracing::info!(
            "card memory: where the trim's ask is out of reach of the heaps' free space and every kept texture, \
             the store is kept, dropped only to hold a floor of free space (LARP_TRIM_V2=1; unset or 0 keeps the v1 trim, \
             which empties the store then)"
        );
    } else {
        tracing::info!(
            "card memory: the kept textures' trim empties the store where its ask is out of reach (the default; LARP_TRIM_V2=1 keeps a floor; \
             the v1 trim)"
        );
    }
}

/// Whether the kept textures' trim asks for at most the reserve
/// ([`Figures::trim_asked`]): `LARP_TRIM_CAP`, read once; off unless `1`,
/// `on` or `true`.
pub(crate) fn trim_capped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_trim_cap(luna_core::config::env_var("TRIM_CAP").as_deref()))
}

/// Whether the kept textures' trim keeps the store where its ask is out of
/// reach (`crate::mips` `trim_goal`): `LARP_TRIM_V2`, read once; off unless
/// `1`, `on` or `true`.
pub(crate) fn trim_v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_trim_cap(luna_core::config::env_var("TRIM_V2").as_deref()))
}

fn parse_trim_cap(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "true"))
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a thirty-second
    /// of it, at least [`MARGIN_LEAST`]. (A sixteenth left ~220 MB of an
    /// 8 GB card's budget unusable while the stream pool refused loads
    /// for size; upstream #5690 measured the same and halved it.)
    pub(crate) fn target(&self) -> u64 {
        self.budget
            .saturating_sub((self.budget / 32).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }

    /// The free space the kept textures' trim asks of the streamed
    /// textures' heaps (`crate::mips` `Store::trim`): what the use is past
    /// the target less the reserve. `capped` ([`trim_capped`]): no more than
    /// the reserve. Uncapped, a use past the target by more than the heaps'
    /// free space (memory of other pools, free space in partly used heaps)
    /// asks for more than dropping kept textures can free, since a dropped
    /// texture frees a piece inside its heap and the use falls only when a
    /// whole heap empties: the trim then empties the store at every frame
    /// (`Lumice/warp-linux` `bac18e5`, triage `cardmem-growth-20261208`).
    /// Capped, the heaps are held at the reserve's free space, which the
    /// next textures take, and the rest is kept.
    pub(crate) fn trim_asked(&self, capped: bool) -> u64 {
        let asked = self
            .used
            .saturating_add(self.reserve())
            .saturating_sub(self.target());
        if capped {
            asked.min(self.reserve())
        } else {
            asked
        }
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 160 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
});

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
fn look() -> (Option<Figures>, u64) {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0);
    };
    let frame = crate::frame::current();
    let mut l = LOOK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at
        .is_some_and(|at| l.frame == frame && at.elapsed() < HELD)
    {
        return (l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    l.figures = host.video_memory().map(|[system, used, ..]| Figures {
        budget: if asked == 0 {
            system
        } else {
            system.min(asked)
        },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    let over = l.figures.is_some_and(|f| f.used > f.target());
    OVER_TARGET.store(over, Relaxed);
    if over {
        add(LOOKS_OVER, 1);
    }
    let out = (l.figures, l.heaps);
    drop(l);
    if let Some(f) = out.0 {
        maybe_update_auto_drop(f, host);
        // The pool budget rises a step a frame while the pool refuses
        // hand-outs and the card stays under the target (`crate::pager`).
        crate::pager::elastic_tick(f.used, texture_heap_room(), f.target());
        // Spare empty card heaps go back while the use is over target.
        crate::heaps::trim_empty_card(over);
    }
    out
}

/// Free space in the streamed textures' heaps, less one heap (the
/// allocator keeps one spare): room under the card's target for the
/// elastic pool budget ([`crate::pager::elastic_tick`]).
fn texture_heap_room() -> u64 {
    crate::texheap::bytes().map_or(0, |[heaps, taken]| {
        heaps
            .saturating_sub(taken)
            .saturating_sub(crate::texheap::block_size())
    })
}

/// Whether the last frame's card-memory look was over [`Figures::target`].
/// Lock-free so allocators (`crate::sparse`, `crate::heaps`) can query pressure
/// under their own locks without risking lock-order inversions.
#[inline]
pub(crate) fn over_target() -> bool {
    OVER_TARGET.load(Relaxed)
}

static OVER_TARGET: AtomicBool = AtomicBool::new(false);
static PHYSICAL_VRAM: AtomicU64 = AtomicU64::new(0);
static STREAM_REFUSALS: AtomicU64 = AtomicU64::new(0);
static AUTO_TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);
/// Dynamic mip dimension cap managed by [`DynamicGovernor`] (`0`, `2048`, `1024`, `512`, `256`).
static AUTO_MAX_TEX_DIM: AtomicU32 = AtomicU32::new(0);

/// Adapter physical-memory threshold below which automatic low-VRAM texture
/// detail scaling is active (10 GiB, matching `crate::pager::auto_stream_budget`).
const LOW_VRAM_PHYSICAL: u64 = 10 << 30;
/// Process card-budget threshold below which automatic texture detail scaling
/// also activates (covers `--card-budget` testing on large cards).
const LOW_VRAM_BUDGET: u64 = 9 << 30;
/// Adapter physical-memory threshold below which 1 level of texture detail
/// drop is applied from startup (6 GiB cards).
const ULTRA_LOW_VRAM_PHYSICAL: u64 = 7 << 30;

/// Cadence of automatic texture-detail pressure checks.
const AUTO_CHECK_EVERY: Duration = Duration::from_secs(2);
/// Minimum wait between two escalations so a transient loading burst does not
/// jump straight from 0 to 2.
const AUTO_ESCALATE_COOLDOWN: Duration = Duration::from_secs(6);
/// Budget refusals within one check window that trigger an escalation.
const AUTO_REFUSAL_THRESHOLD: u64 = 32;
/// Consecutive over-target windows (3 × 2 s = 6 s) that trigger an escalation.
const AUTO_OVER_WINDOWS: u32 = 3;
/// Consecutive calm windows (15 × 2 s = 30 s) required before relaxing by 1 level.
const AUTO_CALM_WINDOWS: u32 = 15;

fn auto_flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| {
            v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
                && !v.eq_ignore_ascii_case("no")
        })
}

/// Whether automatic low-VRAM texture detail scaling is enabled
/// (`LARP_AUTO_TEXTURE_DROP`, default on).
#[inline]
fn auto_texture_drop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = auto_flag_on(luna_core::config::env_var_os("AUTO_TEXTURE_DROP").as_deref());
        tracing::info!(
            on,
            "card memory: automatic low-VRAM texture detail scaling (LARP_AUTO_TEXTURE_DROP)"
        );
        on
    })
}

/// Baseline automatic texture-drop floor for a card of `physical` dedicated
/// bytes (0 for unknown or ≥ 7 GiB cards; 1 for 6 GiB cards).
const fn auto_drop_floor(physical: u64) -> u32 {
    if physical > 0 && physical < ULTRA_LOW_VRAM_PHYSICAL {
        1
    } else {
        0
    }
}

/// Whether a card with `physical` dedicated bytes and `card_budget` process
/// card budget (`Figures::budget` = `min(DXGI system budget, --card-budget)`
/// via [`ask`]; `--stream-budget` only configures `crate::pager` and never
/// modifies `Figures::budget`) qualifies for automatic texture detail scaling.
const fn is_low_vram_for_auto_drop(physical: u64, card_budget: u64) -> bool {
    (physical > 0 && physical < LOW_VRAM_PHYSICAL)
        || (card_budget > 0 && card_budget < LOW_VRAM_BUDGET)
}

const MAX_DYNAMIC_STAGE: u32 = 4;
/// Maximum stage reachable from soft over-target pressure (`used > target`,
/// still `<= budget`): `1` (`max_tex_dim = 2048`). Visibly coarser caps
/// (`1024` / `512` / `256`) are reserved for real budget / WDDM overrun so
/// steady-state gameplay near `--card-budget` cannot cascade down to 256 px
/// blurry textures.
const MAX_SOFT_STAGE: u32 = 1;
/// Maximum stage reachable when over `--card-budget` but still under the OS
/// DXGI budget (`used > budget && used <= system`): `2` (`max_tex_dim = 1024`).
/// Stages `3` (`512`) and `4` (`256`) are reserved for real WDDM budget
/// overrun (`used > system`).
const MAX_LOCAL_BUDGET_STAGE: u32 = 2;
const HARD_OVER_BUDGET_HOLD: Duration = Duration::from_secs(3);
const HARD_OVER_BUDGET_COOLDOWN: Duration = Duration::from_secs(10);
const SOFT_OVER_TARGET_HOLD: Duration = Duration::from_secs(10);
const SOFT_OVER_TARGET_COOLDOWN: Duration = Duration::from_secs(15);
const RECOVERY_HOLD: Duration = Duration::from_secs(15);
const RECOVERY_COOLDOWN: Duration = Duration::from_secs(10);
const RECOVERY_MARGIN_MIN: u64 = 256 << 20;
const RECOVERY_MARGIN_MAX: u64 = 512 << 20;

/// The tex-dim cap for a governor `stage` (`0..=4`): `0` healthy, then
/// `2048`, `1024`, `512`, `256` — every stage distinct, so an escalation
/// buys relief (and a recovery buys detail back) instead of, as before,
/// a stage change that kept the same cap and only delayed the next.
/// (Texture-drop levels stay with [`AutoDrop`]; the governor owns only
/// the dimension cap, so the two never fight.)
const fn stage_max_tex_dim(stage: u32) -> u32 {
    match stage {
        0 => 0,
        1 => 2048,
        2 => 1024,
        3 => 512,
        _ => 256,
    }
}

/// 4-stage graduated hysteresis state machine driving [`AUTO_MAX_TEX_DIM`]
/// from live DXGI VRAM pressure (adapted from MiniXS's dynamic governor;
/// its texture-drop output is not ported, [`AutoDrop`] owns that here).
#[derive(Debug, Clone, Copy)]
struct DynamicGovernor {
    stage: u32,
    over_budget_since: Option<Instant>,
    over_target_since: Option<Instant>,
    under_recovery_since: Option<Instant>,
    last_change: Option<Instant>,
}

impl DynamicGovernor {
    const fn new() -> Self {
        Self {
            stage: 0,
            over_budget_since: None,
            over_target_since: None,
            under_recovery_since: None,
            last_change: None,
        }
    }

    fn reset_sustained(&mut self) {
        self.over_budget_since = None;
        self.over_target_since = None;
        self.under_recovery_since = None;
    }

    fn cooldown_elapsed(&self, now: Instant, cooldown: Duration) -> bool {
        self.last_change
            .is_none_or(|last| now.saturating_duration_since(last) >= cooldown)
    }

    fn try_recover(&mut self, now: Instant) -> Option<(u32, u32, &'static str)> {
        if self.stage == 0 {
            self.under_recovery_since = None;
            return None;
        }
        let since = *self.under_recovery_since.get_or_insert(now);
        if now.saturating_duration_since(since) >= RECOVERY_HOLD
            && self.cooldown_elapsed(now, RECOVERY_COOLDOWN)
        {
            let old = self.stage;
            self.stage -= 1;
            self.under_recovery_since = None;
            self.last_change = Some(now);
            return Some((old, self.stage, "VRAM headroom recovered"));
        }
        None
    }

    fn step(&mut self, f: Figures, now: Instant) -> Option<(u32, u32, &'static str)> {
        if f.budget == 0 {
            // No figures this look: hold the sustained timers rather than
            // resetting them — a flaky zero reading must not restart
            // every escalation hold from nothing.
            return None;
        }
        let target = f.target();
        if f.used > f.budget {
            self.over_target_since.get_or_insert(now);
            let hard_cap = if f.used > f.system {
                MAX_DYNAMIC_STAGE
            } else {
                MAX_LOCAL_BUDGET_STAGE
            };
            if self.stage > hard_cap {
                // Stages 3-4 (512/256 px) are strictly for OS DXGI overrun
                // (`used > system`). Once VRAM drops back under `system` (even
                // if still above local `--card-budget`, e.g. after long-session
                // PSO growth), relax cleanly back down to Stage 2 (1024 px).
                self.over_budget_since = None;
                return self.try_recover(now);
            }
            self.under_recovery_since = None;
            if self.stage >= hard_cap {
                self.over_budget_since = None;
                return None;
            }
            let since = *self.over_budget_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= HARD_OVER_BUDGET_HOLD
                && self.cooldown_elapsed(now, HARD_OVER_BUDGET_COOLDOWN)
            {
                let old = self.stage;
                self.stage += 1;
                self.reset_sustained();
                self.last_change = Some(now);
                let reason = if f.used > f.system {
                    "over DXGI budget"
                } else {
                    "over card budget"
                };
                return Some((old, self.stage, reason));
            }
            return None;
        }
        if f.used > target {
            self.over_budget_since = None;
            if self.stage > MAX_LOCAL_BUDGET_STAGE {
                return self.try_recover(now);
            }
            self.under_recovery_since = None;
            let since = *self.over_target_since.get_or_insert(now);
            if self.stage < MAX_SOFT_STAGE
                && now.saturating_duration_since(since) >= SOFT_OVER_TARGET_HOLD
                && self.cooldown_elapsed(now, SOFT_OVER_TARGET_COOLDOWN)
            {
                let old = self.stage;
                self.stage += 1;
                self.reset_sustained();
                self.last_change = Some(now);
                return Some((old, self.stage, "sustained over VRAM target"));
            }
            return None;
        }
        self.over_budget_since = None;
        self.over_target_since = None;
        // Stages >= 2 (1024/512/256) relax back down as soon as VRAM stays at
        // or under target; stage 1 (2048 -> uncapped) requires a modest
        // 1/16 headroom margin (256..=512 MiB) to prevent ping-ponging.
        let recovery_margin = (f.budget / 16).clamp(RECOVERY_MARGIN_MIN, RECOVERY_MARGIN_MAX);
        let can_recover = self.stage >= 2 || f.used.saturating_add(recovery_margin) <= f.budget;
        if can_recover {
            return self.try_recover(now);
        }
        // Neutral band (`<= target`, headroom < recovery_margin): hold steady.
        self.under_recovery_since = None;
        None
    }
}

static GOVERNOR: Mutex<DynamicGovernor> = Mutex::new(DynamicGovernor::new());

#[derive(Debug, Default)]
struct AutoDrop {
    level: u32,
    over_streak: u32,
    over_os_streak: u32,
    refusal_streak: u32,
    calm_streak: u32,
    last_check: Option<Instant>,
    last_change: Option<Instant>,
}

impl AutoDrop {
    fn seed_floor(&mut self, floor: u32, now: Instant) -> bool {
        if floor > self.level {
            self.level = floor.min(MOST_TEXTURE_DROP);
            self.last_change = Some(now);
            true
        } else {
            false
        }
    }

    fn reset_streaks(&mut self) {
        self.over_streak = 0;
        self.over_os_streak = 0;
        self.refusal_streak = 0;
        self.calm_streak = 0;
    }

    /// Evaluates one check window. Returns `Some((new_level, reason))` if the
    /// automatic drop level changed.
    fn step(
        &mut self,
        now: Instant,
        f: Figures,
        physical: u64,
        refusals: u64,
    ) -> Option<(u32, &'static str)> {
        if self
            .last_check
            .is_some_and(|t| now.saturating_duration_since(t) < AUTO_CHECK_EVERY)
        {
            return None;
        }
        self.last_check = Some(now);

        if !is_low_vram_for_auto_drop(physical, f.budget) {
            self.reset_streaks();
            if self.level != 0 {
                self.level = 0;
                self.last_change = Some(now);
                return Some((0, "sufficient card memory"));
            }
            return None;
        }

        let floor = auto_drop_floor(physical);
        if self.level < floor {
            self.level = floor;
            self.reset_streaks();
            self.last_change = Some(now);
            return Some((self.level, "6 GB card baseline"));
        }

        let target = f.target();
        let over = f.used > target;
        let over_os = f.used > f.system;
        // Level 2 is reserved strictly for OS WDDM budget overrun (`used > system`),
        // so once VRAM returns at or under `target` — or comfortably below the OS
        // budget (`system - budget/32`, e.g. ~200 MiB below OS budget after long-
        // session PSO growth) — it recovers back to Level 1 without demanding an
        // unreachable `-10%` margin or zero pager refusals.
        // Level 1 -> 0 still requires zero refusals and a 1/16 headroom margin
        // below target to avoid ping-ponging.
        let calm = if self.level >= 2 {
            let os_safe = f.system.saturating_sub(f.budget / 32);
            f.used <= target.max(os_safe)
        } else {
            let calm_ceiling = target.saturating_sub(f.budget / 16);
            refusals == 0 && f.used <= calm_ceiling
        };

        if over {
            self.over_streak = self.over_streak.saturating_add(1);
        } else {
            self.over_streak = 0;
        }

        if over_os {
            self.over_os_streak = self.over_os_streak.saturating_add(1);
        } else {
            self.over_os_streak = 0;
        }

        if refusals >= AUTO_REFUSAL_THRESHOLD {
            self.refusal_streak = self.refusal_streak.saturating_add(1);
        } else {
            self.refusal_streak = 0;
        }

        if calm {
            self.calm_streak = self.calm_streak.saturating_add(1);
        } else {
            self.calm_streak = 0;
        }

        let cooldown_ok = self
            .last_change
            .is_none_or(|t| now.saturating_duration_since(t) >= AUTO_ESCALATE_COOLDOWN);
        if self.level < MOST_TEXTURE_DROP && cooldown_ok {
            if self.level == 0 {
                // When VRAM is near or above target (`used > target - budget/16`),
                // react immediately to stream-pool refusal bursts; when ample VRAM
                // headroom remains (e.g. initial load-in while elastic streaming
                // expands), require `AUTO_OVER_WINDOWS` consecutive refusal windows
                // so a transient 2 s burst does not halve texture detail.
                let vram_tight = f.used > target.saturating_sub(f.budget / 16);
                if refusals >= AUTO_REFUSAL_THRESHOLD
                    && (vram_tight || self.refusal_streak >= AUTO_OVER_WINDOWS)
                {
                    self.level = 1;
                    self.reset_streaks();
                    self.last_change = Some(now);
                    return Some((self.level, "stream pool budget refusals"));
                }
                if self.over_streak >= AUTO_OVER_WINDOWS {
                    self.level = 1;
                    self.reset_streaks();
                    self.last_change = Some(now);
                    return Some((self.level, "sustained VRAM usage above target"));
                }
            } else {
                // Level 2 (quarter-resolution textures) requires sustained OS
                // WDDM budget overrun (`used > system`) — never a single-tick
                // WDDM budget dip piggybacking on soft over-target `over_streak`.
                if self.over_os_streak >= 2 && refusals >= AUTO_REFUSAL_THRESHOLD {
                    self.level += 1;
                    self.reset_streaks();
                    self.last_change = Some(now);
                    return Some((self.level, "stream pool budget refusals"));
                }
                if self.over_os_streak >= AUTO_OVER_WINDOWS {
                    self.level += 1;
                    self.reset_streaks();
                    self.last_change = Some(now);
                    return Some((self.level, "sustained VRAM usage above OS budget"));
                }
            }
        }

        if self.level > floor && self.calm_streak >= AUTO_CALM_WINDOWS {
            self.level -= 1;
            self.calm_streak = 0;
            self.last_change = Some(now);
            return Some((self.level, "sustained VRAM headroom"));
        }

        None
    }
}

static AUTO_DROP: Mutex<AutoDrop> = Mutex::new(AutoDrop {
    level: 0,
    over_streak: 0,
    over_os_streak: 0,
    refusal_streak: 0,
    calm_streak: 0,
    last_check: None,
    last_change: None,
});

/// Records a stream-pool budget refusal (`crate::pager`) so low-VRAM automatic
/// texture detail scaling can react before models starve.
#[inline]
pub(crate) fn note_stream_refusal() {
    STREAM_REFUSALS.fetch_add(1, Relaxed);
}

#[cfg(test)]
pub(crate) fn stream_refusal_count() -> u64 {
    STREAM_REFUSALS.load(Relaxed)
}

/// Seeds the initial automatic texture detail floor once the adapter's
/// dedicated memory is known (`crate::pager::lower_budget`).
pub(crate) fn init_low_vram_texture_drop(physical: u64) {
    if physical != 0 {
        PHYSICAL_VRAM.store(physical, Relaxed);
    }
    if !auto_texture_drop_enabled() {
        return;
    }
    let floor = auto_drop_floor(physical);
    if floor == 0 {
        return;
    }
    let changed = {
        let mut s = AUTO_DROP
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        s.seed_floor(floor, Instant::now())
    };
    if changed {
        AUTO_TEXTURE_DROP.store(u64::from(floor), Relaxed);
        tracing::info!(
            "card memory: automatic texture detail started at {} level below the title's choice for {} MB card \
             (LARP_AUTO_TEXTURE_DROP=0 to disable)",
            floor,
            physical >> 20
        );
    }
}

fn maybe_update_auto_drop(f: Figures, host: &crate::host::Host) {
    let now = Instant::now();
    if auto_texture_drop_enabled() {
        // The governor first, on its own cadence (every look; its holds
        // are timed in seconds): before, it sat behind `AutoDrop`'s
        // two-second gate and that gate's early return, stepping late
        // and only when the drop check happened to run.
        let gov_changed = {
            let mut g = GOVERNOR
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.step(f, now)
        };
        if let Some((old, new, reason)) = gov_changed {
            let dim = stage_max_tex_dim(new);
            AUTO_MAX_TEX_DIM.store(dim, Relaxed);
            tracing::info!(
                "card memory: dynamic VRAM stage {old} -> {new} (max_tex_dim={dim}; {reason}; \
                 LARP_AUTO_TEXTURE_DROP=0 to disable)"
            );
        }
    }
    if !auto_texture_drop_enabled() {
        return;
    }
    let mut physical = PHYSICAL_VRAM.load(Relaxed);
    if physical == 0 {
        physical = host.adapter_memory();
        if physical != 0 {
            PHYSICAL_VRAM.store(physical, Relaxed);
        }
    }
    let changed = {
        let mut s = AUTO_DROP
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.last_check
            .is_some_and(|t| now.saturating_duration_since(t) < AUTO_CHECK_EVERY)
        {
            return;
        }
        let refusals = STREAM_REFUSALS.swap(0, Relaxed);
        s.step(now, f, physical, refusals)
    };
    if let Some((level, reason)) = changed {
        AUTO_TEXTURE_DROP.store(u64::from(level), Relaxed);
        tracing::info!(
            "card memory: automatic texture detail adjusted to {} level(s) below the title's choice ({reason}; \
             LARP_AUTO_TEXTURE_DROP=0 to disable)",
            level
        );
    }
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`luna_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The effective levels below the title's choice (the stricter of the player's
/// setting and automatic low-VRAM scaling); read at every band the title
/// chooses.
/// Dynamic mip dimension cap (`0` when uncapped, else `2048`/`1024`/`512`)
/// currently requested by the VRAM pressure governor.
pub(crate) fn auto_max_tex_dim() -> u32 {
    AUTO_MAX_TEX_DIM.load(Relaxed)
}

pub fn texture_drop() -> u32 {
    (TEXTURE_DROP
        .load(Relaxed)
        .max(AUTO_TEXTURE_DROP.load(Relaxed)) as u32)
        .min(MOST_TEXTURE_DROP)
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        luna_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else {
        return true;
    };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    let may = f.used + PLACED_SINCE.load(Relaxed) + bytes <= f.budget / 10 * 8;
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    may
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` (also the switch words `true`/`on`/`yes`
/// or `false`/`off`/`no`) says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        parse_alias_share_override(luna_core::config::env_var_os("ALIAS_SHARE").as_deref())
    });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// Parses `LARP_ALIAS_SHARE` with the shared switch words
/// (case-insensitive, surrounding whitespace ignored): blank or
/// unrecognised values are `None`, so the automatic budget rule applies.
fn parse_alias_share_override(value: Option<&std::ffi::OsStr>) -> Option<bool> {
    let word = value?.to_str()?.trim();
    if word.eq_ignore_ascii_case("1")
        || word.eq_ignore_ascii_case("true")
        || word.eq_ignore_ascii_case("on")
        || word.eq_ignore_ascii_case("yes")
    {
        Some(true)
    } else if word.eq_ignore_ascii_case("0")
        || word.eq_ignore_ascii_case("false")
        || word.eq_ignore_ascii_case("off")
        || word.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        None
    }
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
/// Changes of a named mip texture (`crate::mips` `Store::find`): answered
/// from a kept texture; not in the store (made and uploaded); of those, a
/// name the trim had dropped (among its last drops, `crate::mips`
/// `Dropped`): made again. Counted in every build (the mip line's own counts
/// are of diagnostics builds).
pub(crate) const KEPT_FOUND: usize = 9;
pub(crate) const NOT_FOUND: usize = 10;
pub(crate) const MADE_AGAIN: usize = 11;
/// Looks at which the trim dropped every kept texture and still had less
/// free space than it went for: its ask, or with `LARP_TRIM_V2` where the
/// ask is out of reach, the floor (`crate::mips` `trim_goal`).
pub(crate) const TRIM_SHORT: usize = 12;
/// Looks at which the trim's ask was more than the heaps' free space and
/// every kept texture together (counted with the switch on or off; with it
/// off each is also one of [`TRIM_SHORT`]).
pub(crate) const OUT_OF_REACH: usize = 13;
const COUNTS: usize = 14;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded"
            .to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES
        .iter()
        .map(|&(class, name)| format!("{name} {}", mb(by[class as usize])))
        .collect::<Vec<_>>()
        .join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {} MB in heaps of one texture",
            mb(crate::texheap::block_size()),
            mb(all.saturating_sub(pooled))
        )
    });
    let auto_drop = AUTO_TEXTURE_DROP.load(Relaxed);
    let auto_drop_note = if auto_drop > 0 {
        format!("; auto texture drop {auto_drop} level(s)")
    } else {
        String::new()
    };
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}{auto_drop_note}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB; changes of named mip textures: {} from a kept texture, {} not \
         kept ({} of them dropped by the trim before: made again); {} looks the trim emptied the store short of its \
         ask of {} MB free (or of the floor, below) ({}); {} looks the ask was out of reach of the free space and \
         every kept texture ({})",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system {
            " (--card-budget)"
        } else {
            ""
        },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
        c[KEPT_FOUND],
        c[NOT_FOUND],
        c[MADE_AGAIN],
        c[TRIM_SHORT],
        mb(f.trim_asked(trim_capped())),
        if trim_capped() {
            "capped at the reserve"
        } else {
            "not capped: LARP_TRIM_CAP unset"
        },
        c[OUT_OF_REACH],
        if trim_v2() {
            format!(
                "the store kept, held at a floor of {} MB free: LARP_TRIM_V2",
                mb(crate::mips::trim_floor_now(&f))
            )
        } else {
            "the store emptied: LARP_TRIM_V2 unset".to_owned()
        },
    )
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::time::{Duration, Instant};

    use super::{
        AUTO_CALM_WINDOWS, AUTO_CHECK_EVERY, AUTO_ESCALATE_COOLDOWN, AUTO_OVER_WINDOWS,
        AUTO_REFUSAL_THRESHOLD, AutoDrop, Figures, auto_drop_floor, auto_flag_on,
        parse_alias_share_override,
    };

    fn figs(budget_gb: u64, used_mb: u64) -> Figures {
        let budget = budget_gb << 30;
        Figures {
            budget,
            system: budget,
            used: used_mb << 20,
        }
    }

    #[test]
    fn alias_share_override_accepts_switch_words_and_whitespace() {
        for on in ["1", "true", "TRUE", "on", " yes ", " 1 "] {
            assert_eq!(
                parse_alias_share_override(Some(OsStr::new(on))),
                Some(true),
                "{on:?}"
            );
        }
        for off in ["0", "false", "FALSE", "off", " no ", " 0 "] {
            assert_eq!(
                parse_alias_share_override(Some(OsStr::new(off))),
                Some(false),
                "{off:?}"
            );
        }
        for auto in [None, Some(""), Some("   "), Some("auto"), Some("maybe")] {
            assert_eq!(
                parse_alias_share_override(auto.map(OsStr::new)),
                None,
                "{auto:?}"
            );
        }
    }

    #[test]
    fn governor_stages_have_distinct_texture_caps() {
        use super::stage_max_tex_dim;
        let caps: Vec<u32> = (0..=4).map(stage_max_tex_dim).collect();
        assert_eq!(caps, vec![0, 2048, 1024, 512, 256]);
    }

    #[test]
    fn auto_drop_flag_defaults_on_and_respects_disable_values() {
        assert!(auto_flag_on(None));
        assert!(auto_flag_on(Some(OsStr::new(""))));
        assert!(auto_flag_on(Some(OsStr::new("1"))));
        assert!(auto_flag_on(Some(OsStr::new("on"))));
        for off in ["0", "off", "OFF", "false", "FALSE", "no", "NO", " 0 "] {
            assert!(
                !auto_flag_on(Some(OsStr::new(off))),
                "{off:?} should disable auto texture drop"
            );
        }
    }

    #[test]
    fn auto_drop_leaves_high_vram_cards_untouched() {
        let mut s = AutoDrop::default();
        let t0 = Instant::now();
        let f = figs(12, 13_000);
        for i in 0..10u64 {
            let t = t0 + AUTO_CHECK_EVERY * (i as u32 + 1);
            assert_eq!(s.step(t, f, 12 << 30, 50), None);
        }
        assert_eq!(s.level, 0);
        assert_eq!(auto_drop_floor(8 << 30), 0);
        assert_eq!(auto_drop_floor(6 << 30), 1);
    }

    #[test]
    fn auto_drop_escalates_on_refusals_and_respects_cooldown() {
        let mut s = AutoDrop::default();
        let t0 = Instant::now();
        // Near target (`used > target - budget/16`): immediate escalation on threshold.
        let tight = figs(7, 6_600);
        // 31 refusals (threshold - 1) must NOT escalate.
        assert_eq!(s.step(t0, tight, 8 << 30, AUTO_REFUSAL_THRESHOLD - 1), None);
        assert_eq!(s.level, 0);
        // 32 refusals (exact threshold) escalates 0 -> 1.
        let t1 = t0 + AUTO_CHECK_EVERY;
        assert_eq!(
            s.step(t1, tight, 8 << 30, AUTO_REFUSAL_THRESHOLD),
            Some((1, "stream pool budget refusals"))
        );
        // Immediate next window within cooldown does not jump straight to 2.
        let f = figs(7, 5_000);
        assert_eq!(s.step(t1 + AUTO_CHECK_EVERY, f, 8 << 30, 100), None);
        assert_eq!(s.level, 1);
        // After cooldown expires, refusals alone while well under WDDM budget do not
        // degrade textures to blurry level 2; escalation 1 -> 2 requires real VRAM pressure.
        let t2 = t1 + AUTO_ESCALATE_COOLDOWN;
        assert_eq!(s.step(t2, f, 8 << 30, AUTO_REFUSAL_THRESHOLD), None);
        assert_eq!(s.level, 1);
        let over_budget = figs(7, 7_300);
        let t2b = t2 + AUTO_CHECK_EVERY;
        assert_eq!(
            s.step(t2b, over_budget, 8 << 30, AUTO_REFUSAL_THRESHOLD - 1),
            None
        );
        assert_eq!(s.level, 1);
        let t3 = t2b + AUTO_CHECK_EVERY;
        assert_eq!(
            s.step(t3, over_budget, 8 << 30, AUTO_REFUSAL_THRESHOLD),
            Some((2, "stream pool budget refusals"))
        );
        // Capped at 2.
        assert_eq!(
            s.step(t3 + AUTO_ESCALATE_COOLDOWN, over_budget, 8 << 30, 100),
            None
        );
        assert_eq!(s.level, 2);

        // Two-level recovery: 2 -> 1 -> 0 across two consecutive calm periods.
        let calm = figs(7, 5_000);
        let mut t = t3 + AUTO_ESCALATE_COOLDOWN;
        for expected in [1u32, 0u32] {
            for _ in 0..(AUTO_CALM_WINDOWS - 1) {
                t += AUTO_CHECK_EVERY;
                assert_eq!(s.step(t, calm, 8 << 30, 0), None);
            }
            t += AUTO_CHECK_EVERY;
            assert_eq!(
                s.step(t, calm, 8 << 30, 0),
                Some((expected, "sustained VRAM headroom"))
            );
            assert_eq!(s.level, expected);
        }
    }

    #[test]
    fn auto_drop_ignores_transient_refusal_burst_with_ample_vram_headroom() {
        let mut s = AutoDrop::default();
        let mut t = Instant::now();
        // 8 GB card, budget 7 GiB (target 6944 MiB, calm ceiling 6496 MiB), used 5000 MiB.
        let roomy = figs(7, 5_000);
        // A 1-2 window transient load-in refusal burst must NOT drop textures while
        // ample VRAM headroom remains and elastic streaming is expanding.
        for _ in 0..(AUTO_OVER_WINDOWS - 1) {
            assert_eq!(s.step(t, roomy, 8 << 30, AUTO_REFUSAL_THRESHOLD * 2), None);
            t += AUTO_CHECK_EVERY;
        }
        assert_eq!(s.level, 0);
        // Quiet window resets the streak.
        assert_eq!(s.step(t, roomy, 8 << 30, 0), None);
        t += AUTO_CHECK_EVERY;
        // Persistent starvation (`AUTO_OVER_WINDOWS` consecutive refusal windows)
        // still escalates 0 -> 1 even with VRAM headroom.
        for _ in 0..(AUTO_OVER_WINDOWS - 1) {
            assert_eq!(s.step(t, roomy, 8 << 30, AUTO_REFUSAL_THRESHOLD), None);
            t += AUTO_CHECK_EVERY;
        }
        assert_eq!(
            s.step(t, roomy, 8 << 30, AUTO_REFUSAL_THRESHOLD),
            Some((1, "stream pool budget refusals"))
        );
    }

    #[test]
    fn auto_drop_escalates_on_sustained_pressure_and_relaxes_with_hysteresis() {
        let mut s = AutoDrop::default();
        let mut t = Instant::now();
        // 8 GB card, budget 7 GiB (7168 MiB), target = 7168 - 224 = 6944 MiB.
        let over = figs(7, 7_000);
        for _ in 0..(AUTO_OVER_WINDOWS - 1) {
            assert_eq!(s.step(t, over, 8 << 30, 0), None);
            t += AUTO_CHECK_EVERY;
        }
        assert_eq!(
            s.step(t, over, 8 << 30, 0),
            Some((1, "sustained VRAM usage above target"))
        );

        // Calm below target - 10% budget (6944 - 716 = 6228 MiB).
        let calm = figs(7, 5_500);
        for _ in 0..(AUTO_CALM_WINDOWS - 1) {
            t += AUTO_CHECK_EVERY;
            assert_eq!(s.step(t, calm, 8 << 30, 0), None);
        }
        t += AUTO_CHECK_EVERY;
        assert_eq!(
            s.step(t, calm, 8 << 30, 0),
            Some((0, "sustained VRAM headroom"))
        );
        assert_eq!(s.level, 0);
    }

    #[test]
    fn auto_drop_6gb_card_never_relaxes_below_baseline_floor() {
        let mut s = AutoDrop::default();
        let mut t = Instant::now();
        assert!(s.seed_floor(auto_drop_floor(6 << 30), t));
        assert_eq!(s.level, 1);
        let calm = figs(5, 2_000);
        for _ in 0..(AUTO_CALM_WINDOWS + 5) {
            t += AUTO_CHECK_EVERY + Duration::from_millis(1);
            assert_eq!(s.step(t, calm, 6 << 30, 0), None);
        }
        assert_eq!(s.level, 1);
    }

    #[test]
    fn large_card_stays_inactive_on_healthy_dxgi_budget_but_activates_on_low_card_budget() {
        let mut s = AutoDrop::default();
        let mut t = Instant::now();

        // 16 GiB GPU with healthy 14 GiB DXGI process budget (e.g. even if the
        // user sets an explicit low `--stream-budget 4096` in `pager`, which
        // never alters `cardmem::Figures::budget`): AutoDrop must stay off
        // despite stream-pool refusals.
        let healthy = Figures {
            budget: 14 << 30,
            system: 14 << 30,
            used: 6 << 30,
        };
        for _ in 0..5 {
            assert_eq!(
                s.step(t, healthy, 16 << 30, AUTO_REFUSAL_THRESHOLD * 4),
                None
            );
            t += AUTO_ESCALATE_COOLDOWN;
        }
        assert_eq!(s.level, 0);

        // Same 16 GiB GPU under an explicit `--card-budget` of 7 GiB
        // (`Figures::budget = min(system, --card-budget)`): AutoDrop activates.
        let low_card_budget = Figures {
            budget: 7 << 30,
            system: 14 << 30,
            used: 7_000 << 20,
        };
        for _ in 0..(AUTO_OVER_WINDOWS - 1) {
            assert_eq!(s.step(t, low_card_budget, 16 << 30, 0), None);
            t += AUTO_CHECK_EVERY;
        }
        assert_eq!(
            s.step(t, low_card_budget, 16 << 30, 0),
            Some((1, "sustained VRAM usage above target"))
        );
        assert_eq!(s.level, 1);
    }

    #[test]
    fn auto_drop_ignores_single_wddm_dip_for_level_2_and_recovers_below_target() {
        let mut s = AutoDrop::default();
        let mut t = Instant::now();
        let mb = 1u64 << 20;
        // 8 GB card with --card-budget 6400 MiB (target = 6200 MiB), healthy OS
        // budget 6896 MiB, soft over-target usage 6334 MiB.
        let soft_over = Figures {
            budget: 6400 * mb,
            system: 6896 * mb,
            used: 6334 * mb,
        };
        for _ in 0..(AUTO_OVER_WINDOWS - 1) {
            assert_eq!(s.step(t, soft_over, 8 << 30, 0), None);
            t += AUTO_CHECK_EVERY;
        }
        assert_eq!(
            s.step(t, soft_over, 8 << 30, 0),
            Some((1, "sustained VRAM usage above target"))
        );

        // Sit past cooldown accumulating soft over_streak while still well under
        // OS budget (`system = 6896 MiB`).
        for _ in 0..5 {
            t += AUTO_CHECK_EVERY;
            assert_eq!(s.step(t, soft_over, 8 << 30, 0), None);
        }
        assert_eq!(s.level, 1);

        // A transient 1-window WDDM budget dip (`system = 6300 < used = 6334`)
        // must NOT piggyback on soft `over_streak` to jump 1 -> 2.
        let wddm_dip = Figures {
            budget: 6300 * mb,
            system: 6300 * mb,
            used: 6334 * mb,
        };
        t += AUTO_CHECK_EVERY;
        assert_eq!(s.step(t, wddm_dip, 8 << 30, 0), None);
        assert_eq!(s.level, 1);

        // Recovering back below `system` resets `over_os_streak`.
        t += AUTO_CHECK_EVERY;
        assert_eq!(s.step(t, soft_over, 8 << 30, 0), None);
        assert_eq!(s.level, 1);

        // Sustained OS budget overrun (AUTO_OVER_WINDOWS consecutive windows)
        // DOES escalate 1 -> 2.
        for _ in 0..(AUTO_OVER_WINDOWS - 1) {
            t += AUTO_CHECK_EVERY;
            assert_eq!(s.step(t, wddm_dip, 8 << 30, 0), None);
        }
        t += AUTO_CHECK_EVERY;
        assert_eq!(
            s.step(t, wddm_dip, 8 << 30, 0),
            Some((2, "sustained VRAM usage above OS budget"))
        );

        // Once VRAM returns under target (`6050 <= 6200`), Level 2 recovers back
        // to Level 1 even when above `target - budget/16` (5800) and with pager
        // refusals present; then stays at Level 1 instead of ping-ponging to 0.
        let normal = Figures {
            budget: 6400 * mb,
            system: 6896 * mb,
            used: 6050 * mb,
        };
        for _ in 0..(AUTO_CALM_WINDOWS - 1) {
            t += AUTO_CHECK_EVERY;
            assert_eq!(s.step(t, normal, 8 << 30, 5), None);
        }
        t += AUTO_CHECK_EVERY;
        assert_eq!(
            s.step(t, normal, 8 << 30, 5),
            Some((1, "sustained VRAM headroom"))
        );
        for _ in 0..(AUTO_CALM_WINDOWS + 2) {
            t += AUTO_CHECK_EVERY;
            assert_eq!(s.step(t, normal, 8 << 30, 5), None);
        }
        assert_eq!(s.level, 1);
    }
}

#[cfg(test)]
mod trim_tests {
    use super::{Figures, parse_trim_cap};

    const MB: u64 = 1 << 20;

    /// `--card-budget 8704` (target 8432, reserve 544) with the use 1.3 GB
    /// past the target, as in the long play run.
    fn over() -> Figures {
        Figures {
            budget: 8704 * MB,
            system: 10000 * MB,
            used: (8432 + 1300) * MB,
        }
    }

    #[test]
    fn over_the_target_the_capped_ask_is_at_most_the_reserve() {
        let f = over();
        assert_eq!(f.target(), 8432 * MB);
        assert_eq!(f.reserve(), 544 * MB);
        assert_eq!(f.trim_asked(true), 544 * MB);
        // The switch off: the old ask, the whole overshoot and the reserve.
        assert_eq!(f.trim_asked(false), (1300 + 544) * MB);
    }

    #[test]
    fn under_the_target_both_asks_are_the_same() {
        // Far under: nothing asked.
        let f = Figures {
            budget: 9216 * MB,
            system: 10000 * MB,
            used: 7000 * MB,
        };
        assert_eq!(f.trim_asked(true), 0);
        assert_eq!(f.trim_asked(false), 0);
        // Within the reserve of the target (the 1,000 s bench: 8,550 of 8,928).
        let f = Figures {
            budget: 9216 * MB,
            system: 10000 * MB,
            used: 8550 * MB,
        };
        assert_eq!(f.trim_asked(true), (8550 + 576 - 8928) * MB);
        assert_eq!(f.trim_asked(true), f.trim_asked(false));
        // At the target exactly: the reserve, either way.
        let f = Figures {
            budget: 9216 * MB,
            system: 10000 * MB,
            used: 8928 * MB,
        };
        assert_eq!(f.trim_asked(true), 576 * MB);
        assert_eq!(f.trim_asked(false), 576 * MB);
        // No overflow.
        let f = Figures {
            budget: 9216 * MB,
            system: u64::MAX,
            used: u64::MAX,
        };
        assert_eq!(f.trim_asked(true), 576 * MB);
        assert_eq!(f.trim_asked(false), u64::MAX - 8928 * MB);
    }

    #[test]
    fn the_switch_is_off_unless_turned_on() {
        assert!(!parse_trim_cap(None));
        assert!(!parse_trim_cap(Some("")));
        assert!(parse_trim_cap(Some("1")));
        assert!(parse_trim_cap(Some(" 1 ")));
        assert!(parse_trim_cap(Some("on")));
        assert!(parse_trim_cap(Some("true")));
        assert!(!parse_trim_cap(Some("0")));
        assert!(!parse_trim_cap(Some(" 0 ")));
        assert!(!parse_trim_cap(Some("off")));
        assert!(!parse_trim_cap(Some("false")));
    }
}

#[cfg(test)]
mod governor_tests {
    use std::time::Instant;

    use super::{
        DynamicGovernor, Figures, HARD_OVER_BUDGET_COOLDOWN, HARD_OVER_BUDGET_HOLD, RECOVERY_HOLD,
        SOFT_OVER_TARGET_HOLD, stage_max_tex_dim,
    };

    fn figs(budget: u64, used: u64) -> Figures {
        Figures {
            budget,
            system: budget,
            used,
        }
    }

    #[test]
    fn stage_policy_maps_all_stages() {
        assert_eq!(stage_max_tex_dim(0), 0);
        assert_eq!(stage_max_tex_dim(1), 2048);
        assert_eq!(stage_max_tex_dim(2), 1024);
        assert_eq!(stage_max_tex_dim(3), 512);
        assert_eq!(stage_max_tex_dim(4), 256);
        assert_eq!(stage_max_tex_dim(9), 256);
    }

    #[test]
    fn governor_steps_up_over_budget_sustained_and_respects_cooldown() {
        let mut gov = DynamicGovernor::new();
        let t0 = Instant::now();
        let over = figs(8 << 30, (8 << 30) + (1 << 20));
        // First sighting starts the hold clock; nothing yet.
        assert_eq!(gov.step(over, t0), None);
        assert_eq!(gov.step(over, t0 + HARD_OVER_BUDGET_HOLD / 2), None);
        // Hold elapsed: stage 1.
        let t1 = t0 + HARD_OVER_BUDGET_HOLD;
        assert_eq!(gov.step(over, t1), Some((0, 1, "over DXGI budget")));
        // Again over budget right away: cooldown (and a fresh hold) block it.
        assert_eq!(gov.step(over, t1), None);
        let t2 = t1 + HARD_OVER_BUDGET_HOLD + HARD_OVER_BUDGET_COOLDOWN;
        assert_eq!(gov.step(over, t2), Some((1, 2, "over DXGI budget")));
    }

    #[test]
    fn governor_steps_up_on_sustained_soft_over_target_and_caps_at_stage_1() {
        let mut gov = DynamicGovernor::new();
        let t0 = Instant::now();
        // used between target and budget (under real OS budget): may only step 0 -> 1 (2048 px),
        // never avalanche down to 1024 / 512 / 256 px blurry textures.
        let soft = figs(8 << 30, (8 << 30) - (1 << 20));
        assert!(soft.used > soft.target() && soft.used <= soft.budget);
        assert_eq!(gov.step(soft, t0), None);
        let t1 = t0 + SOFT_OVER_TARGET_HOLD;
        assert_eq!(
            gov.step(soft, t1),
            Some((0, 1, "sustained over VRAM target"))
        );
        // Sustained soft pressure past hold + cooldown stays capped at stage 1.
        assert_eq!(gov.step(soft, t1 + SOFT_OVER_TARGET_HOLD * 4), None);
        assert_eq!(gov.stage, 1);
    }

    #[test]
    fn governor_reserves_stages_3_and_4_for_real_os_budget_overrun() {
        let mut gov = DynamicGovernor::new();
        let t0 = Instant::now();
        // Local --card-budget 6400 MB below OS DXGI budget 6880 MB.
        let over_local = Figures {
            budget: 6400 << 20,
            system: 6880 << 20,
            used: 6500 << 20,
        };
        assert_eq!(gov.step(over_local, t0), None);
        let t1 = t0 + HARD_OVER_BUDGET_HOLD;
        assert_eq!(gov.step(over_local, t1), Some((0, 1, "over card budget")));
        let t2 = t1 + HARD_OVER_BUDGET_COOLDOWN;
        assert_eq!(gov.step(over_local, t2), None);
        let t3 = t2 + HARD_OVER_BUDGET_HOLD;
        assert_eq!(gov.step(over_local, t3), Some((1, 2, "over card budget")));
        // Still under OS system budget -> never drops to 512/256 px.
        assert_eq!(
            gov.step(over_local, t3 + HARD_OVER_BUDGET_COOLDOWN * 3),
            None
        );
        assert_eq!(gov.stage, 2);

        // Real OS DXGI budget overrun allows stages 3 and 4.
        let over_os = Figures {
            budget: 6400 << 20,
            system: 6880 << 20,
            used: 7000 << 20,
        };
        let t4 = t3 + HARD_OVER_BUDGET_COOLDOWN * 4;
        assert_eq!(gov.step(over_os, t4), None);
        assert_eq!(
            gov.step(over_os, t4 + HARD_OVER_BUDGET_HOLD),
            Some((2, 3, "over DXGI budget"))
        );
    }

    #[test]
    fn governor_recovers_after_sustained_headroom() {
        let mut gov = DynamicGovernor::new();
        let t0 = Instant::now();
        // Stage >= 2 recovers back toward 1 as soon as VRAM is at or under target
        // (even without the 1/16 stage-1->0 margin).
        let under_target = figs(6400 << 20, 6100 << 20);
        assert!(under_target.used <= under_target.target());
        gov.stage = 3;
        assert_eq!(gov.step(under_target, t0), None);
        let t1 = t0 + RECOVERY_HOLD;
        assert_eq!(
            gov.step(under_target, t1),
            Some((3, 2, "VRAM headroom recovered"))
        );
        // Stage 1 -> 0 requires the reachable 1/16 margin (400 MiB on 6400 MiB -> <= 6000 MiB).
        gov.stage = 1;
        assert_eq!(gov.step(under_target, t1 + RECOVERY_HOLD * 2), None);
        let calm = figs(6400 << 20, 5950 << 20);
        let t2 = t1 + RECOVERY_HOLD * 3;
        assert_eq!(gov.step(calm, t2), None);
        assert_eq!(
            gov.step(calm, t2 + RECOVERY_HOLD),
            Some((1, 0, "VRAM headroom recovered"))
        );
        // Healthy figures at stage 0: nothing to recover, no step.
        assert_eq!(gov.step(calm, t2 + RECOVERY_HOLD * 4), None);
    }

    #[test]
    fn governor_caps_at_max_stage_and_ignores_zero_budget() {
        let mut gov = DynamicGovernor::new();
        gov.stage = 4;
        let t0 = Instant::now();
        let over = figs(8 << 30, (8 << 30) + (1 << 20));
        assert_eq!(gov.step(over, t0), None);
        assert_eq!(gov.step(over, t0 + HARD_OVER_BUDGET_HOLD * 4), None);
        assert_eq!(gov.stage, 4);
        assert_eq!(gov.step(figs(0, 0), t0), None);
    }

    #[test]
    fn governor_stages_3_and_4_recover_to_stage_2_once_back_under_os_budget() {
        let mut gov = DynamicGovernor::new();
        gov.stage = 4;
        let t0 = Instant::now();
        // Long-session state: VRAM (6712 MiB) is back under OS DXGI budget (6830 MiB)
        // even though still above local --card-budget (6400 MiB). Stages 4 -> 3 -> 2
        // must recover cleanly back to Stage 2 (1024 px) and then hold at Stage 2.
        let back_under_os = Figures {
            budget: 6400 << 20,
            system: 6830 << 20,
            used: 6712 << 20,
        };
        assert_eq!(gov.step(back_under_os, t0), None);
        let t1 = t0 + RECOVERY_HOLD;
        assert_eq!(
            gov.step(back_under_os, t1),
            Some((4, 3, "VRAM headroom recovered"))
        );
        let t2 = t1 + super::RECOVERY_COOLDOWN;
        assert_eq!(gov.step(back_under_os, t2), None);
        let t3 = t2 + RECOVERY_HOLD;
        assert_eq!(
            gov.step(back_under_os, t3),
            Some((3, 2, "VRAM headroom recovered"))
        );
        // Now at Stage 2 (hard_cap for over-local-budget): holds at 2 without dropping to 1.
        assert_eq!(gov.step(back_under_os, t3 + RECOVERY_HOLD * 4), None);
        assert_eq!(gov.stage, 2);
    }
}
