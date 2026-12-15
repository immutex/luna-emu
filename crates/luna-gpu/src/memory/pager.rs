//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and
//! maps pool pages under them with page-mapping calls on its own copy
//! queue. Here the windows are one
//! arena of ordinary title memory, write-watched like any plain reservation
//! (`crate::watch`), and nothing is mapped or unmapped in it: the
//! front end replaces the pager's entry points whole (`apps/larp`
//! `hooks::stream_pager`) and they call this module. `xmem_pager_init`
//! publishes the arena as both windows, so every address the title derives
//! from them (window B to A and back) is the arena address itself; the
//! title's own windows stay reserved and idle.
//!
//! **The arena.** A reservation of the window's size in the title's own
//! window's address range, made by the runtime as the title's plain
//! reservations are (`luna_hle` xmem `XMemVirtualAlloc`, registered in
//! `crate::regions`). Its pages are committed where the title's pager
//! mapped pool pages and decommitted where it unmapped them: a block's
//! first pages, as many as its chunk's size rounded to 64 KiB (the title
//! maps no more of a block), and a small page, at the hand-out; all of them
//! when the block or the emptied small page goes back to the free ones
//! (one a storage read still writes: when it leaves its rest). So what the
//! process has committed of the arena is what is handed out, and a title
//! or layer access to memory given back faults as it would on the console
//! once the unmap ran, where it read whatever the next owner wrote. The
//! layer's own reads of title memory at an address it holds from before a
//! release go through the kernel and fail there (`crate::safecopy`). Two
//! of its accesses come after the recording. The rectangle expansion
//! (`crate::draw`) reads its vertices at the submission: a streamed
//! buffer's only where a pipeline got no rectangle stage and its vertex
//! buffer is a piece (the pieces' line counts those reads). It reads a
//! piece's system copy with a copy that fails instead of faulting
//! (`crate::safecopy` `copy_known`): a page decommitted by then leaves the
//! rectangles zeroed and not drawn (counted in the pieces' line), and one
//! handed out again holds the next owner's bytes, as on the console. A
//! read-back's rows (`crate::host` `read_backs`) are written to the
//! address of the title's buffer object, which for a streamed buffer is
//! its piece's and no memory at all (`crate::pieces`).
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over the arena's pages ([`Buddy`]); the lowest free address
//!   that fits is taken.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! the title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block adds
//! its chunk's size rounded to 64 KiB at the map's success, a new small
//! page adds 64 KiB, a small page emptied takes it back. A map whose
//! estimate does not fit under `g_mem_stream_pool_budget` is refused and
//! sets `g_mem_stream_starved`; a new small page is refused when the
//! counter stands at the budget. The peak is kept. This module keeps its
//! own count from what it holds, for the frame line beside the title's.
//!
//! **The GPU side.** Nothing of the arena is on the card: a buffer whose
//! memory lies in it has a piece of the layer's buffers (`crate::pieces`),
//! made from its bytes there and released when the memory comes back here
//! (a block, a small page's slots), and the ray-tracing structures named
//! in that memory end with it (`crate::rt::released`). Mip levels hold no
//! range of the arena: they are held under handles (`crate::mips`). A
//! loaded texture's bytes come with its chunk and go to the card under a
//! handle at the place; the pages that hold nothing else stay handed out
//! and committed, their content given up (`crate::streamed::placed`). Where
//! the title's pager would have unmapped pages of window B, the texture
//! events hear it (`crate::texevents::unmapped`).
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! Here a block or an emptied small page that a read the layer serves still
//! writes ([`install`]'s question, answered by the storage queue) rests
//! until it does not, and is looked at again before the next block is taken.
//! The title's count leaves at the release, as the title's does.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused and said
//! loudly ([`breach`]).

use luna_core::LockOrPoison as _;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_mem_stream_category_budgets`: [`CATEGORIES`] budgets of eight
    /// bytes each.
    pub categories: usize,
}

/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// The pool budget the launch asked for, in bytes; 0 for the title's own
/// ([`install`], [`lower_budget`]).
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Whether a storage read the layer serves, not finished, writes `[at, at +
/// len)` (`luna_hle` dstorage `destination_in_flight`).
static IN_FLIGHT: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();
/// The arena's start and length, from [`open`].
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The length of the reservation [`open`] was given, which the title is told as its windows'
/// size (the arena is its whole 64 KiB pages).
static RESERVED: AtomicUsize = AtomicUsize::new(0);

/// Whether any of `[at, at + len)` lies in the address range of streamed memory: the
/// reservation published as the pager's windows, `[base, base + its size)` as the title tests
/// an address against them (false before [`open`]). No buffer of `crate::rt` that holds
/// ray-tracing structures has a card range that meets it, so a structure's card address is
/// never a prebuilt structure's title address, nor an address the title would rebase as one
/// of its windows'.
pub(crate) fn meets_window(at: u64, len: u64) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed) as u64, RESERVED.load(Relaxed) as u64);
    size != 0 && at < base + size && base < at.saturating_add(len.max(1))
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed), ARENA[1].load(Relaxed));
    size != 0 && at >= base && at.checked_add(len).is_some_and(|end| end <= base + size)
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `in_flight` whether a storage read
/// still writes a range, `budget` the pool budget the launch asked for in
/// place of the title's ([`lower_budget`]). Call before the title runs.
pub fn install(title: Title, in_flight: fn(usize, usize) -> bool, budget: Option<u64>) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
    ASKED.store(budget.unwrap_or(0), Relaxed);
}

/// Minimum automatic stream budget on low-VRAM cards (1 GiB, always clamped
/// to at most half of the effective `min(process_budget, physical)` limit) so
/// a transient background app at launch cannot crush the stream pool below
/// what models need to spawn without ever exceeding 50% of the active DXGI
/// process budget.
const AUTO_STREAM_FLOOR: u64 = 1 << 30;
/// Automatic stream-pool share of `min(process_budget, physical)` on 7–10 GiB
/// cards (8 GB class) and < 7 GiB cards (6 GB class).
///
/// With smaller D3D12MA texture blocks (16/32 MiB), 64 MiB card heaps, 250 ms
/// pressure sparse-chunk reclaim, and automatic low-VRAM texture detail scaling
/// (`LARP_AUTO_TEXTURE_DROP`), the older 1/3 formula (2396 MiB on an 8 GB GPU)
/// left ~1.9 GiB of VRAM unused while generating >100M stream-pool refusals in
/// 2 minutes and dropping ~30% of world draw calls. 46% (~3300 MiB on 8 GB)
/// eliminates those refusals while keeping total VRAM well below target.
const AUTO_STREAM_PCT_8GB: u64 = 46;
const AUTO_STREAM_PCT_6GB: u64 = 38;

/// The pool budget to lower the title's to: the launch's own where it asked
/// for one, else — on a card whose dedicated memory is under 10 GiB —
/// [`AUTO_STREAM_PCT_8GB`]% (7–10 GiB cards) or [`AUTO_STREAM_PCT_6GB`]%
/// (< 7 GiB cards) of `limit = min(process_budget, physical)` (falling back to
/// `physical` only when `process_budget` is `None`, never when DXGI genuinely
/// reports `Some(0)`), keeping at least [`AUTO_STREAM_FLOOR`] clamped to
/// `limit / 2`, else none (the title's stands). The classification is by
/// the adapter's physical memory, not the process budget (which moves with
/// other processes and `--card-budget`): a large card under pressure is not a
/// small card. [`lower_budget`] still only ever lowers.
fn auto_stream_budget(asked: u64, process_budget: Option<u64>, physical: u64) -> u64 {
    if asked != 0 {
        return asked;
    }
    if physical == 0 || physical >= (10 << 30) {
        return 0;
    }
    let pct = if physical < (7 << 30) {
        AUTO_STREAM_PCT_6GB
    } else {
        AUTO_STREAM_PCT_8GB
    };
    let limit = match process_budget {
        Some(budget) => budget.min(physical),
        None => physical,
    };
    let target = (limit * pct) / 100;
    let floor = AUTO_STREAM_FLOOR.min(limit / 2);
    target.max(floor) & !0xFFFF
}

/// Maximum allocation size eligible for the small-allocation budget reserve
/// (`256 KiB`: covers 64 KiB small pages, UI/map tiles, and 213 KiB phone
/// gallery thumbnails while keeping large world textures/geometry strictly
/// bounded by `g_mem_stream_pool_budget`).
const SMALL_RESERVE_MAX_ALLOC: u64 = 256 << 10;
/// Protected headroom above a lowered `g_mem_stream_pool_budget` reserved
/// exclusively for small allocations (`<= SMALL_RESERVE_MAX_ALLOC`), clamped
/// to [`NATIVE_BUDGET`].
const SMALL_RESERVE_BYTES: u64 = 128 << 20;
/// The title's native `g_mem_stream_pool_budget` before [`lower_budget`]
/// lowered it (`0` if never lowered).
static NATIVE_BUDGET: AtomicU64 = AtomicU64::new(0);

/// Hand-outs freed since the last park check ([`park_for_free`]): a
/// refused map's caller (the title's streaming thread) waits here, locks
/// dropped, for a free instead of being refused at once and retrying in a
/// storm (tens of thousands of refusals a minute at a full pool).
static FREE_SIGNAL: (Mutex<u64>, std::sync::Condvar) = (Mutex::new(0), std::sync::Condvar::new());
/// How many times a refused hand-out parks for a free before it is
/// refused (each park at most a millisecond, woken at once by a free).
const PARK_TRIES: u32 = 6;

/// Tells parked hand-outs memory was given back.
fn note_freed() {
    let mut generation = FREE_SIGNAL.0.lock_or_poison();
    *generation = generation.wrapping_add(1);
    FREE_SIGNAL.1.notify_all();
}

/// Parks the calling (streaming) thread until a hand-out is given back
/// or a millisecond passes. Called with no pager lock held.
fn park_for_free() {
    let _generation = FREE_SIGNAL.0.lock_or_poison();
    let _ = FREE_SIGNAL
        .1
        .wait_timeout(_generation, std::time::Duration::from_millis(1));
}

/// The elastic pool budget ([`elastic_tick`]): the budget as lowered, the
/// most it may rise to, the budget refusals seen at the last tick, and the
/// consecutive calm ticks since the last refusal.
static ELASTIC_BASE: AtomicU64 = AtomicU64::new(0);
static ELASTIC_MOST: AtomicU64 = AtomicU64::new(0);
static ELASTIC_SEEN: AtomicU64 = AtomicU64::new(0);
static ELASTIC_CALM_FRAMES: AtomicU64 = AtomicU64::new(0);
/// Budget refusals in all ([`refuse`]).
static REFUSED_FOR_BUDGET: AtomicU64 = AtomicU64::new(0);
/// Whether the starved warning was said ([`alloc_map`]).
static STARVED_SAID: AtomicBool = AtomicBool::new(false);

/// One frame's step of the elastic budget, and the calm ticks (about ten
/// seconds at 30 fps) after which it falls back.
const ELASTIC_STEP: u64 = 32 << 20;
const ELASTIC_CALM: u64 = 300;

/// Computes the native ceiling stored for the small-allocation reserve:
/// enabled only for an explicit `--stream-budget` (`BUDGET_ASKED`) when DXGI
/// adapter budget telemetry (`process_budget > 0`) is available; automatic
/// low-VRAM budgets (`BUDGET_AUTO`) and unknown process budgets fail closed
/// (`0`, no reserve).
#[inline]
fn small_reserve_native_ceiling(from: u8, own: u64, process_budget: u64) -> u64 {
    if from == BUDGET_ASKED && process_budget > 0 {
        own
    } else {
        0
    }
}

/// Returns the effective pool budget ceiling for a hand-out of `bytes`:
/// large allocations always respect `budget`, while small allocations
/// (`<= SMALL_RESERVE_MAX_ALLOC`) may draw from up to [`SMALL_RESERVE_BYTES`]
/// above a lowered `budget` (never exceeding `native_budget`) so UI/map/phone
/// gallery thumbnails are not starved when large world streams fill `budget`.
#[inline]
fn budget_limit_for(bytes: u64, budget: u64, native_budget: u64) -> u64 {
    if bytes <= SMALL_RESERVE_MAX_ALLOC && native_budget > budget {
        budget
            .saturating_add(SMALL_RESERVE_BYTES)
            .min(native_budget)
    } else {
        budget
    }
}

/// Returns whether a hand-out of `alloc_bytes` (charging `charge_bytes` against
/// `used`) fits under the effective pool ceiling (`budget_limit_for`). Used by
/// both `State::slots` (passing `asked` as `alloc_bytes` and `PAGE` as
/// `charge_bytes`) and `map` (passing `total` for both).
#[inline]
fn allows_handout(
    used: u64,
    alloc_bytes: u64,
    charge_bytes: u64,
    budget: u64,
    native_budget: u64,
) -> bool {
    let limit = budget_limit_for(alloc_bytes, budget, native_budget);
    used.saturating_add(charge_bytes) <= limit
}

/// Where the title's pool budget came from: [`BUDGET_TITLES`] until
/// [`lower_budget`] lowers it.
static BUDGET_FROM: AtomicU8 = AtomicU8::new(BUDGET_TITLES);
const BUDGET_TITLES: u8 = 0;
const BUDGET_ASKED: u8 = 1;
const BUDGET_AUTO: u8 = 2;

/// [`BUDGET_FROM`] in words, for the refusal line.
fn budget_from(from: u8) -> &'static str {
    match from {
        BUDGET_ASKED => "asked for at launch",
        BUDGET_AUTO => "automatic for this card's memory",
        _ => "the title's own",
    }
}

/// Scales the title's `CATEGORIES` budgets when lowering the pool from
/// `own_pool` to `new_pool`, protecting the non-texture categories
/// (`1..CATEGORIES`: vehicles, buildings, geometry, animations, map) at
/// at least 85% of their title budgets while guaranteeing category 0
/// (textures) at least 45% of the uniformly-scaled total, staying within
/// that total:
/// under a uniform cut the small categories would lose the most in relative
/// terms, and the title's fit would then thin them first. 64 KiB aligned,
/// never above the title's own.
fn scale_category_budgets(
    own_pool: u64,
    new_pool: u64,
    own_cats: [u64; CATEGORIES],
) -> [u64; CATEGORIES] {
    if new_pool >= own_pool || own_pool == 0 {
        return own_cats;
    }
    let mut uniform = [0u64; CATEGORIES];
    for (dst, &src) in uniform.iter_mut().zip(&own_cats) {
        *dst = ((u128::from(src) * u128::from(new_pool) / u128::from(own_pool)) as u64) & !0xFFFF;
    }
    let total_target: u64 = uniform.iter().copied().sum();

    let mut desired = [0u64; CATEGORIES];
    for i in 1..CATEGORIES {
        let floor = ((u128::from(own_cats[i]) * 85 / 100) as u64) & !0xFFFF;
        desired[i] = uniform[i].max(floor).min(own_cats[i] & !0xFFFF);
    }
    let non_tex_sum: u64 = desired[1..].iter().copied().sum();
    let non_tex_cap = ((u128::from(total_target) * 55 / 100) as u64) & !0xFFFF;

    let mut out = [0u64; CATEGORIES];
    if non_tex_sum > non_tex_cap && non_tex_sum > 0 {
        for i in 1..CATEGORIES {
            out[i] = (((u128::from(desired[i]) * u128::from(non_tex_cap)) / u128::from(non_tex_sum))
                as u64)
                & !0xFFFF;
        }
    } else {
        out[1..].copy_from_slice(&desired[1..]);
    }

    let final_non_tex_sum: u64 = out[1..].iter().copied().sum();
    out[0] = total_target
        .saturating_sub(final_non_tex_sum)
        .min(own_cats[0])
        & !0xFFFF;
    out
}

/// The budget the launch asked for (`larp run --stream-budget`) takes
/// the place of the title's, with the category budgets lowered in its
/// ratio. Where the launch asked for none and the adapter's dedicated
/// memory is under 10 GiB, a third of the smaller of that and the
/// process's card budget is asked for instead ([`auto_stream_budget`]).
///
/// The title's budgets are constants its graphics init sets by the console
/// it sees (`xmem_set_stream_budgets`: the pool's and one for each
/// category), sized for a console's memory; it asks the system nothing.
/// The card's memory the layer takes for streamed textures and buffers
/// follows what the title streams, so a card with less memory than the
/// console needs the title to stream less, and the budgets are the title's
/// own means for that: its fit lowers the level caps of the lowest
/// priority owners of a category that is over its budget, and a hand-out
/// past the pool's is refused. Lowering the pool's alone would refuse
/// loads without telling the fit what to thin, hence the categories.
///
/// Called from [`open`]: the title's init calls the pager's init right
/// after it has set the budgets and has read the pool's for nothing but
/// that call's arguments, and no hand-out comes before it. A budget is a
/// multiple of 64 KiB, as the title counts its use (a small page is
/// refused where the use equals the budget). Only lower: one at or above
/// the title's leaves the title's.
fn lower_budget() {
    let asked = ASKED.load(Relaxed) & !0xFFFF;
    let from = if asked != 0 {
        BUDGET_ASKED
    } else {
        BUDGET_AUTO
    };
    let source = if asked != 0 {
        "--stream-budget"
    } else {
        "auto for this card's memory"
    };
    let physical = crate::host::host().map_or(0, |h| h.adapter_memory());
    crate::cardmem::init_low_vram_texture_drop(physical);
    let process = crate::cardmem::figures().map(|f| f.budget);
    let asked = auto_stream_budget(asked, process, physical);
    if asked == 0 {
        return;
    }
    let t = title();
    // SAFETY: the title's pool budget, eight bytes in its mapped image.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if own == 0 || asked >= own {
        tracing::warn!(
            asked_mb = asked >> 20,
            title_mb = own >> 20,
            "streamed memory: the budget asked for ({}) is not below the title's, which stays",
            source
        );
        return;
    }
    let mut own_cats = [0u64; CATEGORIES];
    for (i, c) in own_cats.iter_mut().enumerate() {
        // SAFETY: the title's ten budgets, eight bytes each, in its mapped
        // image; its init thread is in the pager's init and nothing reads
        // them before a hand-out.
        *c = unsafe { ((t.categories + i * 8) as *const u64).read_volatile() };
    }
    let lowered = scale_category_budgets(own, asked, own_cats);
    let mut categories = [[0u64; 2]; CATEGORIES];
    for (i, c) in categories.iter_mut().enumerate() {
        c[0] = own_cats[i];
        c[1] = lowered[i];
        let at = (t.categories + i * 8) as *mut u64;
        // SAFETY: as above.
        unsafe { at.write_volatile(c[1]) };
    }
    // SAFETY: the title's pool budget, as above.
    unsafe { (t.budget as *mut u64).write_volatile(asked) };
    let reserve_ceiling = small_reserve_native_ceiling(from, own, process.unwrap_or(0));
    NATIVE_BUDGET.store(reserve_ceiling, Relaxed);
    BUDGET_FROM.store(from, Relaxed);
    // The elastic budget's bounds ([`elastic_tick`]): an automatic budget
    // may rise to the title's own (never past the arena); a launch-asked
    // one only to the automatic budget for this card, so an explicit low
    // `--stream-budget` cannot starve the pool far below what the card
    // holds while refusals say otherwise.
    ELASTIC_BASE.store(asked, Relaxed);
    let arena = (ARENA[1].load(Relaxed) as u64) & !0xFFFF;
    let most = if from == BUDGET_AUTO {
        own.min(arena).max(asked)
    } else {
        let auto = auto_stream_budget(0, process, physical);
        if auto > asked {
            auto.min(own.min(arena)).max(asked)
        } else {
            asked
        }
    };
    ELASTIC_MOST.store(most, Relaxed);
    let mb = |i: usize| {
        categories
            .iter()
            .map(|c| format!("{:.1}", c[i] as f64 / 1048576.0))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if reserve_ceiling > asked {
        let reserve_mb = budget_limit_for(SMALL_RESERVE_MAX_ALLOC, asked, reserve_ceiling)
            .saturating_sub(asked)
            >> 20;
        tracing::info!(
            "streamed memory: the title's pool budget lowered from {} MB to {} MB (+{} MB reserve for <=256 KiB \
             allocations, {}), its category budgets from {} MB to {} MB",
            own >> 20,
            asked >> 20,
            reserve_mb,
            source,
            mb(0),
            mb(1)
        );
    } else {
        tracing::info!(
            "streamed memory: the title's pool budget lowered from {} MB to {} MB ({}), its category budgets from {} MB to {} MB",
            own >> 20,
            asked >> 20,
            source,
            mb(0),
            mb(1)
        );
    }
}

/// The elastic budget's next value ([`elastic_tick`]): while refusals say
/// the pool is too small and the card stays at or under the target (and,
/// less the texture heaps' free space, with one step to spare), the budget
/// rises a step a frame toward [`ELASTIC_MOST`]; over the target (even if
/// refusals continue against the inflated cap), or calm for [`ELASTIC_CALM`]
/// ticks, it falls back a step a frame toward the lowered budget, never
/// under the pool's use rounded up to a step.
#[allow(clippy::too_many_arguments)]
fn elastic_next(
    budget: u64,
    base: u64,
    most: u64,
    used: u64,
    refused: u64,
    calm: u64,
    card: u64,
    room: u64,
    target: u64,
) -> u64 {
    if refused > 0
        && card <= target
        && card.saturating_sub(room) + ELASTIC_STEP <= target
        && budget < most
    {
        return (budget + ELASTIC_STEP).min(most);
    }
    if budget > base && ((refused == 0 && calm >= ELASTIC_CALM) || card > target) {
        // Never under the pool's use, rounded up to a step.
        let floor = base.max(used.div_ceil(ELASTIC_STEP) * ELASTIC_STEP);
        return budget.saturating_sub(ELASTIC_STEP).max(floor).min(budget);
    }
    budget
}

/// One frame's step of the elastic budget: the pool budget as lowered is
/// where a card with room goes while its streamed memory is refused for
/// size (tens of thousands of refusals a minute at a pinned pool, textures
/// never loading); the card's use, the texture heaps' free space less one
/// heap and the target ([`crate::cardmem`]) bound the rise, and calm
/// returns it. The new budget where it moved.
pub(crate) fn elastic_tick(card: u64, room: u64, target: u64) -> Option<u64> {
    let base = ELASTIC_BASE.load(Relaxed);
    if base == 0 || ARENA[1].load(Relaxed) == 0 {
        return None;
    }
    let total = REFUSED_FOR_BUDGET.load(Relaxed);
    let refused = total.saturating_sub(ELASTIC_SEEN.swap(total, Relaxed));
    let calm = if refused > 0 {
        ELASTIC_CALM_FRAMES.store(0, Relaxed);
        0
    } else {
        ELASTIC_CALM_FRAMES.fetch_add(1, Relaxed) + 1
    };
    let (used, budget) = title_use();
    let next = elastic_next(
        budget,
        base,
        ELASTIC_MOST.load(Relaxed),
        used,
        refused,
        calm,
        card,
        room,
        target,
    );
    if next == budget {
        return None;
    }
    let l = Locked::take();
    // SAFETY: the title's pool budget, eight bytes in its image, written
    // under its lock as its pager reads it.
    unsafe { (l.0.budget as *mut u64).write_volatile(next) };
    drop(l);
    Some(next)
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
pub fn open(base: usize, len: usize) {
    let pages = (len / PAGE) as u32;
    RESERVED.store(len, Relaxed);
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(pages as usize * PAGE, Relaxed);
    *state() = Some(State::new(base, pages));
    lower_budget();
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", pages as usize * PAGE),
        "streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both of the pager's \
         windows)"
    );
    // A structure buffer made before the range was known may meet it (counted).
    crate::rt::window_opened(base as u64, len as u64);
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE
        .get()
        .expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked(&'static Title);

impl Locked {
    fn take() -> Locked {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: as above.
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

impl Locked {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Its first pages that are committed: its chunk's.
    committed: u32,
}

/// A small page: whether it holds GPU chunks, and which of its 16 slots are
/// handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    used: u16,
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at.is_multiple_of(1 << k) && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        let (mut k, at) = (order..=MAX_ORDER)
            .filter_map(|k| Some((k, *self.free[k].first()?)))
            .min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them.
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

fn round64k(bytes: u64) -> u64 {
    bytes.wrapping_add(0xFFFF) & !0xFFFF
}

struct State {
    base: usize,
    pages: u32,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Blocks given back while a storage read still wrote them (first
    /// page, order and committed pages): free again once it does not
    /// ([`State::settle`]).
    resting: Vec<(u32, usize, u32)>,
    /// What is handed out, by the allocator's own count: blocks of chunks
    /// (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
    counted: u64,
}

/// Settles resting blocks in place, keeping the vector's allocation for later waits.
fn settle_resting(
    resting: &mut Vec<(u32, usize, u32)>,
    mut written: impl FnMut(u32, usize) -> bool,
    mut release: impl FnMut(u32, usize, u32),
) {
    let mut i = 0;
    while i < resting.len() {
        let (page, order, committed) = resting[i];
        if written(page, order) {
            i += 1;
        } else {
            // Resting ranges are independent; their order does not affect release.
            resting.swap_remove(i);
            release(page, order, committed);
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock_or_poison()
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        State {
            base,
            pages,
            buddy: Buddy::new(pages),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting: Vec::new(),
            counted: 0,
        }
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = (off / PAGE) as u32;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes the block of 2^`order` pages at
    /// `page`. Asks the scheduler's destination index with the allocator's
    /// lock held: counted, with its time.
    fn written(&self, page: u32, order: usize) -> bool {
        Self::written_at(self.base, page, order)
    }

    fn written_at(base: usize, page: u32, order: usize) -> bool {
        let Some(f) = IN_FLIGHT.get() else {
            return false;
        };
        let started = std::time::Instant::now();
        let written = f(base + page as usize * PAGE, PAGE << order);
        add(IN_FLIGHT_ASKS, 1);
        add(IN_FLIGHT_NS, started.elapsed().as_nanos() as u64);
        written
    }

    /// [`Self::written_at`] without its own clock read: a settle pass asks
    /// for many blocks under the allocator lock and times the pass once
    /// ([`State::settle`]).
    fn written_at_plain(base: usize, page: u32, order: usize) -> bool {
        IN_FLIGHT
            .get()
            .is_some_and(|f| f(base + page as usize * PAGE, PAGE << order))
    }

    /// A block nothing holds any more, its first `committed` pages
    /// committed, goes back to the free ones and its pages to the system,
    /// unless a storage read still writes it: then it rests as it is.
    fn give(&mut self, page: u32, order: usize, committed: u32) {
        if self.written(page, order) {
            self.resting.push((page, order, committed));
            add(RESTED, 1);
        } else {
            self.decommit(page, committed);
            self.buddy.give(page, order);
            note_freed();
        }
    }

    /// The resting blocks whose reads are done go back to the free ones.
    /// Called only where a hand-out found no free block (a settle that
    /// frees nothing changes nothing): resting blocks accumulate exactly
    /// while flights are in the air, and asking the scheduler about each
    /// of them under the allocator lock on every hand-out serialized all
    /// streaming threads behind the scan during stalls.
    fn settle(&mut self) {
        if self.resting.is_empty() {
            return;
        }
        let base = self.base;
        let asks = self.resting.len() as u64;
        let before = self.resting.len();
        let started = std::time::Instant::now();
        let (resting, buddy) = (&mut self.resting, &mut self.buddy);
        settle_resting(
            resting,
            |page, order| Self::written_at_plain(base, page, order),
            |page, order, committed| {
                Self::decommit_at(base, page, committed);
                buddy.give(page, order);
            },
        );
        add(IN_FLIGHT_ASKS, asks);
        add(IN_FLIGHT_NS, started.elapsed().as_nanos() as u64);
        if self.resting.len() < before {
            note_freed();
        }
    }

    /// Commits `pages` pages from `page`, which a hand-out takes from the
    /// free ones (none of them committed); false if the host refused.
    fn commit(&self, page: u32, pages: u32) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let _zone = luna_tracy::zone_fine!("streamed: arena pages committed");
        let started = std::time::Instant::now();
        let (at, len) = (self.address(page), pages as usize * PAGE);
        // SAFETY: inside the arena's reservation, which is ours.
        let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if done.is_null() {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        true
    }

    /// The `pages` committed pages from `page`, of a block that goes back
    /// to the free ones, go back to the system. Refused (said): they stay
    /// committed and counted, a later hand-out's commit finds them so, and
    /// the count of committed bytes runs high by them from then on.
    fn decommit(&self, page: u32, pages: u32) {
        Self::decommit_at(self.base, page, pages);
    }

    fn decommit_at(base: usize, page: u32, pages: u32) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let _zone = luna_tracy::zone_fine!("streamed: arena pages decommitted");
        let started = std::time::Instant::now();
        let (at, len) = (base + page as usize * PAGE, pages as usize * PAGE);
        // SAFETY: pages of the arena's reservation that nothing is handed
        // out in and no storage read writes (`give`, `settle`).
        let done = unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) } != 0;
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return;
        }
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(len as u64, Relaxed);
    }

    /// A block that holds `bytes`, handed out as `kind`: it counts `bytes`
    /// (a multiple of 64 KiB).
    fn block(&mut self, bytes: u64, kind: Kind) -> Option<usize> {
        let order = order_for(bytes);
        // Settle only where no free block is to be had: settling frees
        // resting blocks a take may then find.
        let page = match self.buddy.take(order) {
            Some(page) => Some(page),
            None => {
                self.settle();
                self.buddy.take(order)
            }
        };
        let Some(page) = page else {
            refuse(REFUSED_ROOM, round64k(bytes));
            return None;
        };
        let committed = (round64k(bytes) / PAGE as u64) as u32;
        if !self.commit(page, committed) {
            self.buddy.give(page, order);
            refuse(REFUSED_ROOM, round64k(bytes));
            return None;
        }
        self.blocks.insert(
            page,
            Block {
                order: order as u8,
                kind,
                committed,
            },
        );
        self.counted += round64k(bytes);
        Some(self.address(page))
    }

    /// Gives back the block at `address` that was handed out as `kind` for
    /// `bytes`: its bytes counted, or None (said) if no such block is live.
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind, what: &str) -> Option<Block> {
        let page = self
            .page_of(address)
            .filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"
            ));
            return None;
        };
        if b.kind != kind || (PAGE << b.order) < round64k(bytes) as usize {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, {:#x} bytes); \
                 nothing is given back",
                b.kind,
                PAGE << b.order
            ));
            return None;
        }
        self.blocks.remove(&page);
        self.give(page, b.order as usize, b.committed);
        self.counted = self.counted.saturating_sub(round64k(bytes));
        // The buffers whose memory lies in it have their pieces released, and the
        // ray-tracing structures named in it end.
        crate::pieces::released(address, PAGE << b.order);
        crate::rt::released(address, PAGE << b.order);
        Some(b)
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let run = if s.used == u16::MAX {
            0
        } else {
            longest_free(s.used).1
        } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// The runs index rebuilt from the small pages themselves (a page
    /// indexed by its longest free run must have it; where the index and
    /// a page disagree, the page is the truth).
    fn rebuild_runs(&mut self) {
        for class in self.runs.iter_mut() {
            for set in class.iter_mut() {
                set.clear();
            }
        }
        let pages: Vec<(u32, Small)> = self.small.iter().map(|(&p, &s)| (p, s)).collect();
        for (page, s) in pages {
            self.index(page, s, true);
        }
    }

    /// `n` slots (1 to 16) in a small page of the class, from an existing
    /// page if one has them; a new page adds 64 KiB to the title's count,
    /// unless it stands at the budget.
    fn slots(&mut self, t: &Locked, n: u32, gpu: bool) -> Option<usize> {
        if n <= 15 {
            let mut found = (n as usize..=16)
                .filter_map(|run| self.runs[usize::from(gpu)][run].first().copied())
                .min();
            if found.is_some_and(|page| first_fit(self.small[&page].used, n).is_none()) {
                // The runs index disagrees with a small page (it is kept
                // by `set_small`): rebuild it from the pages themselves
                // and look again. Refusing beats panicking under the
                // allocator and title locks, which would poison both.
                self.rebuild_runs();
                found = (n as usize..=16)
                    .filter_map(|run| self.runs[usize::from(gpu)][run].first().copied())
                    .min();
            }
            if let Some(page) = found {
                let mut s = self.small[&page];
                let Some(slot) = first_fit(s.used, n) else {
                    refuse(REFUSED_ROOM, u64::from(n) * SLOT as u64);
                    return None;
                };
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                return Some(self.address(page) + slot as usize * SLOT);
            }
        }
        let asked = u64::from(n) * SLOT as u64;
        if !allows_handout(
            t.used(),
            asked,
            PAGE as u64,
            t.budget(),
            NATIVE_BUDGET.load(Relaxed),
        ) {
            refuse(REFUSED_BUDGET, asked);
            return None;
        }
        let page = match self.buddy.take(0) {
            Some(page) => Some(page),
            None => {
                self.settle();
                self.buddy.take(0)
            }
        };
        let Some(page) = page else {
            refuse(REFUSED_ROOM, asked);
            return None;
        };
        if !self.commit(page, 1) {
            self.buddy.give(page, 0);
            refuse(REFUSED_ROOM, asked);
            return None;
        }
        t.set_used(t.used() + PAGE as u64);
        self.counted += PAGE as u64;
        self.set_small(
            page,
            Small {
                gpu,
                used: ((1u32 << n) - 1) as u16,
            },
        );
        add(SMALL_PAGES, 1);
        Some(self.address(page))
    }

    /// Gives back `n` slots from `address` (the title's
    /// `xmem_pager_free_small`): a page handed out as a one-page block
    /// becomes a small page first, all of its slots handed out; a small page
    /// emptied goes back, and takes 64 KiB from the title's count.
    fn unslot(&mut self, t: &Locked, address: usize, n: u32, what: &str) {
        let Some(page) = self.page_of(address) else {
            breach(format_args!(
                "{what}: {address:#x} is outside the arena; nothing is given back"
            ));
            return;
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || !address.is_multiple_of(SLOT) {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return;
        }
        let mut s = match self.small.get(&page).copied() {
            Some(s) => s,
            None => match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    self.blocks.remove(&page);
                    // Its 64 KiB stay counted, as the small page's.
                    let s = Small {
                        gpu,
                        used: u16::MAX,
                    };
                    self.set_small(page, s);
                    add(MADE_SMALL, 1);
                    s
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return;
                }
            },
        };
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return;
        }
        s.used &= !mask;
        // The buffers whose memory lies in the slots have their pieces
        // released, and the ray-tracing structures named in them end.
        crate::pieces::released(address, (n as usize) << 12);
        crate::rt::released(address, (n as usize) << 12);
        if s.used != 0 {
            self.set_small(page, s);
            return;
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give(page, 0, 1);
        t.set_used(t.used().wrapping_sub(PAGE as u64));
        self.counted = self.counted.saturating_sub(PAGE as u64);
        add(SMALL_EMPTIED, 1);
        // The title's pager unmaps it for both processors.
        let at = self.address(page);
        crate::texevents::unmapped(at, PAGE);
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    // A refused hand-out parks this (the title's streaming) thread with
    // no lock held, briefly, for a free ([`park_for_free`]), and tries
    // again: refusing at once made the title storm retries (tens of
    // thousands a minute at a full pool) and stream nothing meanwhile.
    let mut tries = 0u32;
    'attempt: loop {
        let t = Locked::take();
        // SAFETY: the map's header and chunks, by the contract.
        let (virtuals, physicals) =
            unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
        let count = virtuals + physicals;
        // SAFETY: as above.
        let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
        // The title's estimate before any hand-out: blocks by their 64 KiB, the
        // slots of the small chunks (4 KiB each, summed in 32 bits) by the 64
        // KiB pages they would fill together.
        let (mut slots, mut blocks) = (0u32, 0u64);
        for i in 0..count {
            let s = size(i);
            if s.wrapping_add(4095) < 0x10000 {
                slots = slots.wrapping_add((s.wrapping_add(4095) & 0xF000) as u32);
            } else {
                blocks = blocks.wrapping_add(round64k(s));
            }
        }
        let total = blocks.wrapping_add(u64::from(slots.wrapping_add(0xFFFF) & 0xFFFF_0000));
        if !allows_handout(
            t.used(),
            total,
            total,
            t.budget(),
            NATIVE_BUDGET.load(Relaxed),
        ) {
            drop(t);
            if tries < PARK_TRIES {
                tries += 1;
                park_for_free();
                continue 'attempt;
            }
            let t = Locked::take();
            t.starve();
            if !STARVED_SAID.swap(true, Relaxed) {
                tracing::warn!(
                    asked_mb = total >> 20,
                    used_mb = t.used() >> 20,
                    budget_mb = t.budget() >> 20,
                    "streamed memory: a hand-out was refused for the pool budget and the title is told it is \
                 starved; streamed models and textures may show at lower detail or missing until room frees \
                 (said once)"
                );
            }
            drop(t);
            refuse(REFUSED_BUDGET, total);
            return false;
        }
        let mut g = state();
        let Some(st) = g.as_mut() else {
            breach(format_args!(
                "a resource map's hand-out before the arena was opened; it is refused"
            ));
            return false;
        };
        let mut done = 0;
        for i in 0..count {
            let s = size(i);
            let gpu = i >= virtuals;
            let at = if s < BIG {
                st.slots(&t, slots_for(s), gpu)
            } else {
                st.block(round64k(s), if gpu { Kind::Gpu } else { Kind::Cpu })
            };
            let Some(at) = at else { break };
            // SAFETY: as above.
            unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
            done += 1;
        }
        if done < count {
            // What was handed out goes back, the last first; the title's count
            // keeps only what its small pages did.
            for i in (0..done).rev() {
                let s = size(i);
                // SAFETY: as above.
                let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
                if s < BIG {
                    st.unslot(&t, at, slots_for(s), "a refused map's hand-out back");
                } else {
                    let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                    let _ = st.unblock(at, round64k(s), kind, "a refused map's hand-out back");
                }
            }
            drop(g);
            drop(t);
            if tries < PARK_TRIES {
                tries += 1;
                park_for_free();
                continue 'attempt;
            }
            add(REFUSED_MAPS, 1);
            return false;
        }
        for i in 0..count {
            let s = size(i);
            let gpu = i >= virtuals;
            if s >= BIG {
                t.set_used(t.used().wrapping_add(round64k(s)));
                add(if gpu { BLOCKS_GPU } else { BLOCKS_CPU }, 1);
            } else {
                add(if gpu { SLOTS_GPU } else { SLOTS_CPU }, 1);
            }
        }
        t.peak();
        // SAFETY: as above; the title's map takes its first chunk's address as
        // its base (whatever +24 holds when the map is empty).
        unsafe {
            map.add(8)
                .cast::<u64>()
                .write_unaligned(map.add(24).cast::<u64>().read_unaligned())
        };
        return true;
    }
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    (size.wrapping_add(4095) >> 12).clamp(1, 16) as u32
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks
/// go back, but with a page count at +2 (`small_pages`) the last virtual
/// chunk keeps its first `small_pages` slots (as a small page), and the
/// title's loop then walks one chunk fewer from the first.
///
/// # Safety
/// As [`alloc_map`].
pub unsafe fn free_map(map: *mut u8) {
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) = unsafe {
        (
            usize::from(map.read()),
            usize::from(map.add(1).read()),
            map.add(2).cast::<u16>().read_unaligned(),
        )
    };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!(
            "a resource map's release before the arena was opened; nothing is given back"
        ));
        return;
    };
    // The first physical chunk, as the header says.
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        trim(st, &t, at, size, kept);
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!(
            "a map with a page count and no virtual chunk; the count is not read"
        ));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            st.unslot(&t, at, slots_for(size), "a map's small chunk");
            add(
                if gpu {
                    FREED_SLOTS_GPU
                } else {
                    FREED_SLOTS_CPU
                },
                1,
            );
            continue;
        }
        let bytes = round64k(size);
        if st
            .unblock(
                at,
                bytes,
                if gpu { Kind::Gpu } else { Kind::Cpu },
                "a map's chunk",
            )
            .is_none()
        {
            continue;
        }
        t.set_used(t.used().wrapping_sub(bytes));
        add(if gpu { FREED_GPU } else { FREED_CPU }, 1);
        if gpu {
            crate::texevents::unmapped(at, bytes as usize);
        }
    }
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
/// (the title's release of a map with a page count): the 64 KiB pages past
/// the kept slots' go back (and leave the title's count), and the kept
/// slots' last page becomes a small page whose slots past them go back.
fn trim(st: &mut State, t: &Locked, at: usize, size: u64, kept: u16) {
    add(TRIMS, 1);
    let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
    let gone = (size.wrapping_add(4095) & !0xFFFF).wrapping_sub(keep);
    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            breach(format_args!(
                "a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"
            ));
            return;
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            breach(format_args!(
                "a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"
            ));
            return;
        };
        if b.order != 0 || gone != 0 {
            // The title's trim writer trims chunks of at most 64 KiB, which
            // are one page.
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                1u32 << b.order
            ));
            return;
        }
        if kept & 0xF != 0 {
            st.unslot(
                t,
                at + (usize::from(kept) << 12),
                16 - u32::from(kept & 0xF),
                "a trim",
            );
        }
        return;
    }
    // A chunk of slots: the slots past the kept ones go back. Under 61441
    // bytes the title's own arithmetic would also give back a range of
    // pages that is not there (its 64 KiB rounding of the size is 0 and of
    // the kept slots is not).
    if gone != 0 {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        st.unslot(
            t,
            at + (usize::from(kept) << 12),
            n - u32::from(kept),
            "a trim of a small chunk",
        );
    }
}

/// Something the allocator was asked that does not match what it holds:
/// said loudly (the first [`SAID`] of them), counted for the report.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        tracing::error!(
            "streamed memory: {what} (an invariant of the allocator broken; {} so far)",
            n + 1
        );
    } else if n == SAID {
        tracing::error!(
            "streamed memory: further broken invariants are counted in the report only"
        );
    }
}

// Per-frame counts.
const BLOCKS_CPU: usize = 0;
const BLOCKS_GPU: usize = 1;
const SLOTS_CPU: usize = 2;
const SLOTS_GPU: usize = 3;
const FREED_CPU: usize = 5;
const FREED_GPU: usize = 6;
const FREED_SLOTS_CPU: usize = 7;
const FREED_SLOTS_GPU: usize = 8;
const SMALL_PAGES: usize = 10;
const SMALL_EMPTIED: usize = 11;
const MADE_SMALL: usize = 12;
const TRIMS: usize = 13;
const REFUSED_BUDGET: usize = 14;
const REFUSED_MAPS: usize = 15;
const REFUSED_ROOM: usize = 16;
const RESTED: usize = 21;
const COMMITS: usize = 22;
const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a block ([`State::written`]), and
/// the nanoseconds in them.
const IN_FLIGHT_ASKS: usize = 25;
const IN_FLIGHT_NS: usize = 26;
/// The bytes asked for by the hand-outs refused for the budget and for room
/// (a refused map's estimate; a refused chunk's blocks or slots).
const REFUSED_BUDGET_BYTES: usize = 27;
const REFUSED_ROOM_BYTES: usize = 28;
const COUNTS: usize = 29;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
static COMMITTED: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}

/// A hand-out of `bytes` refused for the reason `i` ([`REFUSED_BUDGET`] or
/// [`REFUSED_ROOM`]): counted, and its bytes summed.
fn refuse(i: usize, bytes: u64) {
    add(i, 1);
    if i == REFUSED_BUDGET {
        REFUSED_FOR_BUDGET.fetch_add(1, Relaxed);
        crate::cardmem::note_stream_refusal();
    }
    add(
        if i == REFUSED_BUDGET {
            REFUSED_BUDGET_BYTES
        } else {
            REFUSED_ROOM_BYTES
        },
        bytes,
    );
}

/// The shortest time between two INFO lines of refused hand-outs.
const REFUSALS_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// Hand-outs refused for the title's budget and for room in the arena: how
/// many, and the bytes they asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Refused {
    budget: u64,
    budget_bytes: u64,
    room: u64,
    room_bytes: u64,
}

/// Hand-outs refused since the last INFO line about them, so a pool held at
/// its budget shows in the log of every build (the frame line below is DEBUG
/// only) without a line each frame (#375).
struct Refusals {
    /// When the last line was said; `None` before the first.
    said: Option<std::time::Instant>,
    sum: Refused,
}

impl Refusals {
    const fn new() -> Self {
        Self {
            said: None,
            sum: Refused {
                budget: 0,
                budget_bytes: 0,
                room: 0,
                room_bytes: 0,
            },
        }
    }

    /// Adds the refusals of one report. Returns the refusals to say now and
    /// the time since the last line (`None` for the first), at most once a
    /// [`REFUSALS_EVERY`]; the sums start again from zero once said.
    fn note(
        &mut self,
        now: std::time::Instant,
        r: Refused,
    ) -> Option<(Refused, Option<std::time::Duration>)> {
        let sum = &mut self.sum;
        // Saturating: a garbage estimate must not panic a debug build.
        sum.budget = sum.budget.saturating_add(r.budget);
        sum.budget_bytes = sum.budget_bytes.saturating_add(r.budget_bytes);
        sum.room = sum.room.saturating_add(r.room);
        sum.room_bytes = sum.room_bytes.saturating_add(r.room_bytes);
        if sum.budget == 0 && sum.room == 0 {
            return None;
        }
        let since = self.said.map(|s| now.saturating_duration_since(s));
        if since.is_some_and(|d| d < REFUSALS_EVERY) {
            return None;
        }
        self.said = Some(now);
        Some((std::mem::take(&mut self.sum), since))
    }

    /// Whether refusals are summed but not said yet.
    fn held(&self) -> bool {
        self.sum != Refused::default()
    }
}

/// Whether a report must take [`REFUSALS`]' lock: it has refusals (or their
/// bytes) to add, or some are held for a later line.
fn must_note(r: Refused, held: bool) -> bool {
    held || r != Refused::default()
}

/// The INFO line of the refusals `r` said `since` the last (`None`: since
/// the start), with the title's pool's use and budget in bytes and where
/// the budget came from ([`budget_from`]).
fn refusals_line(
    r: Refused,
    since: Option<std::time::Duration>,
    used: u64,
    budget: u64,
    from: &str,
) -> String {
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let since = since.map_or_else(
        || "since the start".to_owned(),
        |d| format!("in the last {} s", d.as_secs()),
    );
    let refusals = if r.budget == 1 { "refusal" } else { "refusals" };
    format!(
        "streamed memory: {} {refusals} of {:.1} MB in all for the title's budget and {} of {:.1} MB \
         for room in the arena {since} (in use {:.1} MB of a {:.1} MB budget, {from}); while \
         refused, the title may show lower-detail or missing streamed models and textures",
        r.budget,
        mb(r.budget_bytes),
        r.room,
        mb(r.room_bytes),
        mb(used),
        mb(budget),
    )
}

static REFUSALS: Mutex<Refusals> = Mutex::new(Refusals::new());
/// [`Refusals::held`] as of the last report, so a report with nothing
/// refused and nothing held skips the lock.
static REFUSALS_HELD: AtomicBool = AtomicBool::new(false);

/// The title's streamed pool's use and budget, in bytes.
fn title_use() -> (u64, u64) {
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image; read
    // without its lock, for the log.
    unsafe {
        (
            (t.used as *const u64).read_volatile(),
            (t.budget as *const u64).read_volatile(),
        )
    }
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    if ARENA[1].load(Relaxed) == 0 {
        return;
    }
    let n: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let c: [f64; COUNTS] = n.map(|n| n as f64 / frames);
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let refused = Refused {
        budget: n[REFUSED_BUDGET],
        budget_bytes: n[REFUSED_BUDGET_BYTES],
        room: n[REFUSED_ROOM],
        room_bytes: n[REFUSED_ROOM_BYTES],
    };
    let said = if must_note(refused, REFUSALS_HELD.load(Relaxed)) {
        let mut r = REFUSALS.lock_or_poison();
        let said = r.note(std::time::Instant::now(), refused);
        REFUSALS_HELD.store(r.held(), Relaxed);
        said
    } else {
        None
    };
    if let Some((r, since)) = said {
        let (used, budget) = title_use();
        let from = budget_from(BUDGET_FROM.load(Relaxed));
        tracing::info!("{}", refusals_line(r, since, used, budget, from));
    }
    // The registry walk and allocator lock below are only for the debug
    // line. Do not stop a title present or streaming worker for a hidden line.
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let (counted, resting) = state()
        .as_ref()
        .map_or((0, 0), |s| (s.counted, s.resting.len()));
    let (used, budget) = title_use();
    let (textures, texture_bytes, texture_pages) =
        crate::texevents::placed_in(ARENA[0].load(Relaxed) as u64, ARENA[1].load(Relaxed) as u64);
    tracing::debug!(
        "streamed memory per frame (the layer's allocator): handed out {:.1} CPU blocks, {:.1} GPU blocks, {:.1} CPU \
         slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU blocks, \
         {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made small \
         pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena; blocks given back \
         under a read {:.2} (resting now {}); now in use {:.1} MB by its count, {:.1} MB by the title's \
         (g_mem_stream_pool_used, budget {:.1} MB), arena committed {:.1} MB ({:.1} commits and {:.1} decommits a \
         frame, {:.3} ms in them); {:.1} asks whether a storage read writes a block, {:.3} ms in them; \
         textures placed in it now {} of \
         {:.1} MB, {:.1} MB of that on pages that hold nothing else; loaded textures' pages given up to the system \
         since the start {:.1} MB; broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[RESTED],
        resting,
        mb(counted),
        mb(used),
        mb(budget),
        mb(COMMITTED.load(Relaxed)),
        c[COMMITS],
        c[DECOMMITS],
        c[SYSTEM_NS] / 1e6,
        c[IN_FLIGHT_ASKS],
        c[IN_FLIGHT_NS] / 1e6,
        textures,
        mb(texture_bytes),
        mb(texture_pages),
        mb(crate::mips::given_up_bytes()),
        BREACHES.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn elastic_budget_rises_on_refusals_under_target_and_falls_back_calm() {
        const MB: u64 = 1 << 20;
        let (base, most, target) = (2500 * MB, 3200 * MB, 6400 * MB);
        // Refused, card under target: one step up a frame.
        assert_eq!(
            elastic_next(base, base, most, base, 500, 0, 2700 * MB, 0, target),
            base + ELASTIC_STEP
        );
        assert_eq!(
            elastic_next(base, base, most, base, 500, 0, target, 200 * MB, target),
            base + ELASTIC_STEP
        );
        // Texture-heap room half a step: the rise would cross the target.
        assert_eq!(
            elastic_next(
                base,
                base,
                most,
                base,
                500,
                0,
                target,
                ELASTIC_STEP / 2,
                target
            ),
            base
        );
        // At the most: no further rise.
        assert_eq!(
            elastic_next(most, base, most, base, 500, 0, 0, 0, target),
            most
        );
        // Over target: fall a step even without calm ticks.
        assert_eq!(
            elastic_next(
                3000 * MB,
                base,
                most,
                1500 * MB,
                0,
                1,
                target + MB,
                500 * MB,
                target
            ),
            3000 * MB - ELASTIC_STEP
        );
        // Calm long enough: fall a step, never under the lowered budget or
        // the pool's use rounded up to a step.
        assert_eq!(
            elastic_next(
                most,
                base,
                most,
                1500 * MB,
                0,
                ELASTIC_CALM,
                4000 * MB,
                0,
                target
            ),
            most - ELASTIC_STEP
        );
        // The floor is the use rounded up to a step: 2500 MB at 32 MB steps.
        assert_eq!(
            elastic_next(
                base + ELASTIC_STEP,
                base,
                most,
                base,
                0,
                ELASTIC_CALM,
                4000 * MB,
                0,
                target
            ),
            79 * 32 * MB
        );
        // Over target with active refusals (even with fragmented texture-heap
        // room): must never grow further and must step unused headroom back
        // down toward `base` without cutting under live `used`.
        assert_eq!(
            elastic_next(
                3000 * MB,
                base,
                most,
                2600 * MB,
                500,
                0,
                target + MB,
                500 * MB,
                target
            ),
            3000 * MB - ELASTIC_STEP
        );
        // Not calm yet and under target: stands.
        assert_eq!(
            elastic_next(most, base, most, 1500 * MB, 0, 1, 4000 * MB, 0, target),
            most
        );
    }

    #[test]
    fn auto_stream_budget_only_lowers_small_cards_without_an_asked_budget() {
        const MIB: u64 = 1 << 20;
        // An asked-for budget always stands, whatever the card.
        assert_eq!(
            auto_stream_budget(2000 * MIB, Some(8 << 30), 8 << 30),
            2000 * MIB
        );
        assert_eq!(
            auto_stream_budget(2000 * MIB, Some(16 << 30), 16 << 30),
            2000 * MIB
        );
        // No ask: 46% on 7–10 GiB cards and 38% on < 7 GiB cards of the smaller
        // of process budget and the adapter's physical memory.
        assert_eq!(
            auto_stream_budget(0, Some(8 << 30), 8 << 30),
            (((8 << 30) * 46) / 100) & !0xFFFF
        );
        assert_eq!(
            auto_stream_budget(0, Some(6 << 30), 8 << 30),
            (((6 << 30) * 46) / 100) & !0xFFFF
        );
        assert_eq!(
            auto_stream_budget(0, Some(5 << 30), 6 << 30),
            (((5 << 30) * 38) / 100) & !0xFFFF
        );
        // A larger adapter whose process budget currently sits below the
        // gate (pressure, or a low --card-budget) is not a small card.
        assert_eq!(auto_stream_budget(0, Some(8 << 30), 16 << 30), 0);
        assert_eq!(auto_stream_budget(0, Some(4 << 30), 16 << 30), 0);
        // At and above the physical gate, and with physical unknown,
        // nothing is asked for.
        assert_eq!(auto_stream_budget(0, Some(10 << 30), 10 << 30), 0);
        assert_eq!(auto_stream_budget(0, Some(16 << 30), 16 << 30), 0);
        assert_eq!(auto_stream_budget(0, None, 0), 0);
        assert_eq!(auto_stream_budget(0, Some(8 << 30), 0), 0);
        // When physical is a small card and DXGI process budget is missing (`None`),
        // fall back to that card's share of physical; a genuine reported zero
        // (`Some(0)`) stays conservative (`0`) instead of substituting physical.
        assert_eq!(
            auto_stream_budget(0, None, 8 << 30),
            (((8 << 30) * 46) / 100) & !0xFFFF
        );
        assert_eq!(auto_stream_budget(0, Some(0), 8 << 30), 0);
        // Floor is always clamped to at most half of `min(process_budget, physical)`,
        // so sub-2 GiB process budgets and tiny adapters never exceed 50% of budget.
        assert_eq!(auto_stream_budget(0, Some(1 << 30), 1 << 30), 512 * MIB);
        assert_eq!(auto_stream_budget(0, Some(500 * MIB), 8 << 30), 250 * MIB);
        assert_eq!(auto_stream_budget(0, Some(1500 * MIB), 8 << 30), 750 * MIB);
        assert_eq!(auto_stream_budget(0, Some(2 << 30), 8 << 30), 1 << 30);
    }

    #[test]
    fn room_refusals_do_not_escalate_auto_texture_drop() {
        let before = crate::cardmem::stream_refusal_count();
        refuse(REFUSED_ROOM, 64 << 10);
        assert_eq!(crate::cardmem::stream_refusal_count(), before);
        refuse(REFUSED_BUDGET, 64 << 10);
        assert!(crate::cardmem::stream_refusal_count() > before);
    }

    #[test]
    fn small_alloc_reserve_protects_small_handouts_without_raising_large_cap() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        let lowered = 2800 * MIB;
        let native = 6236 * MIB;

        // Small allocations (<= 256 KiB) get up to +128 MiB reserve above a lowered budget.
        assert_eq!(
            budget_limit_for(64 * KIB, lowered, native),
            (2800 + 128) * MIB
        );
        assert_eq!(
            budget_limit_for(256 * KIB, lowered, native),
            (2800 + 128) * MIB
        );

        // Large allocations (> 256 KiB) remain strictly bounded by the lowered budget.
        assert_eq!(budget_limit_for(320 * KIB, lowered, native), lowered);
        assert_eq!(budget_limit_for(4 * MIB, lowered, native), lowered);

        // Unlowered / native pools (native == 0 or budget >= native) never exceed budget.
        assert_eq!(budget_limit_for(64 * KIB, native, 0), native);
        assert_eq!(budget_limit_for(64 * KIB, native, native), native);

        // Near-native lowered budget is clamped to the native ceiling.
        assert_eq!(
            budget_limit_for(64 * KIB, (6236 - 32) * MIB, native),
            native
        );

        // Reserve activates only for explicit `--stream-budget` with known adapter budget;
        // `BUDGET_AUTO` and unknown `process_budget == 0` fail closed.
        assert_eq!(
            small_reserve_native_ceiling(BUDGET_ASKED, native, 7131 * MIB),
            native
        );
        assert_eq!(
            small_reserve_native_ceiling(BUDGET_AUTO, native, 7131 * MIB),
            0
        );
        assert_eq!(small_reserve_native_ceiling(BUDGET_ASKED, native, 0), 0);

        // Call-site seam (`allows_handout` used by both `slots()` and `map()`):
        // - Crossing `used == lowered` with a 64 KiB small page or exact 256 KiB map succeeds.
        assert!(allows_handout(
            lowered,
            64 * KIB,
            PAGE as u64,
            lowered,
            native
        ));
        assert!(allows_handout(
            lowered,
            256 * KIB,
            256 * KIB,
            lowered,
            native
        ));
        // - Just above 256 KiB (e.g. multi-slot `asked > 256 KiB` or 260 KiB map) is refused at `lowered`.
        assert!(!allows_handout(
            lowered,
            256 * KIB + SLOT as u64,
            PAGE as u64,
            lowered,
            native
        ));
        assert!(!allows_handout(
            lowered,
            256 * KIB + PAGE as u64,
            256 * KIB + PAGE as u64,
            lowered,
            native
        ));
        // - Once the 128 MiB reserve is full, even a 64 KiB small page is refused cleanly.
        assert!(!allows_handout(
            (2800 + 128) * MIB,
            64 * KIB,
            PAGE as u64,
            lowered,
            native
        ));
    }

    fn refused(budget: u64, budget_bytes: u64, room: u64, room_bytes: u64) -> Refused {
        Refused {
            budget,
            budget_bytes,
            room,
            room_bytes,
        }
    }

    #[test]
    fn settling_resting_entries_reuses_capacity_while_reads_remain_in_flight() {
        let mut resting = Vec::with_capacity(8);
        resting.extend([(1u32, 0usize, 1u32), (2, 0, 1), (3, 0, 1), (4, 0, 1)]);
        let capacity = resting.capacity();
        let mut released = [0u32; 2];
        let mut released_count = 0;

        settle_resting(
            &mut resting,
            |page, _| page % 2 == 0,
            |page, _, _| {
                released[released_count] = page;
                released_count += 1;
            },
        );

        released.sort_unstable();
        assert_eq!(released, [1, 3]);
        assert_eq!(resting.len(), 2);
        assert!(resting.iter().all(|(page, _, _)| page % 2 == 0));
        assert_eq!(resting.capacity(), capacity);

        for _ in 0..32 {
            settle_resting(
                &mut resting,
                |_, _| true,
                |_, _, _| panic!("in-flight entries must remain"),
            );
            assert_eq!(resting.capacity(), capacity);
        }
    }

    #[test]
    fn refusals_quiet_until_a_hand_out_is_refused() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(r.note(t0, Refused::default()), None);
        assert_eq!(
            r.note(t0 + Duration::from_secs(600), Refused::default()),
            None
        );
    }

    #[test]
    fn first_refusal_said_at_once_then_at_most_once_a_period() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(
            r.note(t0, refused(3, 3 << 20, 1, 64 << 10)),
            Some((refused(3, 3 << 20, 1, 64 << 10), None))
        );
        // Within the period: counted and summed, not said.
        assert_eq!(
            r.note(t0 + Duration::from_secs(1), refused(5, 5 << 20, 0, 0)),
            None
        );
        assert_eq!(
            r.note(
                t0 + REFUSALS_EVERY - Duration::from_millis(1),
                refused(2, 8 << 10, 4, 4 << 20)
            ),
            None
        );
        // At the period: the sums since the last line, per reason, and the time since it.
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((
                refused(7, (5 << 20) + (8 << 10), 4, 4 << 20),
                Some(REFUSALS_EVERY)
            ))
        );
        // Counts and bytes start again from zero.
        assert_eq!(r.note(t0 + 3 * REFUSALS_EVERY, Refused::default()), None);
        assert_eq!(
            r.note(t0 + 3 * REFUSALS_EVERY, refused(0, 0, 2, 128 << 10)),
            Some((refused(0, 0, 2, 128 << 10), Some(2 * REFUSALS_EVERY)))
        );
    }

    #[test]
    fn refusals_line_says_the_bytes_refused_per_reason() {
        let line = refusals_line(
            refused(12, 48 << 20, 3, 1_258_291),
            Some(REFUSALS_EVERY),
            1998 << 20,
            2000 << 20,
            budget_from(BUDGET_AUTO),
        );
        assert_eq!(
            line,
            "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB \
             for room in the arena in the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, \
             automatic for this card's memory); while refused, the title may show lower-detail or \
             missing streamed models and textures"
        );
        let first = refusals_line(
            refused(1, 64 << 10, 0, 0),
            None,
            0,
            0,
            budget_from(BUDGET_TITLES),
        );
        assert!(first.contains(
            "1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the \
             arena since the start (in use 0.0 MB of a 0.0 MB budget, the title's own)"
        ));
        assert_eq!(budget_from(BUDGET_ASKED), "asked for at launch");
    }

    #[test]
    fn the_lock_is_taken_only_with_refusals_new_or_held() {
        assert!(!must_note(Refused::default(), false));
        assert!(must_note(Refused::default(), true));
        assert!(must_note(refused(0, 0, 1, 0), false));
        // Bytes swapped in the report after their count still go in.
        assert!(must_note(refused(0, 64 << 10, 0, 0), false));
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(!r.held());
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert!(!r.held());
        assert_eq!(r.note(t0, refused(0, 0, 1, 1)), None);
        assert!(r.held());
        assert!(r.note(t0 + REFUSALS_EVERY, Refused::default()).is_some());
        assert!(!r.held());
    }

    #[test]
    fn refusal_sums_saturate() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert_eq!(r.note(t0, refused(1, u64::MAX, 0, 0)), None);
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((refused(1, u64::MAX, 0, 0), Some(REFUSALS_EVERY)))
        );
    }

    #[test]
    fn scale_category_budgets_protects_non_texture_categories_and_conserves_budget() {
        const MIB: u64 = 1 << 20;
        let own_pool = 6236 * MIB;
        let own_cats = [
            5200 * MIB, // Cat 0: textures
            260 * MIB,  // Cat 1: vehicles / geometry
            180 * MIB,  // Cat 2: buildings / world
            120 * MIB,  // Cat 3
            90 * MIB,   // Cat 4
            80 * MIB,   // Cat 5
            70 * MIB,   // Cat 6
            60 * MIB,   // Cat 7
            50 * MIB,   // Cat 8
            40 * MIB,   // Cat 9
        ];

        // When new_pool >= own_pool or own_pool == 0, categories stay unchanged.
        assert_eq!(
            scale_category_budgets(own_pool, own_pool, own_cats),
            own_cats
        );
        assert_eq!(
            scale_category_budgets(own_pool, own_pool + 512 * MIB, own_cats),
            own_cats
        );
        assert_eq!(scale_category_budgets(0, 2000 * MIB, own_cats), own_cats);

        // Moderate reduction (6236 -> 2485 MiB): non-texture keep >= 85%, Cat 0 >= 45%.
        let new_pool_8g = 2485 * MIB;
        let scaled = scale_category_budgets(own_pool, new_pool_8g, own_cats);
        let uniform_target: u64 = own_cats
            .iter()
            .map(|&c| {
                ((u128::from(c) * u128::from(new_pool_8g) / u128::from(own_pool)) as u64) & !0xFFFF
            })
            .sum();
        let scaled_sum: u64 = scaled.iter().sum();
        assert!(scaled_sum <= uniform_target);
        assert!(scaled[0] >= (uniform_target * 45) / 100);
        for i in 0..CATEGORIES {
            assert_eq!(scaled[i] & 0xFFFF, 0, "cat {i} must be 64 KiB aligned");
            assert!(scaled[i] <= own_cats[i], "cat {i} must not exceed own");
            if i >= 1 {
                let floor85 = ((u128::from(own_cats[i]) * 85 / 100) as u64) & !0xFFFF;
                assert!(
                    scaled[i] >= floor85,
                    "cat {i} fell below 85% floor ({floor85})"
                );
            }
        }

        // Severe reduction triggers the 55% clamp so Cat 0 keeps >= 45%.
        let new_pool_tight = 1024 * MIB;
        let tight = scale_category_budgets(own_pool, new_pool_tight, own_cats);
        let tight_target: u64 = own_cats
            .iter()
            .map(|&c| {
                ((u128::from(c) * u128::from(new_pool_tight) / u128::from(own_pool)) as u64)
                    & !0xFFFF
            })
            .sum();
        let tight_sum: u64 = tight.iter().sum();
        assert!(tight_sum <= tight_target);
        assert!(tight[0] >= (tight_target * 45) / 100);
        let non_tex_sum: u64 = tight[1..].iter().sum();
        assert!(non_tex_sum <= (tight_target * 55) / 100);
        for i in 0..CATEGORIES {
            assert_eq!(tight[i] & 0xFFFF, 0);
            assert!(tight[i] <= own_cats[i]);
        }
    }
}
