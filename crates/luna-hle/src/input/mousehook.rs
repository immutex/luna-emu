//! Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`, default on when MnK is
//! active), for build 1.0.2.1 (RVAs from the preferred base `0x140000000`). Set
//! `LARP_MOUSE_CAMERA=stick` (or `0`/`off`) to restore emulated right-stick
//! camera control (`gameinput::mouse`).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs`, GPL-3.0,
//! TrustNo1, git.gtahub.st/trustno1/Darner): the look hook and the radial
//! wheel check.
//!
//! Hooks `look_pull` (`0x140e4e3d0`), the one consumer that fills the
//! `LookInputBlock` `(dHeading, dPitch)` radian deltas for both of the
//! title's look cameras. When it returns, the raw mouse motion since the last
//! call, times the sensitivity and the title's own zoom scale (`[block +
//! 0x30]`, `[block + 0x34]`), is added to the deltas `[block + 0x00]`
//! (heading) and `[block + 0x04]` (pitch): no stick, no dead zone, no
//! smoothing, no acceleration. While the weapon / radio wheel is open, or
//! the title has not asked for the camera lately (menus, the map), the mouse
//! goes to the right stick as before. Nothing is hooked unless the hook's
//! prologue matches that build's bytes.

use luna_core::LockOrPoison as _;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use luna_loader::callhook::{self, Regs};

use crate::modules::gameinput::mouse;

const PREFERRED: usize = 0x1_4000_0000;
const LOOK_PULL: usize = 0x00e4_e3d0;
const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select"): weapon / equipment / radio wheel
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")

/// Radians per mouse count at `sensitivity = 1.0` (Darner's default).
const DEFAULT_CAMERA_SENS: f32 = 0.0015;
/// The camera counts as live while the title asked for it this recently.
const LIVE_US: u64 = 100_000;
/// A second look camera that asks within this time gets the same motion.
const BLEND_US: u64 = 1_500;
/// Maximum age of the cached radial-wheel hint before falling back to a live HUD check.
const RADIAL_HINT_MAX_AGE_US: u64 = 50_000;

/// The image, once the look hook is in (0: not hooked).
static BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
/// Cached radial-wheel flag refreshed on the 8 ms poll so `look_returned` avoids
/// walking the HUD table on the camera thread.
static RADIAL_WHEEL_CACHED: AtomicBool = AtomicBool::new(false);
static RADIAL_WHEEL_CACHED_US: AtomicU64 = AtomicU64::new(0);
/// Mouse counts not yet given to the camera.
static CAM_DX: AtomicI32 = AtomicI32::new(0);
static CAM_DY: AtomicI32 = AtomicI32::new(0);
/// When the title last asked for the camera (µs since [`START`]; 0: never).
static LAST_LOOK_US: AtomicU64 = AtomicU64::new(0);
/// `(block, when, dx, dy)` of the last hand-out, for the second camera.
static BLEND_LATCH: Mutex<(usize, u64, i32, i32)> = Mutex::new((0, 0, 0, 0));
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn parse_direct_camera(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(
            v.as_str(),
            "0" | "off" | "false" | "no" | "stick" | "emulated"
        ),
    }
}

/// Direct 1:1 mouse camera is on by default when mouse and keyboard are active,
/// unless opted out via `LARP_MOUSE_CAMERA=stick|0|off|false|emulated`.
static WANTED: LazyLock<bool> = LazyLock::new(|| {
    mouse::mnk_enabled()
        && parse_direct_camera(
            luna_core::config::env_var_result("MOUSE_CAMERA")
                .ok()
                .as_deref(),
        )
});
/// Radians per count at `sensitivity = 1.0` (`LARP_MOUSE_CAMERA_SENS`).
static CAMERA_SENS: LazyLock<f32> = LazyLock::new(|| {
    luna_core::config::env_var_result("MOUSE_CAMERA_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.00005..=0.05).contains(v))
        .unwrap_or(DEFAULT_CAMERA_SENS)
});

thread_local! {
    /// Calls of `look_pull` under way on this thread: `(real_ret, block)`.
    static LOOK_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// Copies `out.len()` bytes at title address `at` into `out`; false (and
/// nothing read) when `at` is null, not a canonical aligned address, or
/// the copy would wrap the address space. The one checked copy every
/// snapshot read goes through: after it, predicates run pure over the
/// copy, so a title structure freed or reused mid-check cannot be
/// half-read through dangling pointers.
fn copy_from_title(at: usize, out: &mut [u8]) -> bool {
    if !ptr_ok(at as u64) {
        return false;
    }
    let Some(end) = at.checked_add(out.len()) else {
        return false;
    };
    if (end >> 47) != 0 {
        return false;
    }
    // SAFETY: checked above; `at .. at+out.len()` is canonical user space
    // the caller names as title memory.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len()) };
    true
}

thread_local! {
    /// Reused snapshot scratch (the HUD table is the largest: 4096
    /// entries of 16 bytes): grown once per thread, never allocated per
    /// check after that.
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Snapshots `len` bytes at title address `at` into the thread-local
/// scratch and runs `f` over the copy; `None` when the copy cannot be
/// made. Not reentrant: `f` must not snapshot again.
fn with_snapshot<R>(at: usize, len: usize, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    SCRATCH.with(|scratch| {
        let mut buf = scratch.borrow_mut();
        buf.resize(len, 0);
        copy_from_title(at, &mut buf).then(|| f(&buf[..len]))
    })
}

/// One word at a title address, through [`copy_from_title`].
fn title_word<T: Copy>(at: usize) -> Option<T> {
    let mut bytes = vec![0u8; size_of::<T>()];
    copy_from_title(at, &mut bytes).then(|| {
        // SAFETY: `bytes` holds a `T` just copied from the title.
        unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<T>()) }
    })
}

/// The mapped image's size, from its headers.
fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes(base: usize, rva: usize, n: usize) -> Vec<u8> {
    if rva.saturating_add(n) > image_size(base) {
        return Vec::new();
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }.to_vec()
}

/// Whether the direct 1:1 mouse camera hook is installed (`LARP_MOUSE_CAMERA=direct`).
pub fn active() -> bool {
    BASE.load(Ordering::Acquire) != 0
}

/// Refreshes the cached radial-wheel state from the 8 ms input poll thread.
pub fn refresh_radial_wheel_cache() -> bool {
    let open = is_radial_wheel_active();
    RADIAL_WHEEL_CACHED.store(open, Ordering::Relaxed);
    RADIAL_WHEEL_CACHED_US.store(now_us(), Ordering::Release);
    open
}

fn cached_radial_wheel_active() -> bool {
    let last = RADIAL_WHEEL_CACHED_US.load(Ordering::Acquire);
    if last != 0 && now_us().saturating_sub(last) <= RADIAL_HINT_MAX_AGE_US {
        RADIAL_WHEEL_CACHED.load(Ordering::Relaxed)
    } else {
        is_radial_wheel_active()
    }
}

/// Raw mouse motion (counts), from `WM_INPUT` while the mouse is captured.
pub fn add_motion(dx: i32, dy: i32) {
    if BASE.load(Ordering::Relaxed) != 0 {
        CAM_DX.fetch_add(dx, Ordering::Relaxed);
        CAM_DY.fetch_add(dy, Ordering::Relaxed);
    }
}

/// Drops motion not yet given to the camera (the mouse was let go).
pub fn clear_motion() {
    CAM_DX.store(0, Ordering::Relaxed);
    CAM_DY.store(0, Ordering::Relaxed);
}

/// Whether the mouse turns the camera directly now: the hook is in, the
/// title asked for the camera lately, and no weapon / radio wheel is open.
/// Otherwise the mouse goes to the right stick.
pub fn camera_live() -> bool {
    if BASE.load(Ordering::Relaxed) == 0 || mouse::right_stick_mouse_active() {
        return false;
    }
    let last = LAST_LOOK_US.load(Ordering::Relaxed);
    last != 0 && now_us().saturating_sub(last) < LIVE_US && !cached_radial_wheel_active()
}

/// The motion since the last hand-out; repeated for the second camera that
/// asks within [`BLEND_US`]. Motion gathered while the camera was not asked
/// for (menus, the map) is dropped, so the view does not jump afterwards.
fn take_motion(block: usize) -> (i32, i32) {
    let now = now_us();
    let last = LAST_LOOK_US.swap(now, Ordering::Relaxed);
    let mut latch = BLEND_LATCH.lock_or_poison();
    let (last_block, last_us, last_dx, last_dy) = *latch;
    if block != last_block && last_block != 0 && now.saturating_sub(last_us) < BLEND_US {
        return (last_dx, last_dy);
    }
    let dx = CAM_DX.swap(0, Ordering::AcqRel);
    let dy = CAM_DY.swap(0, Ordering::AcqRel);
    let (dx, dy) = if last == 0 || now.saturating_sub(last) >= LIVE_US {
        (0, 0)
    } else {
        (dx, dy)
    };
    *latch = (block, now, dx, dy);
    (dx, dy)
}

unsafe extern "C" fn look_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let block = regs.rcx;
    if !ptr_ok(block) {
        return;
    }
    LOOK_CALLS.with(|c| c.borrow_mut().push((regs.ret, block)));
    regs.ret = AFTER.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn look_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, block)) = LOOK_CALLS.with(|c| c.borrow_mut().pop()) else {
        crate::hook_return_lost("the mouse look hook (mousehook)");
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { *slot = ret };

    if !mouse::mouse_captured() {
        clear_motion();
        LAST_LOOK_US.store(now_us(), Ordering::Relaxed);
        return;
    }
    if cached_radial_wheel_active() || mouse::right_stick_mouse_active() {
        clear_motion();
        return;
    }
    let (dx, dy) = take_motion(block as usize);
    if dx == 0 && dy == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let base = BASE.load(Ordering::Relaxed);
        let sens = *CAMERA_SENS * mouse::camera_look_sensitivity();
        let invert_y = mouse::look_invert_y();
        // The block's head is read from a snapshot (its zooms and current
        // deltas): a block that cannot be copied is left alone, where the
        // direct reads would have faulted. The writes below stay direct:
        // the title reads the deltas out of its own block.
        // SAFETY: `block` is the live `LookInputBlock` whose callee just
        // filled `+0x00..+0x38`; `base + ENGINE_TIME_MS` lies inside mapped `.data`.
        unsafe {
            let mut head = [0u8; 0x38];
            if !copy_from_title(block as usize, &mut head) {
                return;
            }
            let at_f32 = |off: usize| f32::from_le_bytes(head[off..off + 4].try_into().unwrap());
            let zoom_x = at_f32(0x30);
            let zoom_y = at_f32(0x34);
            let sx = if zoom_x.is_finite() && (0.02..=2.0).contains(&zoom_x) {
                zoom_x
            } else {
                1.0
            };
            let sy = if zoom_y.is_finite() && (0.02..=2.0).contains(&zoom_y) {
                zoom_y
            } else {
                1.0
            };
            // Z up, right handed: the mouse right (+dx) turns clockwise
            // (-heading), the mouse up (-dy) raises the pitch.
            let dh = -(dx as f32) * sens * sx;
            let dp = if invert_y { dy as f32 } else { -(dy as f32) } * sens * sy;
            let heading_ptr = (block as *mut u8).cast::<f32>();
            let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
            let cur_h = at_f32(0x00);
            let cur_p = at_f32(0x04);
            heading_ptr.write_unaligned(if cur_h.is_finite() { cur_h + dh } else { dh });
            pitch_ptr.write_unaligned(if cur_p.is_finite() { cur_p + dp } else { dp });
            // The block's "looked lately" fields, as a stick that moved.
            let now_ms = title_word::<u32>(base + ENGINE_TIME_MS).unwrap_or(0);
            (block as *mut u8)
                .add(0x8c)
                .cast::<f32>()
                .write_unaligned(1.0);
            (block as *mut u8)
                .add(0x90)
                .cast::<u32>()
                .write_unaligned(now_ms);
            (block as *mut u8).add(0x94).write(1);
        }
    });
}

/// The HUD manager's table from its snapshot bytes: `(entries, count)`
/// when the count is sane and the entries pointer canonical.
fn hud_table_from(mgr: &[u8]) -> Option<(u64, usize)> {
    if mgr.len() < 0x2a {
        return None;
    }
    let entries = u64::from_le_bytes(mgr[0x20..0x28].try_into().ok()?);
    let count = usize::from(u16::from_le_bytes([mgr[0x28], mgr[0x29]]));
    ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
}

/// The HUD manager's table address and count, snapshotted: the manager
/// pointer, then its first 0x30 bytes.
fn hud_table(base: usize) -> Option<(u64, usize)> {
    let mgr = title_word::<u64>(base + UI_HUD_MGR)?;
    if !ptr_ok(mgr) {
        return None;
    }
    with_snapshot(mgr as usize, 0x30, hud_table_from)?
}

/// The component pointer of `hash` in a snapshot of the HUD manager's
/// sorted table (`count` 16-byte entries: hash at +0, pointer at +8),
/// by binary search over the copy; `None` when the hash is absent.
fn hud_comp_ptr(table: &[u8], hash: u32) -> Option<u64> {
    let count = table.len() / 16;
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = &table[mid * 16..mid * 16 + 16];
        let entry_hash = u32::from_le_bytes(entry[..4].try_into().ok()?);
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                return Some(u64::from_le_bytes(entry[8..16].try_into().ok()?));
            }
        }
    }
    None
}

/// Whether a HUD component is shown, from snapshots of the component
/// (0x40 bytes: vtable at +0, state byte at +0x3a, word at +0x38,
/// visibility flags at +0x34) and of its vtable (0x30 bytes, the state
/// function pointer at +0x28): the pure predicate over the copies.
fn comp_visible_from(base: usize, comp: &[u8], vtbl: &[u8]) -> bool {
    if comp.len() < 0x3b || vtbl.len() < 0x30 {
        return false;
    }
    u64::from_le_bytes(vtbl[0x28..0x30].try_into().unwrap()) == (base + HUD_STD_STATE_VFN) as u64
        && comp[0x3a] == 2
        && u16::from_le_bytes([comp[0x38], comp[0x39]]) == 0
        && {
            let vis = u32::from_le_bytes(comp[0x34..0x38].try_into().unwrap());
            (vis & 2) != 0 || (vis & 1) == 0
        }
}

/// Whether the HUD component `hash` is shown: its pointer from a
/// snapshot of the manager's table, then its state from snapshots of
/// the component and its vtable (each pointer checked before its copy).
fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let Some(comp) = with_snapshot(entries as usize, count * 16, |table| hud_comp_ptr(table, hash))
        .flatten()
    else {
        return false;
    };
    if !ptr_ok(comp) {
        return false;
    }
    let mut comp_bytes = [0u8; 0x40];
    if !copy_from_title(comp as usize, &mut comp_bytes) {
        return false;
    }
    let vtbl = u64::from_le_bytes(comp_bytes[..8].try_into().unwrap());
    if !ptr_ok(vtbl) {
        return false;
    }
    let mut vtbl_bytes = [0u8; 0x30];
    copy_from_title(vtbl as usize, &mut vtbl_bytes)
        && comp_visible_from(base, &comp_bytes, &vtbl_bytes)
}

/// Whether the title shows its weapon / equipment / radio wheel
/// (`hud_quick_select`), and no pause or shop menu.
pub fn is_radial_wheel_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    // Every title byte below is read through `copy_from_title` snapshots:
    // a missing or moved structure reads as "not shown", never a fault.
    let flag = |rva: usize| title_word::<u8>(base + rva).unwrap_or(1);
    if flag(UI_FRONTEND_ACTIVE) != 0
        || flag(USER_PAUSE) != 0
        || flag(MENU_PAUSE) != 0
        || flag(SYS_PAUSE) != 0
        || title_word::<u64>(base + LOCAL_PLAYER).unwrap_or(0) == 0
    {
        return false;
    }
    if let Some((entries, count)) = hud_table(base) {
        if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
            || hud_comp_visible(base, entries, count, HUD_SHOP_MENU)
        {
            return false;
        }
        return hud_comp_visible(base, entries, count, HUD_QUICK_SELECT);
    }
    false
}

/// Places the look hook when `LARP_MOUSE_CAMERA=direct` and the image is
/// build 1.0.2.1 (its hook's prologue matches).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !*WANTED {
        return;
    }
    let found = bytes(base, LOOK_PULL, LOOK_PULL_PROLOGUE.len());
    if found != LOOK_PULL_PROLOGUE {
        tracing::warn!(
            ?found,
            "mouse camera: the title's look function differs (another build?): the mouse stays on the right stick"
        );
        return;
    }
    let stub = match callhook::after_stub(look_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "mouse camera: no direct camera (after_stub failed)");
            return;
        }
    };
    AFTER.store(stub, Ordering::Relaxed);
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the 8-byte prologue again.
    match unsafe { callhook::hook_entry(base + LOOK_PULL, &LOOK_PULL_PROLOGUE, look_entered) } {
        Ok(()) => tracing::info!(
            at = format_args!("{:#x}", PREFERRED + LOOK_PULL),
            radians_per_count = *CAMERA_SENS,
            "mouse camera: direct 1:1 camera hook installed (LARP_MOUSE_CAMERA=direct)"
        ),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "mouse camera: hook not placed; the mouse stays on the right stick");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HUD_STD_STATE_VFN, comp_visible_from, copy_from_title, hud_comp_ptr, hud_table_from,
        parse_direct_camera,
    };

    /// A null address and a wrapping or non-canonical copy read nothing.
    #[test]
    fn copy_from_title_refuses_null_overflow_and_noncanonical() {
        assert!(!copy_from_title(0, &mut [0u8; 8]));
        assert!(!copy_from_title(usize::MAX - 1, &mut [0u8; 64]));
        assert!(!copy_from_title(0x0000_8000_0000_0000, &mut [0u8; 8]));
    }

    /// The pure snapshot predicates, over synthetic bytes: the manager
    /// table's bounds, the binary search, and the component state.
    #[test]
    fn snapshot_predicates_over_synthetic_bytes() {
        let mut mgr = vec![0u8; 0x30];
        mgr[0x20..0x28].copy_from_slice(&0x0001_0000_u64.to_le_bytes());
        mgr[0x28..0x2a].copy_from_slice(&3u16.to_le_bytes());
        assert_eq!(hud_table_from(&mgr), Some((0x1_0000, 3)));
        mgr[0x28..0x2a].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(hud_table_from(&mgr), None, "zero entries");
        mgr[0x28..0x2a].copy_from_slice(&5000u16.to_le_bytes());
        assert_eq!(hud_table_from(&mgr), None, "too many entries");
        assert_eq!(hud_table_from(&mgr[..16]), None, "short snapshot");

        let mut table = Vec::new();
        for (hash, ptr) in [(10u32, 0x1111u64), (20, 0x2222), (30, 0x3333)] {
            table.extend_from_slice(&hash.to_le_bytes());
            table.extend_from_slice(&[0u8; 4]);
            table.extend_from_slice(&ptr.to_le_bytes());
        }
        assert_eq!(hud_comp_ptr(&table, 20), Some(0x2222));
        assert_eq!(hud_comp_ptr(&table, 10), Some(0x1111));
        assert_eq!(hud_comp_ptr(&table, 30), Some(0x3333));
        assert_eq!(hud_comp_ptr(&table, 15), None);
        assert_eq!(hud_comp_ptr(&table, 99), None);
        assert_eq!(hud_comp_ptr(&[], 10), None);

        let base = 0x1_4000_0000usize;
        let mut comp = vec![0u8; 0x40];
        comp[..8].copy_from_slice(&0x0002_0000_u64.to_le_bytes());
        comp[0x34..0x38].copy_from_slice(&2u32.to_le_bytes());
        comp[0x3a] = 2;
        let mut vtbl = vec![0u8; 0x30];
        vtbl[0x28..0x30].copy_from_slice(&((base + HUD_STD_STATE_VFN) as u64).to_le_bytes());
        assert!(comp_visible_from(base, &comp, &vtbl), "shown component");
        comp[0x34..0x38].copy_from_slice(&1u32.to_le_bytes());
        assert!(!comp_visible_from(base, &comp, &vtbl), "bit 0 alone: hidden");
        comp[0x34..0x38].copy_from_slice(&0u32.to_le_bytes());
        assert!(comp_visible_from(base, &comp, &vtbl), "neither bit: shown");
        comp[0x3a] = 1;
        assert!(!comp_visible_from(base, &comp, &vtbl), "not the std state");
        assert!(!comp_visible_from(base, &comp[..8], &vtbl), "short snapshot");
    }

    #[test]
    fn direct_camera_defaults_on_with_stick_opt_out() {
        assert!(parse_direct_camera(None));
        assert!(parse_direct_camera(Some("")));
        assert!(parse_direct_camera(Some("direct")));
        assert!(parse_direct_camera(Some("1")));
        assert!(parse_direct_camera(Some("native")));
        assert!(!parse_direct_camera(Some("stick")));
        assert!(!parse_direct_camera(Some("emulated")));
        assert!(!parse_direct_camera(Some("0")));
        assert!(!parse_direct_camera(Some("off")));
        assert!(!parse_direct_camera(Some("false")));
        assert!(!parse_direct_camera(Some(" OFF ")));
    }
}
