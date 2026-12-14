//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

use luna_core::LockOrPoison as _;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

#[path = "host/stripes.rs"]
mod stripes;

#[path = "host/memo.rs"]
mod memo;
#[path = "host/nullview.rs"]
mod nullview;
#[path = "host/shifts.rs"]
mod shifts;
#[path = "host/validate.rs"]
mod validate;

pub(crate) use memo::find_in_list;
#[cfg(test)]
use nullview::give_back;
#[cfg(test)]
use nullview::{
    Channels, NULL_SIG_TEX_UAV, NULL_UAV_DIMENSIONS, channels, null_buffer_view_desc, null_desc,
    null_like_desc, null_uav_buffer_desc, null_uav_desc, null_view_desc,
};
use nullview::{
    NullDesc, give_back_many, null_buffer_view, null_desc_of_sig, null_kind_of_sig, null_sig,
    null_uav_buffer_raw, null_uav_format, null_uav_raw_buffer_desc, unordered_format, write_null,
};
pub(super) use nullview::{null_for, null_for_retired, null_view};
pub(crate) use shifts::Shifts;
#[cfg(feature = "diagnostics")]
pub(super) use shifts::shifts_line;
pub(super) use shifts::{ViewAddrs, write_shift, write_view_addr};
use stripes::Stripes;
#[cfg(test)]
use validate::LEGACY_SRV_END;
#[cfg(test)]
use validate::buffer_view_ok_with_limit;
#[cfg(feature = "diagnostics")]
use validate::made_how;
use validate::{
    buffer_format_support, buffer_view_ok, elements_inside, left_null, null_buffer,
    raw_buffer_elements, refusal, typeless_as_float, with_slack,
};

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// [`once!`] at debug level: what is expected and harmless.
macro_rules! once_debug {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::debug!($($arg)*));
    }};

}

#[path = "host/buffer_null.rs"]
pub(crate) mod buffer_null;
#[path = "host/bufferslots.rs"]
mod bufferslots;
#[path = "host/buffersrv.rs"]
mod buffersrv;
#[path = "host/describe.rs"]
mod describe;
#[path = "host/dynamic.rs"]
mod dynamic;
#[path = "host/freerun.rs"]
mod freerun;
#[path = "host/heapview.rs"]
mod heapview;
#[path = "host/init.rs"]
mod init;
#[path = "host/kept.rs"]
mod kept;
#[path = "host/makefrom.rs"]
mod makefrom;
#[path = "host/maker.rs"]
mod maker;
#[path = "host/placed.rs"]
mod placed;
#[path = "host/raw.rs"]
mod raw;
#[path = "host/release.rs"]
mod release;
#[path = "host/remake.rs"]
mod remake;
#[path = "host/stores.rs"]
mod stores;
#[path = "host/texuse.rs"]
mod texuse;
#[path = "host/unmake.rs"]
mod unmake;
#[path = "host/views.rs"]
mod views;

pub(super) use buffersrv::{NotFed, fed_bytes};
pub(super) use maker::make;
pub(crate) use maker::make_uav;
#[cfg(test)]
pub(crate) use placed::placed_uav_desc;
pub(crate) use placed::{placed_texture, placed_uav_desc_words};
pub(crate) use stores::{in_texture, view_words};
pub(crate) use texuse::{TextureSide, TextureUse, texture_use};
pub(crate) use views::{
    buffer_copy, buffer_copy_by, buffer_copy_watched, buffer_range, view_title_address,
};
pub(crate) use views::{srv_desc, uav_desc};
#[cfg(test)]
#[path = "host/free_run_tests.rs"]
mod free_run_tests;

#[repr(align(64))]
struct MadeStripe(Mutex<()>);

/// Compact tag for the null descriptor kind currently resident in a title slot
/// (`0` = non-null or texture-specific null, `1` = null CBV, `2` = null buffer
/// SRV, `3` = null typed buffer UAV of unsigned channels, `4` = default null
/// 2D SRV, `5` = null raw buffer UAV, `6` = null typed buffer UAV of float
/// channels).
const NULL_KIND_OTHER: u8 = 0;
const NULL_KIND_CBV: u8 = 1;
const NULL_KIND_BUF_SRV: u8 = 2;
const NULL_KIND_BUF_UAV: u8 = 3;
const NULL_KIND_DEFAULT_SRV: u8 = 4;
const NULL_KIND_BUF_UAV_RAW: u8 = 5;
const NULL_KIND_BUF_UAV_FLOAT: u8 = 6;

fn null_kind_for(view: &View) -> u8 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            NULL_KIND_BUF_SRV
        }
        View::Placed(true, resource, _) if resource[0] == 1 => null_kind_buf_uav(view),
        View::Unordered(r, _, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            null_kind_buf_uav(view)
        }
        _ => NULL_KIND_OTHER,
    }
}

/// The null kind of a null unordered buffer view: a raw one, a typed one of
/// float channels and a typed one of unsigned channels are different nulls
/// (`null_uav_buffer_desc`).
fn null_kind_buf_uav(view: &View) -> u8 {
    if null_uav_buffer_raw(view) {
        NULL_KIND_BUF_UAV_RAW
    } else if null_uav_format(unordered_format(view)) == DXGI_FORMAT_R32_FLOAT {
        NULL_KIND_BUF_UAV_FLOAT
    } else {
        NULL_KIND_BUF_UAV
    }
}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    /// Its GPU range in bytes (`size * step` at making), for
    /// [`GPU_RANGES`] and its removal on drop.
    gpu_bytes: u64,
    step: u32,
    /// Slots mirroring the title's.
    count: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    sampler: bool,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Protected per slot by the heap's fixed stripe mapping
    /// so all 8 recording threads do not serialize on one global mutex.
    stripes: Stripes,
    made_locks: Box<[MadeStripe]>,
    made: Box<[std::sync::atomic::AtomicU64]>,
    /// Per-slot null descriptor kind (protected by the same stripe)
    /// so repeated `By::Write` buffer views skip redundant `null_for` driver calls.
    null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// The signature of the null descriptor of the slot's last view
    /// ([`null_sig`]), so [`HostHeap::sweep_stale_kept`] writes the null
    /// [`null_for`] would (texture dimension and channel class, buffer view
    /// class, constant view) when it replaces a stale static slot.
    view_null_sig: Box<[std::sync::atomic::AtomicU8]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Vec<Mutex<Option<ID3D12Resource>>>,
    /// Set if any dynamic slot (`>= dynamic_base`) has ever stored a resource in `kept`.
    dynamic_kept: std::sync::atomic::AtomicBool,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset), as a bitset: bit `i` of the words is
    /// slot `i` ([`freerun`]).
    next: Mutex<(u32, Vec<u64>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a taker needs, the search is not made.
    free: std::sync::atomic::AtomicU32,
    /// The shortest run that found no free slots (changed under `next`'s
    /// lock; `u32::MAX`: none). Until a run of that length is free again
    /// a taker of that length or longer is refused without the search;
    /// a give-back resets it only where its freed run reaches it
    /// ([`HostHeap::release`]).
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`luna_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Shadow copy of `strides` in normal RAM so no-op writes skip touching
    /// write-combined GPU memory (avoiding PCIe WC buffer flushes on subsequent locks).
    strides_held: Box<[std::sync::atomic::AtomicU32]>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`luna_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// mapping ([`Shifts`]). Every slot of the heap lies below that count.
    shifts: Option<(u64, std::sync::Arc<Shifts>)>,
    /// View heaps: the title address each host slot's view names, two
    /// dwords a slot (`luna_shader::emit::SLOT_VIEW_ADDR`), written with
    /// the slot's descriptor ([`HostHeap::set_view_address`]): as the
    /// shift table, its GPU address and its mapping ([`ViewAddrs`]).
    view_addrs: Option<(u64, std::sync::Arc<ViewAddrs>)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Mutex<std::collections::BTreeSet<u32>>,
    /// Lock-free 1-bit-per-slot shadow of `buffers` membership so non-buffer
    /// views skip locking `buffers` and `changed`.
    is_buffer: Box<[std::sync::atomic::AtomicU64]>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Mutex<crate::host::FastSet<u32>>,
    /// Diagnostics: per slot (the title's, then the dynamic ones), why the
    /// placed texture view it was last made from reads nothing
    /// (`crate::nullviews`; 0: it reads its texture, or is no such view).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<std::sync::atomic::AtomicU8>,
}

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;

/// Whether a slot's `made` record names a `VIEWS` table entry whose generation
/// has advanced since the slot was written (`descriptor::forget`).
fn is_stale_table_made(made: u64, generations: &[u32]) -> bool {
    if made == 0 || made == REMADE_AWAY {
        return false;
    }
    let i = made as u32;
    let generation = (made >> 32) as u32;
    if (generation >> super::KIND_SHIFT) != 0 {
        return false;
    }
    // Entries beyond our snapshot were created concurrently after it; treat as live.
    generations
        .get(i as usize)
        .is_some_and(|&current| current != generation)
}

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table, or a pass for one.
    Draw,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it. Throttled to one driver query per title frame process-wide (and
/// sticky once gone): bind-time polls ask per draw on every recording
/// thread, and an unthrottled `GetDeviceRemovedReason` per ask serializes
/// on the DXGI runtime and starves submissions.
pub(crate) fn device_removed() -> Option<String> {
    static REMOVED: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if let Some(why) = REMOVED.get() {
        return Some(why.clone());
    }
    static CLAIMED_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let frame = crate::frame::current().saturating_add(1);
    let last = CLAIMED_FRAME.load(std::sync::atomic::Ordering::Relaxed);
    if last == frame {
        return None;
    }
    // One querier per frame: losers of the claim return unqueried
    // instead of bursting the driver query in an 8-thread race.
    if CLAIMED_FRAME
        .compare_exchange(
            last,
            frame,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        )
        .is_err()
    {
        return None;
    }
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    match reason.err() {
        Some(e) => {
            let _ = REMOVED.set(e.to_string());
            REMOVED.get().cloned()
        }
        None => None,
    }
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Slots of a view heap the title gave back to its pool
/// ([`HostHeap::buffer_slot_freed`]), and those of them that held a buffer
/// view, since the last frame-rate line.
pub(crate) static FREED_SLOTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = view_elements(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// What else the table of strides says of a typed buffer view of an integer
/// format (`luna_shader::emit::VIEW_INTEGER`, `VIEW_SIGNED`), OR'ed into
/// the stride; 0 for any other view. (VIctory 4243a96a, by cool_fox
/// 9a6c829d6.)
fn view_kind(view: &View) -> u32 {
    use luna_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match view_elements(view) {
        // R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R10G10B10A2,
        // R8G8B8A8, R16G16, R32, R8G8, R16, R8: UINT, then SINT.
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => {
            VIEW_INTEGER | VIEW_SIGNED
        }
        _ => 0,
    }
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
                d.Format.0 as u32,
            )
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
                d.Format.0 as u32,
            )
        }
    })
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock_or_poison();
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!(
                "{:#x} past its end (slot {})",
                va - start - bytes,
                (va - start) / step
            )
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

impl Drop for HostHeap {
    fn drop(&mut self) {
        let mine = (self.gpu, self.gpu_bytes, u64::from(self.step), self.sampler);
        let mut ranges = GPU_RANGES.lock_or_poison();
        if let Some(at) = ranges.iter().position(|&r| r == mine) {
            ranges.remove(at);
        }
    }
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus the lists' slots ([`SINGLES`],
/// [`STAGED`]) fits, and the last slot is the null slot every view index at
/// or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
/// The descriptor-stripe mode (`LARP_DESCRIPTOR_STRIPES`), read once per
/// process: heap creation used to re-read the environment (two lookups with
/// the legacy-prefix fallback) per heap. Default 2 (hashed, 16384 locks:
/// a standalone lock benchmark measured ~0 contended try-locks
/// in mode 2 vs mode 0's tens of thousands on strided patterns); 0 keeps the
/// original 64 low-bit locks, 1 hashes into 1024. An unrecognized or
/// non-Unicode value falls back to 0, the original mapping.
fn stripes_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match luna_core::config::env_var_result("DESCRIPTOR_STRIPES") {
            Err(std::env::VarError::NotPresent) => 2,
            Ok(v) => match v.trim() {
                "0" => 0,
                "1" => 1,
                "2" => 2,
                _ => 0,
            },
            Err(std::env::VarError::NotUnicode(_)) => 0,
        },
    )
}

pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let missing_wide_variants = crate::shader_replace::missing_wide_variants();
        let views = if missing_wide_variants == 0 && fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            missing_wide_variants,
            "host view heaps: hold {views} views, view indices are clamped to the null slot at the end from the first \
             shader on"
        );
        luna_shader::emit::set_view_heap_limit(views - 1);
        let end = title_end(views);
        tracing::debug!(
            title_slots = end,
            "descriptor tables as lists of view slots: the title's slots end at {end}, a null slot; {SINGLES} single \
             slots and {STAGED} staged views follow"
        );
        luna_shader::emit::set_view_title_limit(end);
    });
}

/// The dynamic slots of a view heap: single slots a list takes for a constant view or a view that is not
/// staged, the views of the scratch chunks that hold lists, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
const SINGLES: u32 = 1 << 17;

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
const STAGED: u32 = 1 << 18;

/// Where the title's slots end in a host view heap of
/// `size` slots whose last one is null. The slot there is null too, what
/// an index a shader computes into the heap past the title's reads
/// (`luna_shader::emit::set_view_title_limit`); the single slots and
/// the staged views follow it.
pub(super) fn title_end(size: u32) -> u32 {
    size.saturating_sub(2 + SINGLES + STAGED)
}

/// Diagnostics: the highest title slot a device call wrote (plus one; 0:
/// none), and the writes at or past the host's title slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Load-before-store monotonic max so multi-threaded recording paths hit a
/// shared L1 read and only issue an atomic RMW when a new high-water mark is
/// reached.
#[inline]
fn raise_max_u32(slot: &std::sync::atomic::AtomicU32, val: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if val > slot.load(Relaxed) {
        slot.fetch_max(val, Relaxed);
    }
}

/// Lock-free telemetry for shader-visible view heaps across all builds
/// (including non-`diagnostics` releases), measuring title-slot high-water
/// marks, clamped writes/draws past `title_end` (NVIDIA 1M portable cap,
/// #4456), and actual `SINGLES` peak occupancy.
struct ViewHeapUsage {
    requested: std::sync::atomic::AtomicU32,
    limit: std::sync::atomic::AtomicU32,
    singles_total: std::sync::atomic::AtomicU32,
    highest_write_plus1: std::sync::atomic::AtomicU32,
    highest_draw_plus1: std::sync::atomic::AtomicU32,
    highest_clamped_plus1: std::sync::atomic::AtomicU32,
    clamped_writes: std::sync::atomic::AtomicU64,
    clamped_draws: std::sync::atomic::AtomicU64,
    singles_peak_used: std::sync::atomic::AtomicU32,
    singles_refused: std::sync::atomic::AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ViewHeapUsageSnapshot {
    requested: u32,
    limit: u32,
    singles_total: u32,
    highest_write: Option<u32>,
    highest_draw: Option<u32>,
    highest_clamped: Option<u32>,
    clamped_writes: u64,
    clamped_draws: u64,
    singles_peak_used: u32,
    singles_refused: u64,
}

impl ViewHeapUsage {
    const fn new() -> Self {
        use std::sync::atomic::{AtomicU32, AtomicU64};
        Self {
            requested: AtomicU32::new(0),
            limit: AtomicU32::new(0),
            singles_total: AtomicU32::new(0),
            highest_write_plus1: AtomicU32::new(0),
            highest_draw_plus1: AtomicU32::new(0),
            highest_clamped_plus1: AtomicU32::new(0),
            clamped_writes: AtomicU64::new(0),
            clamped_draws: AtomicU64::new(0),
            singles_peak_used: AtomicU32::new(0),
            singles_refused: AtomicU64::new(0),
        }
    }

    fn record_heap(&self, requested: u32, limit: u32, singles_total: u32) {
        raise_max_u32(&self.requested, requested);
        raise_max_u32(&self.limit, limit);
        raise_max_u32(&self.singles_total, singles_total);
    }

    #[inline]
    fn record_mirror(&self, index: u32, limit: u32, for_draw: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let slot_plus1 = index.saturating_add(1);
        if for_draw {
            raise_max_u32(&self.highest_draw_plus1, slot_plus1);
        } else {
            raise_max_u32(&self.highest_write_plus1, slot_plus1);
        }
        if index >= limit {
            raise_max_u32(&self.highest_clamped_plus1, slot_plus1);
            if for_draw {
                self.clamped_draws.fetch_add(1, Relaxed);
            } else {
                self.clamped_writes.fetch_add(1, Relaxed);
            }
        }
    }

    #[inline]
    fn record_singles_used(&self, used: u32) {
        raise_max_u32(&self.singles_peak_used, used);
    }

    #[inline]
    fn record_singles_refused(&self) {
        self.singles_refused
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn snapshot(&self) -> ViewHeapUsageSnapshot {
        use std::sync::atomic::Ordering::Relaxed;
        ViewHeapUsageSnapshot {
            requested: self.requested.load(Relaxed),
            limit: self.limit.load(Relaxed),
            singles_total: self.singles_total.load(Relaxed),
            highest_write: self.highest_write_plus1.load(Relaxed).checked_sub(1),
            highest_draw: self.highest_draw_plus1.load(Relaxed).checked_sub(1),
            highest_clamped: self.highest_clamped_plus1.load(Relaxed).checked_sub(1),
            clamped_writes: self.clamped_writes.load(Relaxed),
            clamped_draws: self.clamped_draws.load(Relaxed),
            singles_peak_used: self.singles_peak_used.load(Relaxed),
            singles_refused: self.singles_refused.load(Relaxed),
        }
    }
}

static VIEW_HEAP_USAGE: ViewHeapUsage = ViewHeapUsage::new();

fn format_opt_slot(slot: Option<u32>) -> String {
    slot.map_or_else(|| "none".to_owned(), |s| s.to_string())
}

fn format_usage_line(
    s: ViewHeapUsageSnapshot,
    staged: Option<super::stage::RegionUsage>,
) -> String {
    let singles_pct = if s.singles_total > 0 {
        f64::from(s.singles_peak_used) * 100.0 / f64::from(s.singles_total)
    } else {
        0.0
    };
    let staged_part = match staged {
        Some(st) => {
            let pct = if st.slots > 0 {
                f64::from(st.handed_out) * 100.0 / f64::from(st.slots)
            } else {
                0.0
            };
            let live = match st.free_list {
                Some(free) => format!("live ~{}", st.handed_out.saturating_sub(free)),
                None => "live n/a".to_owned(),
            };
            format!(
                "staged handed out {} of {} ({pct:.1}%, {live}, full {})",
                st.handed_out, st.slots, st.full_fallbacks
            )
        }
        None => "staged unavailable".to_owned(),
    };
    format!(
        "view heap: title slots highest write {} / draw {} of {} (requested {}; clamped: {} writes, {} draws, max {}); \
         singles peak {} of {} ({singles_pct:.1}%, refused {}); {staged_part}",
        format_opt_slot(s.highest_write),
        format_opt_slot(s.highest_draw),
        s.limit,
        s.requested,
        s.clamped_writes,
        s.clamped_draws,
        format_opt_slot(s.highest_clamped),
        s.singles_peak_used,
        s.singles_total,
        s.singles_refused,
    )
}

/// Logs shader-visible view heap headroom and clamp telemetry once a minute in
/// all builds.
pub(crate) fn usage_line() {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !super::viewsmeta::due(&NEXT, crate::host::now_ms(), 60_000) {
        return;
    }
    let snap = VIEW_HEAP_USAGE.snapshot();
    if snap.requested == 0 {
        return;
    }
    let text = format_usage_line(snap, super::stage::region_usage());
    tracing::info!("{text}");
}

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
const SAMPLERS: u32 = 2048;

/// Diagnostics: what recording a draw's table entries costs, per frame
/// ([`drawstat::line`]). Counted on the recording thread with no shared
/// write (a thread's counts join the totals every 256 binds,
/// [`drawstat::flush`]: a list's tables are given back on another thread);
/// times are processor ticks, two reads a span, so that the counting does
/// not show in the frame time.
#[cfg(feature = "diagnostics")]
#[path = "host/drawstat.rs"]
pub(crate) mod drawstat;

/// Diagnostics builds: at every use of a
/// staged view's kept [`TextureUse`], it is compared with the one a use
/// finds now ([`texture_use`]); differences counted (`drawstat`), the first
/// few said. What a use finds now is asked as a use asks: the host copy of
/// a texture the kept one does not name is made if it is not yet, as the
/// use would have made it without the kept one.
#[cfg(feature = "diagnostics")]
#[path = "host/texture_check.rs"]
pub(crate) mod texture_check;

#[cfg(test)]
#[path = "host/tests.rs"]
mod tests;
