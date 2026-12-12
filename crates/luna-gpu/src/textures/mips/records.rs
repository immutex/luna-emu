use super::counts::*;
use super::detile::*;
use super::handles::*;
use super::kept::*;
use super::landed::*;
use super::notes::*;
use super::ops::*;
use super::store::*;
use super::types::*;
use super::*;

const MIN_MAX_TEX_DIM: u32 = 64;

fn parse_max_tex_dim(raw: &str) -> u32 {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "0" | "off" | "none" | "unlimited" | "uncapped"
        )
    {
        return 0;
    }
    trimmed
        .parse::<u32>()
        .ok()
        .filter(|&v| v > 0)
        .map_or(0, |v| v.max(MIN_MAX_TEX_DIM))
}

/// Optional explicit streamed mip dimension ceiling (`LARP_MAX_TEX_DIM`, off by default).
fn env_max_tex_dim() -> u32 {
    static MAX: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let cap = luna_core::config::env_var("MAX_TEX_DIM")
            .as_deref()
            .map_or(0, parse_max_tex_dim);
        if cap > 0 {
            tracing::info!(
                max_dim = cap,
                "mip handles: opted into streamed mip dimension cap (LARP_MAX_TEX_DIM={cap})"
            );
        }
        cap
    })
}

/// The tighter non-zero cap of explicit `LARP_MAX_TEX_DIM` and the dynamic
/// VRAM pressure governor's cap.
fn combine_max_tex_dim(env_cap: u32, auto_cap: u32) -> u32 {
    match (env_cap, auto_cap) {
        (0, 0) => 0,
        (0, auto_cap) => auto_cap,
        (env_cap, 0) => env_cap,
        (env_cap, auto_cap) => env_cap.min(auto_cap),
    }
}

/// Active streamed mip dimension ceiling combining `LARP_MAX_TEX_DIM` and
/// the dynamic VRAM pressure governor.
fn max_tex_dim() -> u32 {
    combine_max_tex_dim(env_max_tex_dim(), crate::cardmem::auto_max_tex_dim())
}

/// The starting mip level clamped so the texture at it fits `max_dim` in
/// both dimensions (`requested_first` unchanged when uncapped or exempt:
/// cpu-read, shifted, 3D, or single-mip textures).
#[allow(clippy::too_many_arguments)]
fn clamped_first_mip(
    width: u32,
    height: u32,
    mips: u32,
    requested_first: u32,
    max_dim: u32,
    cpu_read: bool,
    shifted: bool,
    is_3d: bool,
) -> u32 {
    if max_dim == 0 || cpu_read || shifted || is_3d || mips <= 1 {
        return requested_first;
    }
    let mut first = requested_first.min(mips.saturating_sub(1));
    while first + 1 < mips {
        let w = width.checked_shr(first).unwrap_or(0).max(1);
        let h = height.checked_shr(first).unwrap_or(0).max(1);
        if w <= max_dim && h <= max_dim {
            break;
        }
        first += 1;
    }
    first
}

fn effective_first_with_cap(r: &Record, requested_first: u32, max_dim: u32) -> u32 {
    if max_dim == 0 {
        return requested_first;
    }
    let Some(shape) = crate::texevents::handle_shape(&r.key, 0) else {
        return requested_first;
    };
    let d = &shape.layout().desc;
    clamped_first_mip(
        d.width,
        d.height,
        d.mips,
        requested_first,
        max_dim,
        r.range.cpu_read,
        r.range.shifted,
        d.dimension == luna_formats::texture::Dimension::Tex3d,
    )
}

/// Opens a change of `r` to the levels from `first` on, bringing `new`:
/// with the store's texture of its name if it has one (no read), else a
/// texture of its own. Returns the newly allocated (non-found) `Hosted` so
/// callers that will not run a storage read (mip shrinks) can pre-create its
/// host texture outside `with_mips` instead of stalling `mips_send`.
pub(super) fn open_change(
    store: &mut Store,
    r: &mut Record,
    first: u32,
    new: (u32, u32),
    capped: bool,
) -> Option<Arc<Hosted>> {
    let shape = crate::texevents::handle_shape(&r.key, first);
    let name = r.range.content.filter(|_| !r.range.cpu_read).map(|c| Name {
        path: c.path,
        index: c.index,
        first,
    });
    let found = match (&shape, name) {
        (Some(_), Some(name)) => store.find(name, &r.key, r.range.texinfo),
        _ => None,
    };
    let (hosted, found, found_hashes) = match found {
        Some((hosted, hashes)) => (Some(hosted), true, hashes),
        None => (shape.as_deref().and_then(Hosted::for_handle), false, None),
    };
    // The caller queues `fresh` with the maker thread after dropping the
    // MIPS lock (`hand_out`, `set_levels`): queuing held two locks.
    let fresh = (!found).then(|| hosted.clone()).flatten();
    if shape.is_none() {
        premise(PLACE, || {
            format!(
                "the layout library knows no console layout of texinfo {:#x}'s description (class {:#x}): its levels \
                 are not uploaded",
                r.range.texinfo, r.range.class
            )
        });
    }
    let id = r.next_change;
    r.next_change += 1;
    r.changes.push_back(Change {
        id,
        first,
        new,
        capped,
        shape,
        hosted,
        open: 0,
        issued: false,
        read_failed: false,
        done: BTreeSet::new(),
        cpu_slices: BTreeMap::new(),
        name,
        found,
        found_hashes,
        hashes: Hashes::new(),
    });
    fresh
}

/// The levels of `r`'s description.
pub(super) fn levels_of(r: &Record) -> u32 {
    crate::texevents::handle_shape(&r.key, 0).map_or(0, |s| s.layout().desc.mips)
}

/// A handle for `range`, with a host texture of its levels being filled: the
/// change is open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    let (handle, fresh) = with_mips(|m| hand_out_in(m, range, max_tex_dim()));
    if let Some(hosted) = fresh {
        super::workers::make_soon(hosted);
    }
    handle
}

fn hand_out_in(m: &mut Mips, range: &Range, max_dim: u32) -> (u64, Option<Arc<Hosted>>) {
    add(
        if range.kind == Kind::Whole {
            HANDED_WHOLE
        } else {
            HANDED_IN_PLACE
        },
        1,
    );
    let key = crate::resource::placed_desc_key(&range.desc);
    if range.content.is_none() && !range.cpu_read {
        let texinfo = range.texinfo;
        premise(KEPT_UNNAMED, || {
            format!("texinfo {texinfo:#x} handed out with no name: its textures are not kept")
        });
    }
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_hashes: None,
        requested_target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_image: None,
        loaded: None,
    };
    let mips = levels_of(&record);
    let first = effective_first_with_cap(&record, range.first, max_dim);
    let capped = first > range.first;
    let fresh = open_change(
        &mut m.store,
        &mut record,
        first,
        (first, mips.max(first)),
        capped,
    );
    let handle = insert(m, record);
    if handle != HANDLE {
        crate::texevents::handle_created(handle);
    }
    (handle, fresh)
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
pub(super) fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.slots.len() < 1 << INDEX_BITS => {
            m.slots.push(Slot {
                generation: 1,
                record: None,
            });
            m.slots.len() as u32 - 1
        }
        None => {
            premise(UNKNOWN, || {
                "every handle index is in use: a handle of no record is handed out".into()
            });
            let_go(&mut m.store, &record);
            return HANDLE;
        }
    };
    let slot = &mut m.slots[index as usize];
    slot.record = Some(record);
    handle_of(index, slot.generation)
}

/// The record of a mip handle, or the premise its use breaks ([`record`]'s,
/// or [`OTHER_KIND`] for a loaded handle).
pub(super) fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record(m, handle).and_then(|r| {
        if r.loaded.is_some() {
            Err(OTHER_KIND)
        } else {
            Ok(r)
        }
    })
}

/// `handle`'s record goes and its index is free: a handle used from now on
/// names no record. Its registry entry leaves with it
/// (`crate::texevents::handle_released`, under the handles' lock: a change
/// that completes on a worker finds the record gone, and shows nothing at
/// the handle again).
pub(super) fn free(m: &mut Mips, handle: u64) {
    let Some((index, _)) = parts(handle) else {
        return;
    };
    let Some(slot) = m.slots.get_mut(index as usize) else {
        return;
    };
    slot.record = None;
    slot.generation = slot.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    crate::texevents::handle_released(handle);
}

/// The in-place handle's level set becomes the levels from `first` on
/// (fewer than it holds: a growth, whose new levels' reads follow; more: a
/// drop, with no read). The change is open until [`issued`]; the handle
/// shows its levels as before until the change is resolved. A change may be
/// opened while an earlier one of the handle still waits for its reads: they
/// resolve in the order they were opened. Returns the exclusive end of the
/// mip interval to read, or `None` if the handle is invalid.
pub fn set_levels(handle: u64, first: u32) -> Option<u32> {
    let (end, fresh, precreate) = with_mips(|m| set_levels_in(m, handle, first, max_tex_dim()));
    if let Some(hosted) = fresh {
        super::workers::make_soon(hosted.clone());
        if precreate {
            let _ = hosted.texture(crate::texevents::Maker::Thread);
        }
    }
    end
}

/// The level set in play before a new change: the last queued change's
/// first level (only if it succeeds can it supply the next change's
/// inherited levels), else the level set actually shown, else every
/// level there is.
fn before_of(r: &Record, all: impl FnOnce() -> u32) -> u32 {
    r.changes
        .back()
        .map(|c| c.first)
        .or_else(|| r.shown.as_ref().map(|(first, ..)| *first))
        .unwrap_or_else(all)
}

fn set_levels_in(
    m: &mut Mips,
    handle: u64,
    requested: u32,
    max_dim: u32,
) -> (Option<u32>, Option<Arc<Hosted>>, bool) {
    if let Err(kind) = mip_record(m, handle).map(|_| ()) {
        premise(kind, || format!("set_levels({handle:#x}, {requested})"));
        return (None, None, false);
    }
    let Some(r) = record_in(&mut m.slots, handle).ok() else {
        return (None, None, false);
    };
    let prev_requested = r.requested_target;
    let before = before_of(r, || levels_of(r));
    let mut first = effective_first_with_cap(r, requested, max_dim);
    // Keep any unread gap `[prev_requested, before)` closed if the cap later
    // relaxes: the title assumes `[prev_requested, mips)` is already resident
    // and will not read `[prev_requested, before)`.
    if prev_requested < before && first < before {
        first = before;
    }
    r.requested_target = requested;
    let capped = first > requested;
    add(if first < before { GROWN } else { SHRUNK }, 1);
    let end = before.max(first);
    let fresh = open_change(&mut m.store, r, first, (first, end), capped);
    // Shrinks issue no storage reads (`read_done` never runs), so pre-create
    // the host texture outside `with_mips` instead of stalling `mips_send`;
    // the caller also queues every fresh texture with the maker thread.
    (Some(end), fresh, requested >= before)
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose texture was found in the store (but with
/// [`kept_check`], which reads it to compare). A handle not known reads, as
/// before ([`read_into`] counts it).
pub fn wants_reads(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => kept_check() || !r.changes.back().is_some_and(|c| !c.issued && c.found),
        Err(_) => true,
    })
}

/// The front end made no read of `len` bytes for a change answered from
/// the store (counted).
pub fn not_read(len: u64) {
    add(READS_SAVED, 1);
    add(READ_BYTES_SAVED, len);
}

/// The destination of one read of the handle's open change: real memory of
/// `len` bytes, for the bytes the title's memory held from `offset` (from
/// the value of the memory field) on. The title's read is issued with this
/// address; the bytes that land in it are this module's. Never null: for a
/// handle not known, or with no open change, the bytes are dropped when they
/// have landed (counted, said once).
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    add(READS, 1);
    add(READ_BYTES, len);
    with_mips(|m| {
        let mut check = None;
        let change = match mip_record(m, handle) {
            Err(kind) => {
                premise(kind, || {
                    format!("read_into({handle:#x}, {offset:#x}, {len:#x})")
                });
                None
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    premise(PLACE, || {
                        format!(
                            "a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes"
                        )
                    });
                }
                let (key, kind, shifted) = (r.key, r.range.kind, r.range.shifted);
                match r.changes.back_mut().filter(|c| !c.issued) {
                    // A change answered from the store: read only for the
                    // check, which the change does not wait for.
                    Some(c) if c.found => {
                        if let (true, Some(name), Some(shape), Some(hosted)) =
                            (kept_check(), c.name, c.shape.clone(), c.hosted.clone())
                        {
                            check = Some(Box::new(Check {
                                name,
                                key,
                                kind,
                                shifted,
                                first: c.first,
                                new: c.new,
                                shape,
                                hosted,
                                expected: c.found_hashes.clone(),
                            }));
                        } else {
                            premise(KEPT_READ, || {
                                format!(
                                    "read_into({handle:#x}, {offset:#x}, {len:#x}) of a change answered from the store"
                                )
                            });
                        }
                        None
                    }
                    Some(c) => {
                        c.open += 1;
                        Some(c.id)
                    }
                    None => {
                        premise(NO_CHANGE, || {
                            format!(
                                "read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open"
                            )
                        });
                        None
                    }
                }
            }
        };
        let memory = Memory::zeroed(len as usize);
        let at = memory.at;
        m.buffers.insert(
            at as usize,
            Buffer {
                handle,
                change,
                offset,
                memory,
                landed: BTreeMap::new(),
                covered: 0,
                failed: false,
                check,
            },
        );
        BUFFERS.fetch_add(1, Relaxed);
        at
    })
}

/// Every read of the handle's open change has been asked for
/// ([`read_into`]): the change is complete when they have all landed, at
/// once if there is none.
pub fn issued(handle: u64) {
    with_mips(|m| {
        if let Err(kind) = mip_record(m, handle).map(|_| ()) {
            return premise(kind, || format!("issued({handle:#x})"));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else {
            return;
        };
        match r.changes.iter_mut().rev().find(|c| !c.issued) {
            Some(c) => c.issued = true,
            None => {
                return premise(NO_CHANGE, || {
                    format!("issued({handle:#x}) with no change open")
                });
            }
        }
        advance(&mut m.store, handle, r);
    });
}

/// Whether a read into the handle is still to land (the title's question
/// before it releases or drops: `tex_mip_release_ready_q`,
/// `tex_mip_drop_ready_q` are true when this is false).
pub fn reads_pending(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// The handle is the title's no longer. Its texture is freed when no
/// submission in flight can read it and no slot shows it.
pub fn release(handle: u64) {
    with_mips(|m| {
        let pending = match mip_record(m, handle) {
            Ok(r) => r.changes.iter().any(|c| c.open > 0),
            Err(kind) => return premise(kind, || format!("release({handle:#x})")),
        };
        if pending {
            premise(UNLANDED, || {
                format!(
                    "handle {handle:#x} released with reads still to land (dropped as they land)"
                )
            });
        }
        add(RELEASED, 1);
        if let Ok(r) = record_in(&mut m.slots, handle) {
            let_go(&mut m.store, r);
        }
        free(m, handle);
    });
}

#[cfg(test)]
mod max_tex_dim_tests {
    use super::{Content, Kind, Range, Record, issued, record_in, release, wants_reads, with_mips};
    use super::{
        before_of, clamped_first_mip, combine_max_tex_dim, hand_out_in, parse_max_tex_dim,
        set_levels_in,
    };

    #[test]
    fn parse_max_tex_dim_values() {
        assert_eq!(parse_max_tex_dim("0"), 0);
        assert_eq!(parse_max_tex_dim("off"), 0);
        assert_eq!(parse_max_tex_dim("uncapped"), 0);
        assert_eq!(parse_max_tex_dim(""), 0);
        assert_eq!(parse_max_tex_dim("2048"), 2048);
        assert_eq!(parse_max_tex_dim(" 1024 "), 1024);
        assert_eq!(parse_max_tex_dim("512"), 512);
        assert_eq!(parse_max_tex_dim("16"), 64);
        assert_eq!(parse_max_tex_dim("junk"), 0);
    }

    #[test]
    fn combine_takes_the_tighter_nonzero_cap() {
        assert_eq!(combine_max_tex_dim(0, 0), 0);
        assert_eq!(combine_max_tex_dim(0, 1024), 1024);
        assert_eq!(combine_max_tex_dim(2048, 0), 2048);
        assert_eq!(combine_max_tex_dim(2048, 1024), 1024);
        assert_eq!(combine_max_tex_dim(512, 2048), 512);
    }

    #[test]
    fn clamped_first_mip_walks_down_until_the_texture_fits() {
        // 4096x2048, 12 mips: cap 2048 -> level 1 (2048x1024); cap 512 -> level 3 (512x256).
        assert_eq!(
            clamped_first_mip(4096, 2048, 12, 0, 2048, false, false, false),
            1
        );
        assert_eq!(
            clamped_first_mip(4096, 2048, 12, 0, 512, false, false, false),
            3
        );
        // Already fits: unchanged. Requested level kept when deeper than the cap needs.
        assert_eq!(
            clamped_first_mip(1024, 1024, 11, 0, 2048, false, false, false),
            0
        );
        assert_eq!(
            clamped_first_mip(4096, 2048, 12, 2, 2048, false, false, false),
            2
        );
        // Never past the last level.
        assert_eq!(
            clamped_first_mip(4096, 4096, 4, 0, 64, false, false, false),
            3
        );
    }

    #[test]
    fn clamped_first_mip_exemptions() {
        // Uncapped, cpu-read, shifted, 3D and single-mip textures keep the request.
        assert_eq!(
            clamped_first_mip(4096, 4096, 12, 0, 0, false, false, false),
            0
        );
        assert_eq!(
            clamped_first_mip(4096, 4096, 12, 0, 512, true, false, false),
            0
        );
        assert_eq!(
            clamped_first_mip(4096, 4096, 12, 0, 512, false, true, false),
            0
        );
        assert_eq!(
            clamped_first_mip(4096, 4096, 12, 0, 512, false, false, true),
            0
        );
        assert_eq!(
            clamped_first_mip(4096, 4096, 1, 0, 512, false, false, false),
            0
        );
    }

    /// The level set in play (the `target` these tests asserted before it
    /// was removed): [`before_of`] with no levels known.
    fn target_of(r: &Record) -> u32 {
        before_of(r, || 0)
    }

    fn test_range_4k_bc7_inplace(
        first: u32,
        path: u32,
        index: u32,
    ) -> (Range, luna_formats::texture::Layout) {
        use luna_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC7_UNORM;

        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 4096,
            height: 4096,
            depth: 1,
            mips: 13,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .expect("4096x4096 BC7 13-mip layout");
        let mut desc = [0u32; 14];
        desc[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        desc[4] = 4096;
        desc[6] = 4096;
        desc[7] = (13 << 16) | 1;
        desc[8] = DXGI_FORMAT_BC7_UNORM.0 as u32;
        desc[9] = 1;
        desc[11] = 0x100 | Swizzle::SW_64KB_S.0;
        let range = Range {
            kind: Kind::InPlace,
            texinfo: 0x1000,
            class: 0x2000,
            desc,
            first,
            size: layout.size,
            cpu_read: false,
            shifted: false,
            content: Some(Content { path, index }),
        };
        (range, layout)
    }

    fn simulate_title_read(
        handle: u64,
        layout: &luna_formats::texture::Layout,
        read_levels: std::ops::Range<u32>,
    ) {
        if read_levels.is_empty() || !wants_reads(handle) {
            return;
        }
        with_mips(|m| {
            let r = record_in(&mut m.slots, handle).expect("live record");
            let c = r.changes.back_mut().expect("open change");
            if c.found || c.new.0 >= c.new.1 {
                return;
            }
            for level in
                c.new.0.max(read_levels.start)..c.new.1.min(read_levels.end).min(layout.desc.mips)
            {
                c.done.insert((level, 0));
            }
        });
    }

    #[test]
    fn inplace_growth_stays_clamped_across_cap_recovery_until_unread_gap_closes() {
        for (i, recovered_cap) in [2048u32, 0u32].into_iter().enumerate() {
            let (range, layout) = test_range_4k_bc7_inplace(1, 0xdead_1000 + i as u32, 1);
            let (handle, _) = with_mips(|m| hand_out_in(m, &range, 1024));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(target_of(r), 2);
                assert_eq!(r.requested_target, 1);
                let c = r.changes.back().expect("initial change");
                assert_eq!(c.first, 2);
                assert_eq!(c.new, (2, 13));
                assert!(c.capped);
            });
            simulate_title_read(handle, &layout, 1..13);
            issued(handle);
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                if let Some((shown_first, ..)) = &r.shown {
                    assert_eq!(*shown_first, 2);
                }
            });

            // Governor recovers (`1024 -> 2048` or `1024 -> 0`), title grows `1 -> 0`
            // reading ONLY mip 0 while assuming mip 1 was already resident.
            with_mips(|m| set_levels_in(m, handle, 0, recovered_cap));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(
                    target_of(r),
                    2,
                    "must stay clamped at mip 2 while unread gap [1, 2) exists"
                );
                assert_eq!(r.requested_target, 0);
                let c = r.changes.back().expect("growth change");
                assert_eq!(c.first, 2);
                assert_eq!(c.new, (2, 2));
                assert!(c.capped);
            });
            simulate_title_read(handle, &layout, 0..1);
            issued(handle);
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                if let Some((shown_first, ..)) = &r.shown {
                    assert_eq!(*shown_first, 2, "must never install uninitialized mip 1");
                }
            });

            // Title drops `0 -> 2` (zero reads), closing the unread gap (`requested_target == target == 2`).
            with_mips(|m| set_levels_in(m, handle, 2, recovered_cap));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(target_of(r), 2);
                assert_eq!(r.requested_target, 2);
                let c = r.changes.back().expect("drop change");
                assert_eq!(c.first, 2);
                assert_eq!(c.new, (2, 2));
                assert!(!c.capped);
            });
            issued(handle);

            // Now growing `2 -> 0` resumes normally (`(1, 2)` under 2048, `(0, 2)` under 0).
            let expected_first = if recovered_cap == 2048 { 1 } else { 0 };
            with_mips(|m| set_levels_in(m, handle, 0, recovered_cap));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(target_of(r), expected_first);
                assert_eq!(r.requested_target, 0);
                let c = r.changes.back().expect("resumed growth change");
                assert_eq!(c.first, expected_first);
                assert_eq!(c.new, (expected_first, 2));
                assert_eq!(c.capped, expected_first > 0);
            });
            simulate_title_read(handle, &layout, 0..2);
            issued(handle);
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                if let Some((shown_first, ..)) = &r.shown {
                    assert_eq!(*shown_first, expected_first);
                }
            });

            release(handle);
        }
    }

    #[test]
    fn inplace_drop_after_cap_recovery_never_expands_into_unread_mips() {
        for (i, recovered_cap) in [2048u32, 0u32].into_iter().enumerate() {
            let (range, layout) = test_range_4k_bc7_inplace(0, 0xdead_2000 + i as u32, 1);
            let (handle, _) = with_mips(|m| hand_out_in(m, &range, 1024));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(target_of(r), 2);
                assert_eq!(r.requested_target, 0);
                let c = r.changes.back().expect("initial change");
                assert_eq!(c.first, 2);
                assert_eq!(c.new, (2, 13));
                assert!(c.capped);
            });
            simulate_title_read(handle, &layout, 0..13);
            issued(handle);

            // Governor recovers (`1024 -> 2048` or `1024 -> 0`), title drops `0 -> 1` with 0 reads.
            with_mips(|m| set_levels_in(m, handle, 1, recovered_cap));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(
                    target_of(r),
                    2,
                    "drop 0 -> 1 must NEVER expand into unread mip 1"
                );
                assert_eq!(r.requested_target, 1);
                let c = r.changes.back().expect("drop change");
                assert_eq!(c.first, 2);
                assert_eq!(c.new, (2, 2));
                assert!(c.capped);
                assert_eq!(c.open, 0);
            });
            issued(handle);
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert!(r.changes.is_empty());
                assert_eq!(target_of(r), 2);
                assert_eq!(r.requested_target, 1);
                if let Some((shown_first, ..)) = &r.shown {
                    assert_eq!(
                        *shown_first, 2,
                        "must not install 2048x2048 texture with blank mip 1"
                    );
                }
            });

            // A subsequent `1 -> 0` growth while mip 1 is still unread also stays clamped at 2.
            with_mips(|m| set_levels_in(m, handle, 0, recovered_cap));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(target_of(r), 2);
                assert_eq!(r.requested_target, 0);
                let c = r.changes.back().expect("clamped growth change");
                assert_eq!(c.first, 2);
                assert_eq!(c.new, (2, 2));
                assert!(c.capped);
            });
            simulate_title_read(handle, &layout, 0..1);
            issued(handle);

            // Dropping `0 -> 2` closes the unread gap so later growths can safely restore mips.
            with_mips(|m| set_levels_in(m, handle, 2, recovered_cap));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(target_of(r), 2);
                assert_eq!(r.requested_target, 2);
                let c = r.changes.back().expect("gap-closing drop");
                assert_eq!(c.first, 2);
                assert_eq!(c.new, (2, 2));
                assert!(!c.capped);
            });
            issued(handle);

            with_mips(|m| set_levels_in(m, handle, 1, recovered_cap));
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                assert_eq!(target_of(r), 1);
                assert_eq!(r.requested_target, 1);
                let c = r.changes.back().expect("uncapped growth after gap closed");
                assert_eq!(c.first, 1);
                assert_eq!(c.new, (1, 2));
                assert!(!c.capped);
            });
            simulate_title_read(handle, &layout, 1..2);
            issued(handle);
            with_mips(|m| {
                let r = record_in(&mut m.slots, handle).expect("live record");
                if let Some((shown_first, ..)) = &r.shown {
                    assert_eq!(*shown_first, 1);
                }
            });

            release(handle);
        }
    }

    #[test]
    fn inplace_tightened_drop_creates_gap_that_recovers_only_after_gap_closes() {
        let (range, layout) = test_range_4k_bc7_inplace(0, 0xdead_3000, 1);
        let (handle, _) = with_mips(|m| hand_out_in(m, &range, 0));
        simulate_title_read(handle, &layout, 0..13);
        issued(handle);

        // Governor tightens to 1024 while title drops `0 -> 1`: target drops to mip 2,
        // creating unread gap [1, 2).
        with_mips(|m| set_levels_in(m, handle, 1, 1024));
        with_mips(|m| {
            let r = record_in(&mut m.slots, handle).expect("live record");
            assert_eq!(target_of(r), 2);
            assert_eq!(r.requested_target, 1);
            let c = r.changes.back().expect("tightened drop");
            assert_eq!(c.first, 2);
            assert_eq!(c.new, (2, 2));
            assert!(c.capped);
        });
        issued(handle);
        with_mips(|m| {
            let r = record_in(&mut m.slots, handle).expect("live record");
            if let Some((shown_first, ..)) = &r.shown {
                assert_eq!(*shown_first, 2);
            }
        });

        // Governor relaxes to 0, title grows `1 -> 0`: stays clamped at mip 2.
        with_mips(|m| set_levels_in(m, handle, 0, 0));
        with_mips(|m| {
            let r = record_in(&mut m.slots, handle).expect("live record");
            assert_eq!(target_of(r), 2);
            assert_eq!(r.requested_target, 0);
            let c = r.changes.back().expect("clamped growth");
            assert_eq!(c.first, 2);
            assert_eq!(c.new, (2, 2));
            assert!(c.capped);
        });
        simulate_title_read(handle, &layout, 0..1);
        issued(handle);

        // Title drops `0 -> 2`, closing the gap; subsequent `2 -> 0` expands normally.
        with_mips(|m| set_levels_in(m, handle, 2, 0));
        issued(handle);

        with_mips(|m| set_levels_in(m, handle, 0, 0));
        with_mips(|m| {
            let r = record_in(&mut m.slots, handle).expect("live record");
            assert_eq!(target_of(r), 0);
            assert_eq!(r.requested_target, 0);
            let c = r.changes.back().expect("uncapped growth");
            assert_eq!(c.first, 0);
            assert_eq!(c.new, (0, 2));
            assert!(!c.capped);
        });
        simulate_title_read(handle, &layout, 0..2);
        issued(handle);
        with_mips(|m| {
            let r = record_in(&mut m.slots, handle).expect("live record");
            if let Some((shown_first, ..)) = &r.shown {
                assert_eq!(*shown_first, 0);
            }
        });

        release(handle);
    }
}
