use super::counts::*;
use super::kept::*;
use super::loaded::*;
use super::notes::*;
use super::ops::*;
use super::store::*;
use super::types::*;
use super::*;

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
pub(super) const PLACEMENT: u64 = 512;

/// What a buffer's detiling made.
pub(super) struct Detiled {
    pub(super) upload: Option<Op>,
    pub(super) gpu: Vec<Op>,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    pub(super) base: *const u8,
    /// The pieces detiled, (level, slice).
    pub(super) done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    pub(super) misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    pub(super) cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    pub(super) hashes: Vec<((u32, u32), u64)>,
}

/// Drops queued `ops` without sending them: each upload's staging arena is
/// given back (`crate::texevents::cancel_upload`), for a CPU upload and for
/// a GPU-detiled one alike. Explicit only: dropping an `Op` alone gives
/// nothing back.
pub(super) fn discard_ops(ops: impl IntoIterator<Item = Op>) {
    for op in ops {
        match op {
            Op::Upload { arena, .. } => crate::texevents::cancel_upload(arena),
            Op::GpuUpload { prepared, .. } => crate::texevents::cancel_upload(prepared.arena),
            Op::Copy { .. } | Op::Shows { .. } => {}
        }
    }
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
unsafe fn piece_hash(
    data: *const u8,
    f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    row_bytes: u64,
) -> u64 {
    let mut h = blake3::Hasher::new();
    let (rows, pitch) = (rows as usize, f.Footprint.RowPitch as usize);
    for row in 0..f.Footprint.Depth as usize * rows {
        // SAFETY: the caller's.
        h.update(unsafe {
            std::slice::from_raw_parts(
                data.add(f.Offset as usize + row * pitch),
                row_bytes as usize,
            )
        });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6: the width and the height shifted right by `first`, `first`
/// levels fewer).
pub(super) fn shifted_layout(key: &[u32; 14], first: u32) -> Option<luna_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
pub(super) fn place(layout: &luna_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
pub(super) fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    let mips = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize).max(1)
    };
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
pub(super) fn footprint(
    d: &D3D12_RESOURCE_DESC,
    sub: u32,
) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    (bytes != u64::MAX && bytes > 0).then_some((footprint, rows, row_bytes, bytes))
}

/// `layout` with the levels `pieces` names of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
pub(super) fn relocated(
    layout: &luna_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> luna_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) {
            place(layout, level as u32, slice).0 - offset
        } else {
            0
        };
    }
    r
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    capped: bool,
    image: Option<&(luna_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
    gpu: bool,
) -> Detiled {
    let _zone = luna_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        gpu: Vec::new(),
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == luna_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    // A capped change's read may cover only levels the cap skipped: no
    // pieces then is not misplaced (`new.0 > shift`: it starts past level 0).
    if pieces.is_empty() && !(capped && new.0 > shift) {
        d.misplaced = true;
        return d;
    }
    // Each piece's footprint in the upload memory, from its start.
    let mut parts = Vec::with_capacity(pieces.len());
    let mut total = 0u64;
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            d.misplaced = true;
            continue;
        };
        let Some((mut f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            d.misplaced = true;
            continue;
        };
        total = total.next_multiple_of(PLACEMENT);
        f.Offset = total;
        total += n;
        parts.push((level, slice, sub, f, rows, row_bytes, n));
    }
    if parts.is_empty() {
        return d;
    }
    // Loaded textures retain CPU pointers into their upload buffer. Streamed
    // changes need those pointers only for CPU reads or kept-texture hashes.
    let mut cpu_parts = Vec::new();
    for (level, slice, sub, f, rows, row_bytes, n) in parts {
        let source = (|| {
            if !gpu || cpu || hashes {
                return None;
            }
            let m = &layout.mips[(level - shift) as usize];
            if rows != m.height
                || row_bytes != u64::from(m.width) * u64::from(layout.desc.element_bytes)
                || f.Footprint.Depth != 1
            {
                return None;
            }
            let (start, end) = place(layout, level - shift, slice);
            let start = usize::try_from(start.checked_sub(offset)?).ok()?;
            let end = usize::try_from(end.checked_sub(offset)?).ok()?;
            let source = bytes.get(start..end)?;
            crate::detile_gpu::prepare(layout, level - shift, source, f, n)
        })();
        if let Some(prepared) = source {
            d.done.push((level, slice));
            add(
                count,
                u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth),
            );
            d.gpu.push(Op::GpuUpload {
                into: hosted.clone(),
                subresource: sub,
                prepared,
            });
        } else {
            cpu_parts.push((level, slice, sub, f, rows, row_bytes, n));
        }
    }
    if cpu_parts.is_empty() {
        return d;
    }
    total = 0;
    for p in &mut cpu_parts {
        total = total.next_multiple_of(PLACEMENT);
        p.3.Offset = total;
        total += p.6;
    }
    let Some((buffer, at, data, arena)) = crate::texevents::upload_memory(total) else {
        add(NO_UPLOAD, 1);
        return d;
    };
    let mut copies = Vec::with_capacity(cpu_parts.len());
    // Reuse per-slice scratch vectors for the whole read (MiniXS).
    let mut these: Vec<&(
        u32,
        u32,
        u32,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        u32,
        u64,
        u64,
    )> = Vec::new();
    let mut detile_parts: Vec<crate::texture::Part> = Vec::new();
    let slices: BTreeSet<u32> = cpu_parts.iter().map(|p| p.1).collect();
    for slice in slices {
        // (The title's slice in the layout as it is; the one slice of a
        // relocated one.)
        // Whole reads already use the full layout. Borrow it instead of
        // cloning its mip metadata once per array/cube slice.
        let relocated_layout;
        let (r, in_layout) = if whole {
            (layout, slice)
        } else {
            relocated_layout = relocated(layout, slice, offset, len, &pieces, shift);
            (&relocated_layout, 0)
        };
        these.clear();
        these.extend(cpu_parts.iter().filter(|p| p.1 == slice));
        detile_parts.clear();
        detile_parts.extend(these.iter().map(|&&(mip, _, _, footprint, rows, _, _)| {
            crate::texture::Part {
                mip: mip - shift,
                slice: in_layout,
                footprint,
                rows,
            }
        }));
        if !crate::texture::detile_into(r, bytes, data, &detile_parts) {
            add(NOT_DETILED, 1);
            continue;
        }
        for &&(level, slice, sub, f, rows, row_bytes, _) in &these {
            d.done.push((level, slice));
            if hashes {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                d.hashes.push(((level, slice), unsafe {
                    piece_hash(data, &f, rows, row_bytes)
                }));
            }
            add(
                count,
                u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth),
            );
            let mut f = f;
            f.Offset += at;
            copies.push((sub, f));
        }
        // The title's CPU reads level 0: a plain image of it, tight rows.
        if cpu && these.iter().any(|p| p.0 == 0) {
            let m = &layout.mips[0];
            let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
            let mut image = vec![0u8; row_bytes * m.height as usize];
            let slice_bytes = image.len();
            if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes)
                .is_ok()
            {
                d.cpu.push((slice, image));
            }
        }
    }
    if !copies.is_empty() {
        d.upload = Some(Op::Upload {
            into: hosted.clone(),
            buffer,
            copies,
            arena,
        });
        d.base = data.wrapping_sub(at as usize).cast_const();
    } else {
        crate::texevents::cancel_upload(arena);
    }
    d
}

/// The plain image of level 0 of `shape`, once each of its slices was detiled.
pub(super) fn cpu_image_of(slices: BTreeMap<u32, Vec<u8>>, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

/// Resolves `r`'s changes whose reads have retired, oldest first.
pub(super) fn advance(store: &mut Store, handle: u64, r: &mut Record) {
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else {
            break;
        };
        complete(store, handle, r, c);
    }
}

/// The footprint bytes of subresource `to` of a texture of description `d`,
/// for the card-copy count in [`complete`]: diagnostics builds only, where
/// the count is said; elsewhere 0, and no footprint is asked of the host.
#[cfg(feature = "diagnostics")]
fn card_footprint_bytes(d: &D3D12_RESOURCE_DESC, to: u32) -> u64 {
    footprint(d, to).map_or(0, |f| f.3)
}

/// [`card_footprint_bytes`] in a release build: 0, asking nothing.
#[cfg(not(feature = "diagnostics"))]
fn card_footprint_bytes(_d: &D3D12_RESOURCE_DESC, _to: u32) -> u64 {
    0
}

/// The shared publication tail of [`complete`]: `ops` are exchanged for
/// `hosted` ([`exchange`]), its name is entered in the store where `enter`
/// (a found change is already the store's, and passes `enter` false with
/// its name and hashes), the texture shown before is released, an already
/// computed plain image (`cpu_image`, pure) is kept where the record has
/// none yet, and the shown trio is assigned.
#[allow(clippy::too_many_arguments)]
pub(super) fn publish_shown(
    store: &mut Store,
    handle: u64,
    r: &mut Record,
    first: u32,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    ops: Vec<Op>,
    enter: bool,
    name: Option<Name>,
    hashes: Option<Arc<Hashes>>,
    cpu_image: Option<CpuImage>,
) {
    exchange(handle, r, first, shape.clone(), hosted.clone(), ops);
    let indexed = if enter {
        match name {
            Some(name) => store
                .enter(name, r.key, &hosted, hashes.clone())
                .then_some(name),
            None => None,
        }
    } else {
        name
    };
    if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
        store.release(old_name, old);
    }
    if let Some(image) = cpu_image {
        r.cpu_image = Some(image);
    }
    r.shown = Some((first, shape, hosted));
    (r.shown_name, r.shown_hashes) = (indexed, hashes);
}

/// Publishes `c` once its own uploads and inherited copies cover every
/// required piece. The drain makes the slots again after those copies.
/// The prior texture loses its handle at the exchange ([`Store::release`]).
/// A change found in the store already has all its pieces (module comment,
/// "Kept textures": the order).
pub(super) fn complete(store: &mut Store, handle: u64, r: &mut Record, c: Change) {
    if c.read_failed {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: a read of its change to level {} failed; the last complete texture stays",
                c.first
            )
        });
        return;
    }
    let (Some(shape), Some(hosted)) = (c.shape, c.hosted) else {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: its change to level {} has no shape or texture; not published",
                c.first
            )
        });
        return;
    };
    if c.found {
        let Some(name) = c.name else {
            premise(PLACE, || {
                format!("handle {handle:#x}: a found change with no name; not published")
            });
            return;
        };
        // The texture it shows already: the change's hold is let go.
        if r.shown
            .as_ref()
            .is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted))
        {
            store.release(name, &hosted);
            return;
        }
        publish_shown(
            store,
            handle,
            r,
            c.first,
            shape,
            hosted,
            Vec::new(),
            false,
            Some(name),
            c.found_hashes,
            None,
        );
        return;
    }
    let layout = shape.layout();
    if c.first >= layout.desc.mips {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: first level {} is outside its texture",
                c.first
            )
        });
        return;
    }
    let slices = if layout.desc.dimension == luna_formats::texture::Dimension::Tex3d {
        1
    } else {
        layout.slices
    };
    let missing = (c.new.0..c.new.1.min(layout.desc.mips))
        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
        .filter(|p| !c.done.contains(p))
        .count();
    if missing > 0 {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it brings were in no read \
                 whole: not uploaded",
                c.new.0, c.new.1
            )
        });
        return;
    }
    // The levels it holds already, with nothing brought: no change.
    if c.new.0 == c.new.1
        && r.shown
            .as_ref()
            .is_some_and(|(first, ..)| *first == c.first)
    {
        return;
    }
    // Validate every inherited piece before queuing any of the copies.
    let mut hashes = c.hashes;
    let mut ops = Vec::new();
    let mut copied_bytes = 0;
    let kept = c.new.1..layout.desc.mips;
    if !kept.is_empty() {
        let Some((_, old_shape, old)) = &r.shown else {
            premise(PLACE, || {
                format!(
                    "handle {handle:#x}: no complete texture supplies inherited levels {kept:?}"
                )
            });
            return;
        };
        let mut subresources = Vec::new();
        for level in kept {
            for slice in 0..slices {
                let (Some(from), Some(to)) = (
                    subresource(old_shape, old, level, slice),
                    subresource(&shape, &hosted, level, slice),
                ) else {
                    premise(PLACE, || {
                        format!(
                            "handle {handle:#x}: cannot copy inherited level {level} slice {slice}"
                        )
                    });
                    return;
                };
                subresources.push((from, to));
                copied_bytes += card_footprint_bytes(hosted.desc(), to);
                if let Some(&h) = r.shown_hashes.as_ref().and_then(|h| h.get(&(level, slice))) {
                    hashes.insert((level, slice), h);
                }
            }
        }
        ops.push(Op::Copy {
            from: old.clone(),
            into: hosted.clone(),
            subresources,
        });
    }
    // The uploads may have drained already. The result of creating this
    // resource, including an allocation failure, is fixed for this change.
    if hosted.texture(crate::texevents::Maker::Thread).is_none() {
        premise(PLACE, || {
            format!("handle {handle:#x}: its host texture could not be made; not published")
        });
        return;
    }
    if let [Op::Copy { subresources, .. }] = ops.as_slice() {
        add(CARD_COPIES, subresources.len() as u64);
        add(CARD_BYTES, copied_bytes);
    }
    let hashes = kept_check().then(|| Arc::new(hashes));
    let cpu_image = if r.range.cpu_read && r.cpu_image.is_none() {
        cpu_image_of(c.cpu_slices, &shape)
    } else {
        None
    };
    publish_shown(
        store, handle, r, c.first, shape, hosted, ops, true, c.name, hashes, cpu_image,
    );
}

/// `hosted` (of `shape`, from title level `first`) is `handle`'s texture
/// from now on, after `ops`: the registry's entry and the ops under the
/// queue's lock, so a drain takes both or neither (its making of the
/// handle's slots finds the new entry). A texture no drain has sent waits
/// behind the handle's entry until the drain that takes these ops has
/// sent them (`crate::texevents::handle_shows`, `handle_sent`): that drain
/// finds it waiting, as the registry has it before the ops are queued.
pub(super) fn exchange(
    handle: u64,
    r: &Record,
    first: u32,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    mut ops: Vec<Op>,
) {
    ops.push(Op::Shows {
        handle,
        hosted: hosted.clone(),
    });
    add(EXCHANGED, 1);
    let mut queued = OPS.lock_or_poison();
    crate::texevents::handle_shows(handle, r.key, first, shape, hosted);
    queued.extend(ops);
}

/// A plain image of a texture's level ([`cpu_image`]: level 0;
/// [`level_image`]: the level asked for): tight rows (of blocks for a
/// block-compressed format), slices in order.
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: std::sync::Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's)
    /// or slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks) in `bytes`, and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}

// ----- A loaded texture's detile, off the placing thread -----

use std::sync::atomic::AtomicUsize;
use std::sync::{OnceLock, mpsc};

/// The bytes of detiles the detile thread owes ([`send_detile`]): over the
/// budget, the detile stays on the placing thread (`hand_out_loaded`), so
/// one busy stretch cannot grow the snapshot backlog without bound. A
/// job's bytes come back at every end of it (its thread's loop); the
/// placing thread takes its own back wherever it does the detile itself.
pub(super) static STAGED: AtomicUsize = AtomicUsize::new(0);

/// The staged-snapshot budget's ceiling, as `texevents` `BOUND` is for its
/// own queue's uploads.
pub(super) const STAGED_BUDGET_MAX: usize = 256 << 20;

/// The share of the memory the host still has free that the snapshots may
/// take (see [`staged_cap_for`]).
const STAGED_BUDGET_SHARE: u64 = 8;

/// The commit headroom on the host in bytes (`GlobalMemoryStatusEx`'s
/// `ullAvailPageFile`): the other half of
/// `crate::host::available_physical_ram` for a caller that must not push a
/// host into the pagefile.
pub(super) fn available_commit_headroom() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPageFile)
}

/// The staged budget now: an eighth of the lesser of the host's available
/// physical RAM and its commit headroom, under the ceiling
/// [`STAGED_BUDGET_MAX`]. Where neither probe answered, the budget is
/// zero — the detile stays on the placing thread, as before.
pub(super) fn staged_cap() -> usize {
    // The two memory probes are syscalls and their answers move slowly
    // next to a per-texture hand-out cadence: cache for a second.
    static CACHE: std::sync::Mutex<Option<(std::time::Instant, usize)>> =
        std::sync::Mutex::new(None);
    let mut cache = CACHE.lock_or_poison();
    if let Some((at, cap)) = *cache
        && at.elapsed() < std::time::Duration::from_secs(1)
    {
        return cap;
    }
    let cap = staged_cap_for(
        crate::host::available_physical_ram(),
        available_commit_headroom(),
    );
    *cache = Some((std::time::Instant::now(), cap));
    cap
}

/// [`staged_cap`]'s arithmetic, pure, so the bounds hold in a test: an
/// eighth of the least the probes measured, under the ceiling — no
/// floor — and zero where nothing was measured, which stages nothing.
pub(super) fn staged_cap_for(phys: Option<u64>, commit: Option<u64>) -> usize {
    let measured = match (phys, commit) {
        (Some(p), Some(c)) => p.min(c),
        (Some(p), None) => p,
        (None, Some(c)) => c,
        (None, None) => 0,
    };
    usize::try_from(measured / STAGED_BUDGET_SHARE)
        .unwrap_or(STAGED_BUDGET_MAX)
        .min(STAGED_BUDGET_MAX)
}

/// Whether `add` staged bytes fit (`staged`: the total staged now, `cap`:
/// [`staged_cap`] at the caller). Pure: taking back an over-budget reserve
/// is the caller's.
pub(super) fn staged_fits(staged: usize, add: usize, cap: usize) -> bool {
    staged.saturating_add(add) <= cap
}

/// Reserves `len` staged snapshot bytes against [`STAGED_BUDGET_MAX`]'s
/// live cap ([`staged_cap`]), giving the reserve straight back where it does
/// not fit or no detile is possible. True where the detile may be deferred
/// to the detile thread: the reserve then stays taken until that job's end
/// gives it back.
pub(super) fn reserve_staged(len: usize, possible: bool) -> bool {
    if !possible {
        return false;
    }
    let staged = STAGED.fetch_add(len, Relaxed);
    let defer = staged_fits(staged, len, staged_cap());
    if !defer {
        STAGED.fetch_sub(len, Relaxed);
    }
    defer
}

/// Whether the loaded detile `d` of `shape` brought every piece of its
/// `mips` levels: none misplaced, none missing, and an upload to send them
/// by. Where it did not, the premise is said (`named`: the texture's
/// address, `size`: its bytes' size). One gate for the detile thread
/// ([`run_detile`]) and the placing thread's own detile ([`hand_out_loaded`]).
pub(super) fn loaded_premise(
    shape: &Shape,
    d: &Detiled,
    mips: u32,
    named: usize,
    size: u64,
) -> bool {
    let layout = shape.layout();
    let slices = if layout.desc.dimension == luna_formats::texture::Dimension::Tex3d {
        1
    } else {
        layout.slices
    };
    let missing = (mips * slices) as usize - d.done.len().min((mips * slices) as usize);
    let complete = !d.misplaced && missing == 0 && d.upload.is_some();
    if !complete {
        premise(PLACE, || {
            format!(
                "loaded texture {named:#x}: {missing} of its (level, slice) pieces are not in its {size:#x} bytes \
                 where the layout puts them (size {:#x}): not uploaded",
                layout.size
            )
        });
    }
    complete
}

/// A loaded detile for the detile thread: everything [`detile`] needs, the
/// snapshot instead of the title's bytes (which are given up at the
/// place's end), and the landing to tell when it is over.
pub(super) struct Job {
    /// The handle, as `insert` made it; the job is made with 0 and the
    /// handle is written after the record is in.
    pub(super) handle: u64,
    /// The texture's address, as the hand-out's premises name it.
    pub(super) named: usize,
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    pub(super) bytes: Arc<[u8]>,
    pub(super) mips: u32,
    /// The staged bytes to give back to the budget at the job's end.
    pub(super) size: usize,
    pub(super) land: Arc<Land>,
}

/// Sends a job to the detile thread (`luna-detile`, started at the first
/// one), or gives it back (`Err`) where the thread never started or the
/// send failed: the caller runs it itself, on the placing thread. (The
/// thread never leaves its `for` loop — its body catches panics and its
/// sender lives for the process — so a failure here is a spawn that
/// failed after all, or none at all; no job of a living thread is ever
/// stranded, and with it no landing is never told.)
pub(super) fn send_detile(job: Job) -> Result<(), Job> {
    static THREAD: OnceLock<Option<Mutex<mpsc::Sender<Job>>>> = OnceLock::new();
    static RUNNING: OnceLock<bool> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = mpsc::channel::<Job>();
        let work = move || {
            crate::host::frame_thread();
            for job in receive {
                // One job's panic must not take the thread down: the jobs
                // behind it would strand their landings, and their staged
                // bytes would never come back to the budget. Whatever
                // became of the job — landed, skipped, or lost to a panic —
                // its record stops sending readers to wait
                // ([`detile_failed`]), its bytes are back, and its landing
                // is told.
                let landed =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_detile(&job)))
                        .is_ok();
                if !landed {
                    detile_failed(job.handle);
                }
                STAGED.fetch_sub(job.size, Relaxed);
                job.land.land();
            }
        };
        // Started through `super::workers::running`: a refused spawn is
        // said once there, and the jobs then run on the placing thread
        // (the `None` arm below), as they did before the thread.
        if super::workers::running(&RUNNING, "luna-detile", work) {
            Some(Mutex::new(send))
        } else {
            None
        }
    });
    match thread {
        Some(send) => send_or_take(send, job),
        None => Err(job),
    }
}

/// Sends `value`, or gives it back (`Err`) where the receiver is gone.
pub(super) fn send_or_take<T>(send: &Mutex<mpsc::Sender<T>>, value: T) -> Result<(), T> {
    let send = send.lock().unwrap_or_else(|e| e.into_inner());
    send.send(value).map_err(|e| e.0)
}

/// A job's detile, on the detile thread or the placing thread's fallback:
/// the shape's whole level set from the snapshot, its upload queued with
/// its Shows, and the `unsent` published in the record for `level_image`
/// until the drain. The loop that calls this gives the staged bytes back
/// and tells the landing.
pub(super) fn run_detile(job: &Job) {
    // The handle may be gone already (nothing names it any more): then
    // nothing is owed it — not the detile, not its ops.
    let live = with_mips(|m| record(m, job.handle).is_ok());
    if !live {
        return;
    }
    let d = detile(
        &job.shape,
        &job.hosted,
        (0, job.mips),
        0,
        &job.bytes,
        false,
        false,
        None,
        LOADED_BYTES,
        false,
        false,
    );
    let complete = loaded_premise(&job.shape, &d, job.mips, job.named, job.bytes.len() as u64);
    let base = d.base;
    let (ops, unsent) = loaded_ops(job.handle, d.upload, base, &job.hosted);
    publish_detiled(job.handle, ops, unsent, !complete);
}

/// What a [`publish_detiled`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    /// The ops are queued and `unsent` is in the record.
    Published,
    /// The detile failed (or brought no upload): its ops are discarded, the
    /// record is marked failed, and its texture is taken out of the registry
    /// ([`crate::texevents::handle_failed`]).
    Failed,
    /// No live loaded record names the handle any more: its ops are
    /// discarded, and nothing is owed it.
    Gone,
}

/// A finished job's publication, gated on the detile having brought an
/// upload: with `failed`, or with no `unsent` (no upload — `failed` unset
/// does not rescue it), the ops are discarded, the record is marked failed
/// with its landing gone, and the texture its handle showed leaves the
/// registry. Otherwise `unsent` goes into the record with its landing gone
/// and its ops queued — the `Shows` among them, so at the drain it tells
/// the registry and remakes the showing slots — and only while the same
/// live loaded record is still there; where it is gone, the ops are
/// discarded and nothing is published.
pub(super) fn publish_detiled(
    handle: u64,
    ops: Vec<Op>,
    unsent: Option<Unsent>,
    failed: bool,
) -> Outcome {
    let failed = failed || unsent.is_none();
    let mut to_fail = None;
    let outcome = with_mips(|m| match record(m, handle) {
        Ok(r) => {
            let hosted = r.shown.as_ref().map(|(_, _, h)| h.clone());
            match r.loaded.as_mut() {
                Some(l) => {
                    if failed {
                        discard_ops(ops);
                        l.landing = None;
                        l.unsent = None;
                        l.sent = false;
                        l.failed = true;
                        to_fail = hosted;
                        Outcome::Failed
                    } else {
                        l.unsent = unsent;
                        l.landing = None;
                        // The Shows is always among the ops: at the drain it
                        // tells the registry and remakes the showing slots.
                        queue(ops);
                        Outcome::Published
                    }
                }
                None => {
                    discard_ops(ops);
                    Outcome::Gone
                }
            }
        }
        Err(_) => {
            discard_ops(ops);
            Outcome::Gone
        }
    });
    if let Some(hosted) = to_fail {
        crate::texevents::handle_failed(handle, &hosted);
    }
    outcome
}

/// A job was lost to a panic: its record — if it still lives — must stop
/// sending readers to wait, and must say what they read instead. Its
/// landing goes, it is marked failed, and the texture its handle showed
/// leaves the registry ([`crate::texevents::handle_failed`]).
pub(super) fn detile_failed(handle: u64) {
    let hosted = with_mips(|m| {
        let Ok(r) = record(m, handle) else {
            return None;
        };
        r.loaded.as_ref()?;
        let hosted = r.shown.as_ref().map(|(_, _, h)| h.clone());
        if let Some(l) = r.loaded.as_mut() {
            l.landing = None;
            l.unsent = None;
            l.failed = true;
        }
        hosted
    });
    if let Some(hosted) = hosted {
        crate::texevents::handle_failed(handle, &hosted);
    }
}

/// The ops a loaded detile queues, and what of it goes in the record: its
/// upload first where upload memory was cut for it (with the `Unsent` the
/// record keeps until the drain), and its `Shows` always.
pub(super) fn loaded_ops(
    handle: u64,
    upload: Option<Op>,
    base: *const u8,
    hosted: &Arc<Hosted>,
) -> (Vec<Op>, Option<Unsent>) {
    let unsent = match &upload {
        Some(Op::Upload { buffer, copies, .. }) => Some(Unsent {
            _buffer: buffer.clone(),
            base,
            copies: copies.clone(),
        }),
        _ => None,
    };
    let mut ops = Vec::with_capacity(2);
    if let Some(op) = upload {
        ops.push(op);
    }
    ops.push(Op::Shows {
        handle,
        hosted: hosted.clone(),
    });
    (ops, unsent)
}

#[cfg(test)]
mod loaded_detile_tests {
    use super::super::records::insert;
    use super::*;

    #[test]
    fn the_snapshot_budget_refuses_only_what_does_not_fit() {
        let cap = STAGED_BUDGET_MAX;
        assert!(staged_fits(0, 256 << 20, cap));
        assert!(!staged_fits(1, 256 << 20, cap));
        assert!(staged_fits((256 << 20) - 1, 1, cap));
        assert!(!staged_fits((256 << 20) - 1, 2, cap));
        assert!(!staged_fits(0, (256 << 20) + 1, cap));
    }

    #[test]
    fn the_snapshot_budget_leaves_no_trace_behind_a_refusal() {
        let cap = STAGED_BUDGET_MAX;
        let was = STAGED.load(Relaxed);
        let staged = STAGED.fetch_add(1 << 20, Relaxed);
        assert!(staged_fits(staged, 1 << 20, cap));
        let staged = STAGED.fetch_add((256 << 20) + 1, Relaxed);
        assert!(!staged_fits(staged, (256 << 20) + 1, cap));
        STAGED.fetch_sub((256 << 20) + 1, Relaxed);
        STAGED.fetch_sub(1 << 20, Relaxed);
        assert_eq!(STAGED.load(Relaxed), was);
    }

    #[test]
    fn waiters_wait_until_a_later_landing_wakes_them() {
        use std::time::Duration;
        let land = Arc::new(Land::fresh());
        let waiters: Vec<_> = (0..4)
            .map(|_| {
                let land = land.clone();
                std::thread::spawn(move || land.wait())
            })
            .collect();
        std::thread::sleep(Duration::from_millis(50));
        land.land();
        land.land();
        for waiter in waiters {
            waiter.join().expect("a woken waiter");
        }
    }

    #[test]
    fn a_send_fails_whole_when_the_receiver_is_gone() {
        let (send, receive) = std::sync::mpsc::channel::<usize>();
        let send = Mutex::new(send);
        assert_eq!(send_or_take(&send, 7), Ok(()));
        assert_eq!(receive.recv(), Ok(7));
        drop(receive);
        assert_eq!(send_or_take(&send, 9), Err(9));
    }

    /// The next synthetic handle: a map's key is the address, and tests
    /// must not collide on it.
    static NEXT: AtomicU64 = AtomicU64::new(0xE000_0000);

    /// A synthetic loaded record, in the map: its handle (never
    /// `super::super::HANDLE`). The caller releases it with
    /// `field_names(false)` when done.
    fn a_loaded_record(landing: Option<Arc<Land>>) -> u64 {
        let desc = [7u32; 14];
        let record = Record {
            range: Range {
                kind: Kind::Whole,
                texinfo: NEXT.fetch_add(1 << 20, Relaxed) as usize,
                class: 0,
                desc,
                first: 0,
                size: 1 << 20,
                cpu_read: false,
                shifted: false,
                content: None,
            },
            key: crate::resource::placed_desc_key(&desc),
            shown: None,
            shown_name: None,
            shown_hashes: None,
            requested_target: 0,
            changes: std::collections::VecDeque::new(),
            next_change: 0,
            cpu_image: None,
            loaded: Some(Box::new(Loading {
                field: false,
                told: false,
                objects: 0,
                row_prefix: None,
                unsent: None,
                sent: false,
                failed: false,
                landing,
            })),
        };
        let handle = with_mips(|m| insert(m, record));
        assert_ne!(handle, HANDLE, "the synthetic record is in");
        handle
    }

    #[test]
    fn a_failed_detile_stops_the_wait_and_says_what_is_read() {
        use std::time::Duration;
        let handle = a_loaded_record(Some(Arc::new(Land::fresh())));
        let land = with_mips(|m| {
            let r = record(m, handle).expect("the record");
            r.loaded
                .as_ref()
                .expect("the loaded record")
                .landing
                .clone()
                .expect("the landing")
        });
        let waiter = {
            let land = land.clone();
            std::thread::spawn(move || land.wait())
        };
        std::thread::sleep(Duration::from_millis(50));
        detile_failed(handle);
        land.land();
        waiter.join().expect("a woken waiter");
        let seen = with_mips(|m| {
            let r = record(m, handle).expect("the record");
            let l = r.loaded.as_ref().expect("the loaded record");
            (l.landing.is_some(), l.sent, l.unsent.is_some(), l.failed)
        });
        assert_eq!(
            seen,
            (false, false, false, true),
            "no wait: the landing is gone and the record is marked failed"
        );
        field_names(handle, false);
    }

    #[test]
    fn a_no_upload_publication_is_a_failure_for_its_reader() {
        use std::time::Duration;
        let handle = a_loaded_record(Some(Arc::new(Land::fresh())));
        let land = with_mips(|m| {
            let r = record(m, handle).expect("the record");
            r.loaded
                .as_ref()
                .expect("the loaded record")
                .landing
                .clone()
                .expect("the landing")
        });
        let waiter = {
            let land = land.clone();
            std::thread::spawn(move || land.wait())
        };
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            publish_detiled(handle, Vec::new(), None, false),
            Outcome::Failed,
            "no upload is a failure, failed unset or not"
        );
        land.land();
        waiter.join().expect("a woken waiter");
        let seen = with_mips(|m| {
            let r = record(m, handle).expect("the record");
            let l = r.loaded.as_ref().expect("the loaded record");
            (l.landing.is_some(), l.unsent.is_some(), l.sent, l.failed)
        });
        assert_eq!(
            seen,
            (false, false, false, true),
            "no gap: the woken reader is told the detile failed"
        );
        field_names(handle, false);
    }

    #[test]
    fn a_gone_handle_is_owed_no_publication() {
        let handle = a_loaded_record(Some(Arc::new(Land::fresh())));
        assert_eq!(
            publish_detiled(handle, Vec::new(), None, false),
            Outcome::Failed,
            "answered while it lives (and failed: no upload)"
        );
        field_names(handle, false);
        assert_eq!(
            publish_detiled(handle, Vec::new(), None, false),
            Outcome::Gone,
            "a gone handle is owed nothing"
        );
    }

    #[test]
    fn reserve_staged_takes_only_what_fits_and_only_when_possible() {
        let was = STAGED.load(Relaxed);
        assert!(
            !reserve_staged(1 << 20, false),
            "impossible reserves nothing"
        );
        assert_eq!(STAGED.load(Relaxed), was);
        let len = 1 << 20;
        if reserve_staged(len, true) {
            assert_eq!(STAGED.load(Relaxed), was + len, "the reserve stays taken");
            STAGED.fetch_sub(len, Relaxed);
        } else {
            assert_eq!(
                STAGED.load(Relaxed),
                was,
                "a refused reserve leaves no trace"
            );
        }
        assert_eq!(STAGED.load(Relaxed), was);
    }

    /// A discarded upload's arena is reusable at once: cancelling the piece
    /// (what [`discard_ops`] does with an upload's arena) makes the arena cut
    /// from again, as `staging.rs`'s trimming test cuts from a made arena.
    /// Needs a host to make upload memory, hence ignored headless.
    #[test]
    #[ignore = "requires D3D12 upload buffers (hardware)"]
    fn a_discarded_uploads_arena_is_reusable() {
        let (_, _, _, arena) = crate::texevents::upload_memory(512).expect("upload memory");
        let arena = arena.expect("an arena cut");
        crate::texevents::cancel_upload(Some(arena));
        let (_, _, _, again) = crate::texevents::upload_memory(512).expect("upload memory again");
        assert_eq!(
            again,
            Some(arena),
            "the arena is cut from again after the discard"
        );
    }

    #[test]
    fn the_cap_is_an_eighth_of_the_least_measurement_under_the_ceiling() {
        let m = 1u64 << 20;
        assert_eq!(
            staged_cap_for(Some(4 * 1024 * m), Some(2 * 1024 * m)) as u64,
            256 * m,
            "the ceiling"
        );
        assert_eq!(
            staged_cap_for(Some(2 * 1024 * m), Some(4 * 1024 * m)) as u64,
            256 * m,
            "the ceiling"
        );
        assert_eq!(
            staged_cap_for(Some(1024 * m), Some(1024 * m)) as u64,
            128 * m
        );
        assert_eq!(staged_cap_for(Some(64 * m), Some(64 * m)) as u64, 8 * m);
        assert_eq!(staged_cap_for(Some(16 * m), Some(512 * m)) as u64, 2 * m);
        assert_eq!(
            staged_cap_for(Some(0), Some(1 << 30)),
            0,
            "nothing free, nothing stages"
        );
        assert_eq!(staged_cap_for(Some(1 << 30), Some(128 * m)) as u64, 16 * m);
        assert_eq!(staged_cap_for(Some(1 << 30), None) as u64, 128 * m);
        assert_eq!(staged_cap_for(None, Some(512 * m)) as u64, 64 * m);
        assert_eq!(staged_cap_for(None, None), 0, "no measurement, no reserve");
        assert!(!staged_fits(0, 1, staged_cap_for(None, None)));
        assert!(!staged_fits(0, 1, 0));
    }

    #[test]
    fn the_live_cap_never_passes_the_ceiling() {
        assert!(staged_cap() <= STAGED_BUDGET_MAX);
    }
}
