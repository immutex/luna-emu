use super::counts::*;
use super::detile::*;
use super::handles::*;
use super::loaded::*;
use super::notes::*;
use super::ops::*;
use super::records::*;
use super::types::*;
use super::*;

/// A handle for loaded texture `l`: the bytes at `l.memory` are detiled by
/// the full layout of `l.desc` (the levels and places the texture events
/// take for the description, `crate::texevents::handle_shape`) into upload
/// memory, whose upload is queued for a submission's drain; the handle
/// shows that texture from now on, and its level set never changes. The
/// texture rests in the shader-read and copy-source states
/// (`crate::texevents::Hosted::for_loaded`). Its range is noted for this
/// thread's place ([`placed_pages`]). Never 0.
///
/// The detile runs off this thread where it can: the placing thread takes
/// a snapshot of the bytes (the pages they lie in are given up to the
/// system at the place's end) and hands it to the detile thread
/// ([`send_detile`]), so a world traversal's place no longer stalls on the
/// swizzle. The handle is live and its texture shown at once, as before;
/// its bytes arrive with a later drain than they used to — the same
/// visible-but-empty window a hand-out already has until its first drain,
/// now a few submissions long. Over the snapshot budget, or where no
/// thread took the job, the detile runs here, as it always did (counted
/// by `DETILE_FALLBACK`).
pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _zone = luna_tracy::zone!("mips: a loaded texture handed out");
    add(LOADED_HANDED, 1);
    let key = crate::resource::placed_desc_key(&l.desc);
    let shape = crate::texevents::handle_shape(&key, 0);
    let hosted = shape.as_deref().and_then(Hosted::for_loaded);
    let texture = l.texture;
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled this range before placement.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix_len = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix_len != 0).then(|| Arc::from(&bytes[..prefix_len]));
    // The detile goes to the detile thread where it can (see this
    // function's doc): the snapshot's bytes are reserved against the
    // budget first, so one over-busy stretch falls back whole, and the
    // reserve is given back at every end of the job.
    let detile_possible = hosted.is_some() && !bytes.is_empty();
    let cap = staged_cap();
    let staged = if detile_possible {
        STAGED.fetch_add(bytes.len(), Relaxed)
    } else {
        0
    };
    let defer = detile_possible && staged_fits(staged, bytes.len(), cap);
    if detile_possible && !defer {
        STAGED.fetch_sub(bytes.len(), Relaxed);
    }
    let land = defer.then(Land::fresh).map(Arc::new);
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let mut record = Record {
        range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: 0,
        requested_target: 0,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            row_prefix,
            unsent: None,
            sent: false,
            landing: land.clone(),
        })),
    };
    // The detile's job, made where the detile would have run: the thread
    // detiles a snapshot of the bytes; the fallback path keeps the
    // placing thread's slice and detiles below, as always.
    let mut job = defer.then(|| {
        let shape = shape.as_ref().expect("a deferred detile's shape");
        let hosted = hosted.as_ref().expect("a deferred detile's texture");
        Job {
            handle: 0,
            named: texture,
            shape: shape.clone(),
            hosted: hosted.clone(),
            bytes: Arc::from(bytes),
            mips: shape.layout().desc.mips,
            size: bytes.len(),
            land: land.expect("a deferred detile's landing"),
        }
    });
    let mut ops = Vec::new();
    match (&shape, &hosted) {
        (Some(shape), Some(hosted)) if !bytes.is_empty() => {
            // Pre-create the D3D12 texture on this loader thread instead of
            // deferring `CreateHeap`/`CreatePlacedResource` to `mips_send`.
            let _ = hosted.texture(crate::texevents::Maker::Thread);
            record.shown = Some((0, shape.clone(), hosted.clone()));
            if job.is_none() {
                // The placing thread's own detile: the shape's whole level
                // set, from the bytes where the layout puts them.
                let mips = shape.layout().desc.mips;
                let d = detile(
                    shape,
                    hosted,
                    (0, mips),
                    0,
                    bytes,
                    false,
                    false,
                    None,
                    LOADED_BYTES,
                    false,
                    false,
                );
                let layout = shape.layout();
                let slices = if layout.desc.dimension == luna_formats::texture::Dimension::Tex3d {
                    1
                } else {
                    layout.slices
                };
                let missing = (mips * slices) as usize - d.done.len().min((mips * slices) as usize);
                if d.misplaced || missing > 0 {
                    premise(PLACE, || {
                        format!(
                            "loaded texture {texture:#x}: {missing} of its (level, slice) pieces are not in its {:#x} bytes \
                             where the layout puts them (size {:#x}): not uploaded",
                            l.size, layout.size
                        )
                    });
                }
                if let Some(Op::Upload { buffer, copies, .. }) = &d.upload
                    && let Some(loading) = record.loaded.as_mut()
                {
                    loading.unsent = Some(Unsent {
                        _buffer: buffer.clone(),
                        base: d.base,
                        copies: copies.clone(),
                    });
                }
                if d.upload.is_none()
                    && let Some(loading) = record.loaded.as_mut()
                {
                    // No upload memory was cut: tell sent at once, the
                    // same telling `publish_detiled` makes — a reader
                    // before the first drain must not find neither
                    // `unsent` nor `sent` (`level_image` takes the card).
                    loading.sent = true;
                }
                ops.extend(d.upload);
                ops.push(Op::Shows {
                    handle: 0,
                    hosted: hosted.clone(),
                });
            }
        }
        _ => premise(PLACE, || {
            format!(
                "the layout library knows no console layout of loaded texture {texture:#x}'s description, or it has \
                 no bytes: it is not uploaded"
            )
        }),
    }
    let handle = with_mips(|m| {
        let handle = insert(m, record);
        if handle == HANDLE {
            for op in ops {
                if let Op::Upload { arena, .. } = op {
                    crate::texevents::cancel_upload(arena);
                }
            }
            return handle;
        }
        if let (Some(shape), Some(hosted)) = (&shape, &hosted) {
            if job.is_some() {
                // The entry is the registry's at once: a view resolves to
                // the texture, whose bytes the detile thread is bringing.
                // Its upload and Shows queue with the landing's publish
                // (`run_detile`).
                crate::texevents::handle_shows(handle, key, 0, shape.clone(), hosted.clone());
            } else if let Some(Op::Shows { handle: h, .. }) = ops.last_mut() {
                // The entry and the ops under the queue's lock, as at a
                // change's completion: a drain takes both or neither.
                *h = handle;
                let mut queued = OPS.lock_or_poison();
                crate::texevents::handle_shows(handle, key, 0, shape.clone(), hosted.clone());
                queued.extend(ops);
            }
        }
        handle
    });
    if handle == HANDLE {
        // No record was stored, so a job would find nothing: its staged
        // bytes come back here.
        if let Some(job) = job.take() {
            STAGED.fetch_sub(job.size, Relaxed);
            job.land.land();
        }
        return HANDLE;
    }
    if let Some(job) = job.as_mut() {
        job.handle = handle;
    }
    if let Some(job) = job.take() {
        match send_detile(job) {
            Ok(()) => add(DETILE_DEFERRED, 1),
            Err(job) => {
                // No thread took it: the old path, right here. A panic of
                // the detile does not unwind into the title's thread: the
                // record stops sending readers to wait (`detile_failed`),
                // the staged bytes come back, and the landing is told.
                add(DETILE_FALLBACK, 1);
                let landed =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_detile(&job)))
                        .is_ok();
                if !landed {
                    detile_failed(job.handle);
                }
                STAGED.fetch_sub(job.size, Relaxed);
                job.land.land();
            }
        }
    }
    NOTES.with(|n| n.borrow_mut().push((handle, l.memory, l.size as usize)));
    handle
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    with_mips(|m| record(m, handle).is_ok_and(|r| r.loaded.is_some()))
}

/// Whether the texture's memory field names loaded handle `handle`: true
/// when `tex_create_d3d_resource` has returned and kept it there, false
/// when it has not (it kept 0, or took a committed way) and from the
/// replaced `tex_release`. The handle is released when neither the field
/// nor an object of the layer's names it any more; one that nothing names
/// when the front end first says is counted. Idempotent; a handle of the
/// other kind, or one not known, is left alone.
pub fn field_names(handle: u64, names: bool) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        let first = !l.told;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return;
        }
        if first {
            add(UNNAMED, 1);
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}
