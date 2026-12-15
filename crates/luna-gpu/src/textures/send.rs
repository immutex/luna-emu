//! Graphics-queue drain for streamed texture events, mip-handle copies, and
//! texture-object uploads.

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{
    Host, fail, finished, keep_small, retire, retire_unique_upload_buffers, transition,
};

/// Ahead of submission `number`'s lists: what waits in
/// `crate::texevents`. The slots showing textures whose memory was
/// released keep them for the lists that may still read them
/// (`crate::texevents::linger`), and are made null last here, once
/// those have finished; one list moves the textures filled again to
/// the copy state, copies every upload, and moves every texture of the
/// drain to the shader-read state, where they stay; then the slots the
/// events wrote are made, but those held on what they showed
/// (`crate::texevents::hold`); then the held slots whose texture's
/// copy now runs before every list that may read them, or whose texture
/// left the registry.
pub(crate) fn texture_send(
    host: &Host,
    number: u64,
    mut prefix: Option<&mut Vec<Option<ID3D12CommandList>>>,
) {
    let _zone = luna_tracy::zone!("texture_send");
    // The mip handles' first: a handle's slots are made again after its
    // texture's copies, under the same holds.
    mips_send(host, number, prefix.as_deref_mut());
    crate::submitzones::to(crate::submitzones::Place::TexTake);
    let drained = crate::texevents::take();
    crate::submitzones::to(crate::submitzones::Place::TexDrain);
    if let Some(drained) = drained {
        texture_drain(host, number, drained, prefix);
    }
    let due = crate::texevents::due();
    if !due.is_empty() {
        let began = std::time::Instant::now();
        for &handle in &due {
            crate::descriptor::mirror_now(handle);
        }
        crate::texevents::tried_many(&due);
        crate::texevents::flips_took(began.elapsed().as_micros() as u64);
    }
    // Last, so that a slot held on a released texture is flipped
    // first: the slots whose released texture no list reads any more.
    for (handle, hosted) in crate::texevents::lingered(finished()) {
        // (A slot shows only a texture that was made.)
        if let Some(texture) = hosted.made()
            && crate::descriptor::unmake_shown(handle, texture)
        {
            crate::slotfree::nulled(
                handle,
                false,
                || "a released texture of the registry".to_string(),
                || "by the end of a linger".to_string(),
            );
            crate::texevents::nulled();
        }
    }
}

/// [`Host::texture_send`]'s drain of what the events queued.
fn texture_drain(
    host: &Host,
    number: u64,
    drained: crate::texevents::Drained,
    prefix: Option<&mut Vec<Option<ID3D12CommandList>>>,
) {
    // Slots showing a texture whose memory was released keep it for
    // the lists that may still read them (`crate::texevents::linger_many`).
    crate::texevents::linger_many(drained.unbind, number);
    #[derive(Default)]
    struct DrainScratch {
        seen: crate::host::FastSet<usize>,
        to_copy: Vec<D3D12_RESOURCE_BARRIER>,
        to_read: Vec<D3D12_RESOURCE_BARRIER>,
        sent_arenas: Vec<usize>,
    }
    thread_local! {
        static DRAIN_SCRATCH: std::cell::RefCell<DrainScratch> =
            std::cell::RefCell::new(DrainScratch::default());
    }
    struct DrainScratchGuard(DrainScratch);
    impl Drop for DrainScratchGuard {
        fn drop(&mut self) {
            self.0.seen.clear();
            self.0.to_copy.clear();
            self.0.to_read.clear();
            self.0.sent_arenas.clear();
            DRAIN_SCRATCH.with(|s| *s.borrow_mut() = std::mem::take(&mut self.0));
        }
    }
    let mut scratch =
        DrainScratchGuard(DRAIN_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut())));
    let DrainScratch {
        seen,
        to_copy,
        to_read,
        sent_arenas,
    } = &mut scratch.0;
    if !drained.uploads.is_empty() {
        // (Its textures are the title's streamed ones, named by views
        // in heaps: not tracked per flight.)
        host.graphics_send(crate::queues::SEND_EVENT_TEXTURES, |_| false);
        let read = crate::texevents::shader_read();
        let Some((lease, list)) = host.small_list() else {
            fail(format_args!("no host list for the texture events' uploads"));
        };
        crate::cardzones::layer(&list, true, "layer: texture uploads");
        // Each texture that receives at least one copy moves once to COPY_DEST
        // and once back to shader-read, however many uploads of it the drain has.
        let textures: Vec<(&crate::texevents::Hosted, &ID3D12Resource)> = drained
            .uploads
            .iter()
            .filter(|u| u.copies().is_some())
            .map(|u| &*u.hosted)
            .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
            .filter_map(|h| Some((h, h.texture(crate::texevents::Maker::Drain)?)))
            .collect();
        for &(h, texture) in &textures {
            if h.ready() {
                to_copy.push(transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST));
            }
            to_read.push(transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read));
        }
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held by the drain until then),
        // footprints inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                if !to_copy.is_empty() {
                    list.ResourceBarrier(to_copy);
                }
                for upload in &drained.uploads {
                    let Some((buffer, copies)) = upload.copies() else {
                        continue;
                    };
                    let Some(texture) = upload.hosted.made() else {
                        continue;
                    };
                    for (subresource, footprint) in copies {
                        let to = copy_placed(texture, subresource);
                        let from = copy_from(buffer, footprint);
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                if !to_read.is_empty() {
                    list.ResourceBarrier(to_read);
                }
                host.finish_graphics_list(&list, prefix)?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!(
                "the texture events' uploads could not be sent ({e})"
            ));
        }
        for (h, _) in &textures {
            h.set_sent(number);
        }
        keep_small(number, (lease, list), Vec::new());
    }
    // Until this submission has finished (it is counted started).
    let mut own_buffers = Vec::new();
    for upload in drained.uploads {
        if let Some(arena) = upload.arena() {
            sent_arenas.push(arena);
        } else if let Some(buffer) = upload.buffer() {
            own_buffers.push(buffer);
        }
    }
    retire_unique_upload_buffers(own_buffers);
    crate::texevents::sent_uploads(number, sent_arenas);
    for handle in drained.mirrors {
        crate::descriptor::mirror_now(handle);
    }
    // (`LARP_FILLED_LEVELS`) Slots whose texture's first level with bytes changed.
    for handle in drained.remakes {
        crate::descriptor::remake(handle, crate::descriptor::host::By::Drain);
    }
}

/// The copy location naming `subresource` of `texture`: the `to` of every
/// texture copy in this module, and (for a card-to-card copy) its `from`.
fn copy_placed(texture: &ID3D12Resource, subresource: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the resource is held by the caller for the copy's
        // recording; the copy location carries the same reference the
        // inline constructions below made.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: subresource,
        },
    }
}

/// The copy source naming `footprint` in `buffer`: the `from` of every
/// upload copy in this module.
fn copy_from(
    buffer: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as [`copy_placed`]; the buffer is held by the caller
        // (retired only after the copy is on a queue).
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
}

/// [`Host::texture_send`]'s part for the mip handles (`crate::mips`):
/// one list makes their queued uploads and card copies in the order
/// they were queued, each texture moved to the copy state it needs
/// (destination, or source for a card copy) from the state the last op
/// left it in (one never drained is in the copy-destination state, one
/// drained in its resting state, `crate::texevents::Hosted::rest`), and
/// every texture of the list to its resting state at its end. A texture
/// that became a handle's
/// is recorded as copied ahead of this submission, becomes the handle's
/// entry if it waited behind it (`crate::texevents::handle_shows`:
/// exchanged while no drain had sent it), and the slots
/// showing the handle are made again ([`crate::texevents::hold`] keeps
/// each on its old texture until the new one's copies run before every
/// list that can read it).
fn mips_send(host: &Host, number: u64, prefix: Option<&mut Vec<Option<ID3D12CommandList>>>) {
    use crate::mips::Op;
    use crate::texevents::Hosted;
    // The kept textures' look at the card's memory, once a submission.
    crate::mips::submission();
    let ops = crate::mips::take();
    if ops.is_empty() {
        return;
    }
    let _zone = luna_tracy::zone!("mips: the handles' copies");
    struct Seen<'a> {
        hosted: &'a Hosted,
        texture: &'a ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
    }
    // (A texture the host had no memory for has no copy and no state.)
    fn find<'a>(
        seen: &mut Vec<Seen<'a>>,
        seen_idx: &mut crate::host::FastMap<usize, usize>,
        hosted: &'a Hosted,
    ) -> Option<usize> {
        let key = std::ptr::from_ref(hosted) as usize;
        if let Some(&i) = seen_idx.get(&key) {
            return Some(i);
        }
        let texture = hosted.texture(crate::texevents::Maker::Drain)?;
        let state = if hosted.ready() {
            hosted.rest()
        } else {
            D3D12_RESOURCE_STATE_COPY_DEST
        };
        let i = seen.len();
        seen.push(Seen {
            hosted,
            texture,
            state,
        });
        seen_idx.insert(key, i);
        Some(i)
    }
    fn move_to(
        seen: &mut [Seen<'_>],
        i: usize,
        state: D3D12_RESOURCE_STATES,
        barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
    ) {
        if seen[i].state != state {
            barriers.push(transition(seen[i].texture, seen[i].state, state));
            seen[i].state = state;
        }
    }
    host.graphics_send(crate::queues::SEND_MIP_HANDLES, |_| false);
    let Some((lease, list)) = host.small_list() else {
        fail(format_args!("no host list for the mip handles' copies"));
    };
    crate::cardzones::layer(&list, true, "layer: mip handles' copies");
    #[derive(Default)]
    struct MipsScratch {
        seen_idx: crate::host::FastMap<usize, usize>,
        barriers: Vec<D3D12_RESOURCE_BARRIER>,
        wave_reads: crate::host::FastSet<usize>,
        wave_writes: crate::host::FastSet<usize>,
        arenas: Vec<usize>,
        handles: Vec<u64>,
    }
    thread_local! {
        static MIPS_SCRATCH: std::cell::RefCell<MipsScratch> =
            std::cell::RefCell::new(MipsScratch::default());
    }
    struct MipsScratchGuard(MipsScratch);
    impl Drop for MipsScratchGuard {
        fn drop(&mut self) {
            self.0.seen_idx.clear();
            self.0.barriers.clear();
            self.0.wave_reads.clear();
            self.0.wave_writes.clear();
            self.0.arenas.clear();
            self.0.handles.clear();
            MIPS_SCRATCH.with(|s| *s.borrow_mut() = std::mem::take(&mut self.0));
        }
    }
    let mut mscratch =
        MipsScratchGuard(MIPS_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut())));
    let MipsScratch {
        seen_idx,
        barriers,
        wave_reads,
        wave_writes,
        arenas,
        handles,
    } = &mut mscratch.0;
    let mut seen: Vec<Seen<'_>> = Vec::with_capacity(ops.len());
    let mut shows = Vec::new();
    let mut buffers = Vec::new();
    let mut gpu_holds = Vec::new();
    // SAFETY: the list's last submission finished; live textures and
    // upload buffers (retired below, held until then), footprints and
    // subresources inside them.
    enum WaveCopy {
        Upload { dst: usize, op: usize },
        GpuUpload { dst: usize, op: usize },
        Copy { src: usize, dst: usize, op: usize },
    }
    let sent = unsafe {
        (|| -> windows::core::Result<()> {
            let mut wave_ops: Vec<WaveCopy> = Vec::with_capacity(ops.len());
            let flush_wave =
                |seen: &[Seen<'_>],
                 barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
                 wave_ops: &mut Vec<WaveCopy>,
                 wave_reads: &mut crate::host::FastSet<usize>,
                 wave_writes: &mut crate::host::FastSet<usize>| {
                    if !barriers.is_empty() {
                        list.ResourceBarrier(barriers);
                        barriers.clear();
                    }
                    for item in wave_ops.drain(..) {
                        match item {
                            WaveCopy::Upload { dst, op } => {
                                let Op::Upload { buffer, copies, .. } = &ops[op] else {
                                    continue;
                                };
                                for &(subresource, footprint) in copies {
                                    let to = copy_placed(seen[dst].texture, subresource);
                                    let from = copy_from(buffer, footprint);
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                            WaveCopy::GpuUpload { dst, op } => {
                                let Op::GpuUpload {
                                    subresource,
                                    prepared,
                                    ..
                                } = &ops[op]
                                else {
                                    continue;
                                };
                                crate::detile_gpu::record(&list, prepared);
                                let to = copy_placed(seen[dst].texture, *subresource);
                                let from = copy_from(&prepared.output, prepared.footprint);
                                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                // The arena can hold another mip in this list or a
                                // later submission; each segment starts in common.
                                list.ResourceBarrier(&[transition(
                                    &prepared.output,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    D3D12_RESOURCE_STATE_COMMON,
                                )]);
                            }
                            WaveCopy::Copy { src, dst, op } => {
                                let Op::Copy { subresources, .. } = &ops[op] else {
                                    continue;
                                };
                                for &(source, destination) in subresources {
                                    let to = copy_placed(seen[dst].texture, destination);
                                    let from = copy_placed(seen[src].texture, source);
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                        }
                    }
                    wave_reads.clear();
                    wave_writes.clear();
                };
            for (op_idx, op) in ops.iter().enumerate() {
                match op {
                    Op::Upload {
                        into,
                        buffer,
                        arena,
                        ..
                    } => {
                        if arena.is_none() {
                            buffers.push(buffer.clone());
                        }
                        if let Some(a) = arena {
                            arenas.push(*a);
                        }
                        let Some(i) = find(&mut seen, seen_idx, into) else {
                            continue;
                        };
                        if wave_reads.contains(&i) {
                            flush_wave(&seen, barriers, &mut wave_ops, wave_reads, wave_writes);
                        }
                        move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, barriers);
                        wave_writes.insert(i);
                        wave_ops.push(WaveCopy::Upload { dst: i, op: op_idx });
                    }
                    Op::GpuUpload { into, prepared, .. } => {
                        if let Some(a) = prepared.arena {
                            arenas.push(a);
                        }
                        gpu_holds.push(prepared.clone());
                        let Some(i) = find(&mut seen, seen_idx, into) else {
                            continue;
                        };
                        if wave_reads.contains(&i) {
                            flush_wave(&seen, barriers, &mut wave_ops, wave_reads, wave_writes);
                        }
                        move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, barriers);
                        wave_writes.insert(i);
                        wave_ops.push(WaveCopy::GpuUpload { dst: i, op: op_idx });
                    }
                    Op::Copy { from, into, .. } => {
                        let (Some(f), Some(i)) = (
                            find(&mut seen, seen_idx, from),
                            find(&mut seen, seen_idx, into),
                        ) else {
                            continue;
                        };
                        if wave_writes.contains(&f) || wave_reads.contains(&i) {
                            flush_wave(&seen, barriers, &mut wave_ops, wave_reads, wave_writes);
                        }
                        move_to(&mut seen, f, D3D12_RESOURCE_STATE_COPY_SOURCE, barriers);
                        move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, barriers);
                        wave_reads.insert(f);
                        wave_writes.insert(i);
                        wave_ops.push(WaveCopy::Copy {
                            src: f,
                            dst: i,
                            op: op_idx,
                        });
                    }
                    Op::Shows { handle, hosted } => {
                        let _ = find(&mut seen, seen_idx, hosted);
                        shows.push((*handle, hosted.clone()));
                    }
                }
            }
            flush_wave(&seen, barriers, &mut wave_ops, wave_reads, wave_writes);
            for i in 0..seen.len() {
                let rest = seen[i].hosted.rest();
                move_to(&mut seen, i, rest, barriers);
            }
            if !barriers.is_empty() {
                list.ResourceBarrier(barriers);
            }
            host.finish_graphics_list(&list, prefix)?;
            Ok(())
        })()
    };
    if let Err(e) = sent {
        fail(format_args!(
            "the mip handles' copies could not be sent ({e})"
        ));
    }
    for s in &seen {
        s.hosted.drained();
    }
    for (handle, hosted) in &shows {
        hosted.set_sent(number);
        handles.push(*handle);
    }
    // Exchanged handles wait behind the registry entry until this drain sends
    // their copies: publish all of them under one registry lock and one mips
    // lock instead of locking once per handle.
    crate::texevents::handles_sent(&shows);
    crate::mips::sent_many(handles);
    keep_small(number, (lease, list), Vec::new());
    crate::host::trail(|| {
        format!(
            "mips_send recorded submission={number} ops={} shows={}",
            ops.len(),
            shows.len()
        )
    });
    // Until this submission has finished (it is counted started).
    crate::texevents::sent_uploads(number, arenas);
    retire_unique_upload_buffers(buffers);
    retire(gpu_holds);
    drop(seen);
    drop(ops);
    let (slots, creation_slots) = crate::texevents::mip_slots_to_remake(handles);
    crate::mips::remade((slots.len() + creation_slots.len()) as u64);
    for slot in slots {
        crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
    }
    for slot in creation_slots {
        crate::descriptor::mirror_now(slot);
    }
}

/// Ahead of submission `number`'s lists: the uploads of
/// `crate::texevents` into title texture objects' host copies (the
/// video planes). One list takes each texture from the layouts the
/// lists submitted so far left it in to the copy destination layout
/// where those do not hold a copy's write (`crate::barriers::bracket`),
/// copies every upload in event order, and takes it back.
pub(crate) fn object_send(
    host: &Host,
    number: u64,
    prefix: Option<&mut Vec<Option<ID3D12CommandList>>>,
) {
    let _zone = luna_tracy::zone!("object_send");
    let uploads = crate::texevents::take_objects(number);
    if uploads.is_empty() {
        return;
    }
    host.graphics_send(crate::queues::SEND_OBJECT_TEXTURES, |t| {
        uploads
            .iter()
            .any(|u| t.touches_texture(std::sync::Arc::as_ptr(&u.host) as usize))
    });
    // Each texture is taken once to the copy layout and once out of it.
    let mut seen =
        crate::host::FastSet::with_capacity_and_hasher(uploads.len(), Default::default());
    let mut to_copy = Vec::new();
    let mut back = Vec::new();
    for u in &uploads {
        if !seen.insert(std::sync::Arc::as_ptr(&u.host) as usize) {
            continue;
        }
        let (there, from) = crate::barriers::bracket(&u.host, crate::barriers::ACCESS_COPY_DEST);
        to_copy.extend(there);
        back.extend(from);
    }
    let Some((lease, list)) = host.small_list() else {
        fail(format_args!(
            "no host list for the texture events' uploads into texture objects"
        ));
    };
    crate::cardzones::layer(&list, true, "layer: uploads into texture objects");
    // SAFETY: the list's last submission finished; live textures and
    // upload buffers (retired below, held until then), footprints
    // inside them.
    let sent = unsafe {
        (|| -> windows::core::Result<()> {
            crate::barriers::record_textures(&list, &to_copy);
            for u in &uploads {
                for &(subresource, footprint) in &u.copies {
                    let to = copy_placed(&u.host.texture, subresource);
                    let from = copy_from(&u.buffer, footprint);
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
            }
            crate::barriers::record_textures(&list, &back);
            host.finish_graphics_list(&list, prefix)?;
            Ok(())
        })()
    };
    if let Err(e) = sent {
        fail(format_args!(
            "the texture events' uploads into texture objects could not be sent ({e})"
        ));
    }
    keep_small(number, (lease, list), Vec::new());
    // Until this submission has finished (it is counted started).
    let mut retired_buffers = Vec::new();
    let mut retired_hosts = Vec::with_capacity(uploads.len());
    for u in uploads {
        if u.arena.is_none() {
            retired_buffers.push(u.buffer);
        }
        retired_hosts.push(u.host);
    }
    retire((retired_buffers, retired_hosts));
}
