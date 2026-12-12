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
    // the lists that may still read them (`crate::texevents::linger`).
    for (handle, hosted) in drained.unbind {
        crate::texevents::linger(handle, hosted, number);
    }
    if !drained.uploads.is_empty() {
        // (Its textures are the title's streamed ones, named by views
        // in heaps: not tracked per flight.)
        host.graphics_send(crate::queues::SEND_EVENT_TEXTURES, |_| false);
        let read = crate::texevents::shader_read();
        let Some((lease, list)) = host.small_list() else {
            fail(format_args!("no host list for the texture events' uploads"));
        };
        crate::cardzones::layer(&list, true, "layer: texture uploads");
        // Each texture moves once to the copy state and once out of it,
        // however many uploads of it the drain has.
        let mut seen = crate::host::FastSet::with_capacity_and_hasher(
            drained.uploads.len(),
            Default::default(),
        );
        // (Each with its texture, made here if neither the texture
        // thread nor a slot needed it yet; one the host had no memory
        // for has no copy and no state.)
        let textures: Vec<(&crate::texevents::Hosted, &ID3D12Resource)> = drained
            .uploads
            .iter()
            .map(|u| &*u.hosted)
            .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
            .filter_map(|h| Some((h, h.texture(crate::texevents::Maker::Drain)?)))
            .collect();
        let to_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
            .iter()
            .filter(|(h, _)| h.ready())
            .map(|(_, texture)| transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect();
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = textures
            .iter()
            .map(|(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read))
            .collect();
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held by the drain until then),
        // footprints inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for upload in &drained.uploads {
                    let Some((buffer, copies)) = upload.copies() else {
                        continue;
                    };
                    let Some(texture) = upload.hosted.made() else {
                        continue;
                    };
                    for (subresource, footprint) in copies {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                SubresourceIndex: subresource,
                            },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: footprint,
                            },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                if !to_read.is_empty() {
                    list.ResourceBarrier(&to_read);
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
    let mut sent_arenas = Vec::with_capacity(drained.uploads.len());
    let mut own_buffers = Vec::new();
    for upload in drained.uploads {
        if let Some(arena) = upload.arena() {
            sent_arenas.push(arena);
        } else if let Some(buffer) = upload.buffer() {
            own_buffers.push(buffer);
        }
    }
    retire_unique_upload_buffers(own_buffers);
    crate::texevents::sent_uploads(number, &sent_arenas);
    for handle in drained.mirrors {
        crate::descriptor::mirror_now(handle);
    }
    // (`LARP_FILLED_LEVELS`) Slots whose texture's first level with bytes changed.
    for handle in drained.remakes {
        crate::descriptor::remake(handle, crate::descriptor::host::By::Drain);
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
    let mut seen: Vec<Seen<'_>> = Vec::with_capacity(ops.len());
    let mut seen_idx: crate::host::FastMap<usize, usize> =
        crate::host::FastMap::with_capacity_and_hasher(ops.len(), Default::default());
    let mut shows = Vec::new();
    let mut buffers = Vec::new();
    let mut arenas = Vec::new();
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
            let mut barriers = Vec::with_capacity(ops.len().min(64));
            let mut wave_ops: Vec<WaveCopy> = Vec::with_capacity(ops.len());
            let mut wave_reads: crate::host::FastSet<usize> = Default::default();
            let mut wave_writes: crate::host::FastSet<usize> = Default::default();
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
                                    let to = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(seen[dst].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                            SubresourceIndex: subresource,
                                        },
                                    };
                                    let from = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(buffer),
                                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                            PlacedFootprint: footprint,
                                        },
                                    };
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
                                let to = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(seen[dst].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        SubresourceIndex: *subresource,
                                    },
                                };
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&prepared.output),
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        PlacedFootprint: prepared.footprint,
                                    },
                                };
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
                                    let to = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(seen[dst].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                            SubresourceIndex: destination,
                                        },
                                    };
                                    let from = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(seen[src].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                            SubresourceIndex: source,
                                        },
                                    };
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
                        let Some(i) = find(&mut seen, &mut seen_idx, into) else {
                            continue;
                        };
                        if wave_reads.contains(&i) {
                            flush_wave(
                                &seen,
                                &mut barriers,
                                &mut wave_ops,
                                &mut wave_reads,
                                &mut wave_writes,
                            );
                        }
                        move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                        wave_writes.insert(i);
                        wave_ops.push(WaveCopy::Upload { dst: i, op: op_idx });
                    }
                    Op::GpuUpload { into, prepared, .. } => {
                        if let Some(a) = prepared.arena {
                            arenas.push(a);
                        }
                        gpu_holds.push(prepared.clone());
                        let Some(i) = find(&mut seen, &mut seen_idx, into) else {
                            continue;
                        };
                        if wave_reads.contains(&i) {
                            flush_wave(
                                &seen,
                                &mut barriers,
                                &mut wave_ops,
                                &mut wave_reads,
                                &mut wave_writes,
                            );
                        }
                        move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                        wave_writes.insert(i);
                        wave_ops.push(WaveCopy::GpuUpload { dst: i, op: op_idx });
                    }
                    Op::Copy { from, into, .. } => {
                        let (Some(f), Some(i)) = (
                            find(&mut seen, &mut seen_idx, from),
                            find(&mut seen, &mut seen_idx, into),
                        ) else {
                            continue;
                        };
                        if wave_writes.contains(&f) || wave_reads.contains(&i) {
                            flush_wave(
                                &seen,
                                &mut barriers,
                                &mut wave_ops,
                                &mut wave_reads,
                                &mut wave_writes,
                            );
                        }
                        move_to(
                            &mut seen,
                            f,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            &mut barriers,
                        );
                        move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                        wave_reads.insert(f);
                        wave_writes.insert(i);
                        wave_ops.push(WaveCopy::Copy {
                            src: f,
                            dst: i,
                            op: op_idx,
                        });
                    }
                    Op::Shows { handle, hosted } => {
                        let _ = find(&mut seen, &mut seen_idx, hosted);
                        shows.push((*handle, hosted.clone()));
                    }
                }
            }
            flush_wave(
                &seen,
                &mut barriers,
                &mut wave_ops,
                &mut wave_reads,
                &mut wave_writes,
            );
            for i in 0..seen.len() {
                let rest = seen[i].hosted.rest();
                move_to(&mut seen, i, rest, &mut barriers);
            }
            if !barriers.is_empty() {
                list.ResourceBarrier(&barriers);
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
        // One exchanged with no drain's copies behind it waited behind
        // the handle's entry: it is the entry from here on, before the
        // handle's slots are made again below.
        crate::texevents::handle_sent(*handle, hosted);
        // A loaded handle's upload is on the queue ahead of anything
        // sent from here on (`crate::mips::level_image`).
        crate::mips::sent(*handle);
    }
    keep_small(number, (lease, list), Vec::new());
    crate::host::trail(|| {
        format!(
            "mips_send recorded submission={number} ops={} shows={}",
            ops.len(),
            shows.len()
        )
    });
    // Until this submission has finished (it is counted started).
    crate::texevents::sent_uploads(number, &arenas);
    retire_unique_upload_buffers(buffers);
    retire(gpu_holds);
    drop(seen);
    drop(ops);
    let handles: Vec<u64> = shows.into_iter().map(|(handle, _)| handle).collect();
    let (slots, creation_slots) = crate::texevents::mip_slots_to_remake(&handles);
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
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&u.host.texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: subresource,
                        },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&u.buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: footprint,
                        },
                    };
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
