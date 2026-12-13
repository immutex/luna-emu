use super::counts::*;
use super::detile::*;
use super::handles::*;
use super::kept::*;
use super::notes::*;
use super::ops::*;
use super::store::*;
use super::types::*;
use super::*;

/// The store's textures `r` uses (its found changes', the one it shows) are
/// let go: those no other user holds are kept ([`Store::release`]).
pub(super) fn let_go(store: &mut Store, r: &Record) {
    for c in r.changes.iter().filter(|c| c.found) {
        if let (Some(name), Some(hosted)) = (c.name, &c.hosted) {
            store.release(name, hosted);
        }
    }
    if let (Some(name), Some((_, _, hosted))) = (r.shown_name, &r.shown) {
        store.release(name, hosted);
    }
}

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of the console's device method 0x230 as the title's view writer
/// built them (`resource` the texture's description, `desc` the view's, with
/// the handle where the address was: words 10 and 11), and the slot. The
/// slot is made at the next submission after the texture's copies; a handle
/// with no texture yet, or not known, gets a null slot.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
pub unsafe extern "system" fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() {
        premise(UNKNOWN, || "a view of a handle with no description".into());
        return;
    }
    // SAFETY: the caller's descriptions.
    let (resource, desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&resource, &desc, slot, false);
}

/// [`view`], also for device method 0x230 called with a handle
/// (`via_device`: a view writer the front end does not replace; counted).
pub(crate) fn view_of(resource: &[u32; 14], desc: &[u32; 16], slot: u64, via_device: bool) {
    let _zone = luna_tracy::zone_fine!("mips: a view of a handle");
    let handle = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    add(if via_device { VIEWS_DEVICE } else { VIEWS }, 1);
    let first = crate::resource::first_mip(desc);
    with_mips(|m| match record(m, handle) {
        Err(kind) => premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}")),
        Ok(r) => {
            if crate::resource::placed_desc_key(resource) != r.key {
                let (texinfo, class) = (r.range.texinfo, r.range.class);
                premise(OTHER_DESC, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) with description \
                         {resource:x?}, not the handle's {:x?}",
                        r.key
                    )
                });
            }
            // Levels below those shown that a change still on its way
            // brings: the title swapped them in before their reads landed.
            if let Some((shown, ..)) = r.shown
                && first < shown
                && r.changes.iter().any(|c| c.first <= first)
            {
                premise(UNLANDED, || {
                    format!(
                        "a view of handle {handle:#x} from level {first}, whose reads have not all landed (shown from {shown})"
                    )
                });
            }
        }
    });
    if slot != 0 {
        crate::descriptor::write_mip_view(slot, View::Placed(false, *resource, *desc));
    }
}

/// Where a storage request's destination `[at, at + len)` lies.
pub enum Destination {
    /// In title memory (none of this module's).
    Title,
    /// Inside a transient buffer ([`read_into`]): written there, in the
    /// memory the hold keeps until the request has ended ([`landed`]).
    Buffer(Hold),
    /// At a handle, or partly inside a buffer: no memory to write (counted,
    /// said once).
    Refused,
}

/// Where the storage queue writes a request's bytes, asked when the request
/// is enqueued and kept with it to its end (`luna_hle` dstorage
/// `enqueue_request`, `into_destination`, [`landed`]): from then on the
/// request names the memory, so a buffer's memory is held from then on.
pub fn destination(at: usize, len: usize) -> Destination {
    if is_handle(at as u64) {
        premise(OUTSIDE, || {
            format!("a read names {at:#x}+{len:#x}: a handle, as its destination")
        });
        return Destination::Refused;
    }
    if BUFFERS.load(Relaxed) == 0 {
        return Destination::Title;
    }
    let end = at.saturating_add(len);
    let found = with_mips(|m| {
        let before = m
            .buffers
            .range(..=at)
            .next_back()
            .filter(|&(&a, b)| a + b.memory.len > at);
        let after = m.buffers.range(at..end).next().filter(|&(&a, _)| a > at);
        match (before, after) {
            (Some((&a, b)), None) if end <= a + b.memory.len => Some(Destination::Buffer(Hold {
                memory: b.memory.clone(),
                from: at - a,
                len,
            })),
            (None, None) => Some(Destination::Title),
            _ => None,
        }
    });
    found.unwrap_or_else(|| {
        premise(OUTSIDE, || {
            format!("a read into {at:#x}+{len:#x} runs past a mip handle's buffer")
        });
        Destination::Refused
    })
}

/// Adds `[from, to)` to `landed` (a buffer's pieces landed: disjoint ranges,
/// start to end), joined with those it meets or touches: the bytes it adds
/// to those covered, and whether it meets bytes already landed.
pub(super) fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> (usize, bool) {
    let joined: Vec<(usize, usize)> = landed
        .range(..=to)
        .rev()
        .take_while(|&(_, &end)| end >= from)
        .map(|(&s, &e)| (s, e))
        .collect();
    let (mut start, mut end, mut before, mut twice) = (from, to, 0, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        before += e - s;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    (end - start - before, twice)
}

/// A storage request into `into` ended, `ok` or failed (`luna_hle`
/// dstorage, on the worker, before the status entry after it is written).
/// If that lies in a transient buffer, the bytes it names are landed; the
/// buffer whose every byte has then landed is detiled here and its uploads
/// queued, and the changes this completes are completed here. The request's
/// hold on the buffer's memory goes at the end.
pub fn landed(into: Destination, ok: bool) {
    let Destination::Buffer(hold) = into else {
        return;
    };
    if hold.len == 0 {
        return;
    }
    // The buffer, once all its bytes have landed, with what its change
    // needs for the detiling (or, a read for the check, the found texture).
    enum Work {
        Change {
            id: u64,
            shape: Arc<Shape>,
            hosted: Arc<Hosted>,
            new: (u32, u32),
            cpu: bool,
            capped: bool,
            image: Image,
            origin: (Kind, bool),
        },
        Check(Box<Check>, Image),
    }
    type Image = Option<(Option<luna_formats::texture::Layout>, u32)>;
    let complete = with_mips(|m| {
        // The hold keeps the memory, so no other buffer starts at its
        // address: the entry there, if any, is the hold's buffer. None: every
        // byte of it had landed before, all this request's among them.
        let start = hold.memory.at as usize;
        let (from, len) = (hold.from, hold.len);
        let Some(b) = m.buffers.get_mut(&start) else {
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of a buffer at {start:#x} landed after all its bytes had"
                )
            });
            return None;
        };
        let size = b.memory.len;
        if from + len > size {
            // (Not by `destination`, which refuses it: its bytes are not
            // counted.)
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} runs past it"
                )
            });
            return None;
        }
        let (added, twice) = cover(&mut b.landed, from, from + len);
        b.covered += added;
        b.failed |= !ok;
        if twice {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} brings bytes \
                     that had landed (requests that overlap): counted once"
                )
            });
        }
        if b.covered < size {
            return None;
        }
        let mut b = m.buffers.remove(&start)?;
        BUFFERS.fetch_sub(1, Relaxed);
        let handle = b.handle;
        if b.failed {
            premise(UNLANDED, || {
                format!(
                    "a read into handle {handle:#x}'s buffer failed: its levels are not uploaded"
                )
            });
        }
        // A read for the check alone: compared whether the handle lives or
        // not, with no change to wait for it.
        if let Some(check) = b.check.take() {
            if b.failed {
                return None;
            }
            let image = (check.shifted && check.first > 0)
                .then(|| (shifted_layout(&check.key, check.first), check.first));
            return Some((b, Work::Check(check, image)));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else {
            return None;
        };
        let id = b.change?;
        let cpu = r.range.cpu_read;
        let origin = (r.range.kind, r.range.shifted);
        let c = r.changes.iter_mut().find(|c| c.id == id)?;
        c.read_failed |= b.failed;
        if let (Some(shape), Some(hosted), false) =
            (c.shape.clone(), c.hosted.clone(), c.read_failed)
        {
            let image = (r.range.shifted && c.first > 0)
                .then(|| (shifted_layout(&r.key, c.first), c.first));
            return Some((
                b,
                Work::Change {
                    id,
                    shape,
                    hosted,
                    new: c.new,
                    cpu,
                    capped: c.capped,
                    image,
                    origin,
                },
            ));
        }
        // Retire this buffer even when the change cannot publish.
        c.open -= 1;
        advance(&mut m.store, handle, r);
        None
    });
    let Some((b, work)) = complete else { return };
    let handle = b.handle;
    let shifted_image = |image: Image| match image {
        Some((Some(layout), first)) => Some((layout, first)),
        Some((None, first)) => {
            premise(PLACE, || {
                format!(
                    "the layout library knows no console layout of handle {handle:#x}'s description shifted to level \
                     {first}: its read is detiled by the full one"
                )
            });
            None
        }
        None => None,
    };
    // SAFETY: every byte of it has landed.
    let bytes = unsafe { b.memory.bytes() };
    let (id, d, shape, new, origin) = match work {
        Work::Check(check, image) => {
            let image = shifted_image(image);
            let d = detile(
                &check.shape,
                &check.hosted,
                check.new,
                b.offset,
                bytes,
                false,
                false,
                image.as_ref(),
                DETILED_BYTES,
                true,
                false,
            );
            // (Its upload is not queued: the found texture stays as it is.
            // What the detile cut for it is given back, not sent.)
            let mut d = d;
            if let Some(upload) = d.upload.take() {
                discard_ops([upload]);
            }
            discard_ops(std::mem::take(&mut d.gpu));
            compare(&check, handle, &d.hashes);
            return;
        }
        Work::Change {
            id,
            shape,
            hosted,
            new,
            cpu,
            capped,
            image,
            origin,
        } => {
            // Create the host D3D12 texture on this DirectStorage worker thread
            // so `mips_send` does not pay `CreateHeap`/`CreatePlacedResource`
            // under the global submission lock.
            let _ = hosted.texture(crate::texevents::Maker::Thread);
            let image = shifted_image(image);
            let d = detile(
                &shape,
                &hosted,
                new,
                b.offset,
                bytes,
                cpu,
                capped,
                image.as_ref(),
                DETILED_BYTES,
                kept_check(),
                true,
            );
            (id, d, shape, new, origin)
        }
    };
    if d.misplaced {
        let (offset, size) = (b.offset, b.memory.len);
        premise(PLACE, || {
            format!(
                "a read {offset:#x}+{size:#x} of handle {handle:#x} does not hold whole the levels {}..{} it brings where \
                 the layout puts them (size {:#x}, slice size {:#x}, {} slices, {:?}, thick {}, {} samples): what it \
                 does not hold whole is not uploaded",
                new.0,
                new.1,
                shape.layout().size,
                shape.layout().slice_size,
                shape.layout().slices,
                shape.layout().desc.dimension,
                shape.layout().thick,
                shape.layout().desc.samples,
            )
        });
    }
    // The buffer goes here, its bytes in upload memory: the map's reference
    // to its memory with it, which the memory outlives while a request still
    // holds it.
    drop(b);
    // Hoisted out of the handles' lock: where the record or its change has
    // gone, or the read failed, they are discarded (their arena pieces given
    // back, never sent); otherwise they queue as one.
    let mut pending = Vec::new();
    if let Some(upload) = d.upload {
        pending.push(upload);
    }
    pending.extend(d.gpu);
    with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else {
            discard_ops(pending);
            return;
        };
        let Some(c) = r.changes.iter_mut().find(|c| c.id == id) else {
            discard_ops(pending);
            return;
        };
        // Queued under the handles' lock, before a completion it allows.
        if c.read_failed {
            discard_ops(pending);
        } else {
            queue(pending);
            c.cpu_slices.extend(d.cpu);
            c.done.extend(d.done);
            c.hashes.extend(
                d.hashes
                    .into_iter()
                    .map(|(piece, hash)| (piece, (hash, origin.0, origin.1))),
            );
        }
        c.open -= 1;
        advance(&mut m.store, handle, r);
    });
}
