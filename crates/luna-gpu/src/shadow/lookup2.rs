use super::cardmem::*;
use super::fedlookup::*;
use super::nullpage::*;
use super::paddedrep::*;
use super::*;

/// [`found`] by the table of title buffers.
///
/// The table's lock protects the table; the host's calls that make a copy
/// are made with no lock of the table held, since every recording thread's
/// find waits for its write lock. So an ask that finds no copy decides what
/// to make under the read lock ([`Plan`], [`Seen`]), makes it with no lock
/// held, and stores it under the write lock with the entry looked up again:
/// if the buffer that holds the ask, its end or its class changed
/// meanwhile, it starts over; if another thread stored a usable copy
/// first, that one is the answer. A copy made and not stored is dropped
/// with the table let go; no submission named it, so it is not retired.
/// What its making counted (the host's account of its memory, the copies
/// alive, the bytes of copies in the card's memory, the small copies) its
/// drop takes back (`impl Drop for Shadow`).
#[track_caller]
pub(super) fn lookup(address: u64, len: u64, end: u64) -> Option<Arc<Shadow>> {
    // Upload memory made for a copy's first upload ([`first_sends`]),
    // carried to the next try. Declared before the table's guards: what is
    // left of it is dropped after they are let go.
    let mut upload: Option<crate::staging::Made> = None;
    'ask: loop {
        // Most asks find the buffer's copy made and its class as it was:
        // under the read lock, which all recording threads share. Else what
        // to make is decided there.
        let (key, seen, plan) = {
            let map = buffers();
            let Some((key, from, until)) = holding_span(&map, address, end) else {
                return missed(map, address, end, len);
            };
            let entry = &map[&key];
            if let Some(shadow) = &entry.shadow {
                // The fed heap, which is no buffer object's: its copy stands
                // until the table is opened, and the thread keeps the answer
                // (under the read lock: the count is the table's as read).
                if entry.object.is_none() && shadow.fed {
                    #[cfg(feature = "diagnostics")]
                    KEPT_ASKS[1].fetch_add(1, Ordering::Relaxed);
                    keep(Kept {
                        opened: OPENED.load(Ordering::Acquire),
                        from,
                        until,
                        end: entry.end,
                        copy: std::rc::Rc::new(shadow.clone()),
                    });
                }
                match &entry.object {
                    // A buffer object in its class: its copy as made.
                    Some(object) if object.in_class() => return Some(shadow.clone()),
                    // One that left its class: once its uploaded copy is
                    // replaced (below), the mirrored copy.
                    Some(_) if shadow.uploaded.is_some() => {}
                    _ => {
                        note_small(shadow);
                        return Some(shadow.clone());
                    }
                }
            }
            let bytes = entry.end - key.0;
            let plan = match &entry.object {
                // A buffer object in its class: its copy is made at its first
                // use, and title memory's bytes go up to it ahead of the next
                // submission. Once it has left the class: its copy goes (the
                // lists and views holding it keep it) and another is made as
                // for any title buffer.
                Some(object) if object.in_class() => Plan::Uploaded(object.clone()),
                _ if crate::regions::owned(key.0 as usize, bytes as usize) => Plan::Owned,
                // The title's graphics heap, whatever the size: fed in the
                // card's memory, another title buffer inside it sharing its
                // copy. While the card buffer is not yet made, the heap's own
                // title buffer is what is fed, whichever buffer of the heap is
                // asked for first ([`heap_buffer`]).
                _ if crate::regions::in_graphics_heap(key.0 as usize, (key.0 + bytes) as usize)
                    && crate::heapfeed::feeding(key.0, bytes) =>
                {
                    let heap = if crate::heapfeed::on() && !crate::heapfeed::made() {
                        heap_buffer(&map, key)
                    } else {
                        None
                    };
                    let (from, to) = heap.unwrap_or((key.0, key.0 + bytes));
                    Plan::Fed(from, to)
                }
                _ => Plan::Mirrored,
            };
            (key, Seen::of(entry), plan)
        };
        let bytes = seen.end - key.0;
        // Made with no lock held.
        let (copy, needs_zero_size) = match plan {
            Plan::Uploaded(object) => {
                let (s, nz) = Shadow::uploaded_copy(object)?;
                (Arc::new(s), nz)
            }
            Plan::Owned => {
                let (s, nz) = Shadow::owned_copy(key.0, bytes, false)?;
                (Arc::new(s), nz)
            }
            Plan::Fed(from, to) => match fed_for(key.0, bytes, from, to) {
                Some(fed) => (fed, 0),
                None => (Arc::new(mirrored(key.0, bytes)?), 0),
            },
            Plan::Mirrored => (Arc::new(mirrored(key.0, bytes)?), 0),
        };
        // Whether no upload memory could be made for its first upload: it
        // is stored without one.
        let mut no_memory = false;
        // Stored under the write lock, the entry found again.
        loop {
            let mut map = buffers_mut();
            let entry = match holding(&map, address, end) {
                Some(k) if k == key => map.get_mut(&key).filter(|e| seen.holds(e)),
                _ => None,
            };
            let Some(entry) = entry else {
                drop(map);
                lost(copy);
                continue 'ask;
            };
            // An uploaded copy of a buffer object that left its class is
            // replaced; any other copy another thread stored is the answer.
            let stale =
                !seen.in_class && entry.shadow.as_ref().is_some_and(|s| s.uploaded.is_some());
            if !stale && let Some(shadow) = &entry.shadow {
                let shadow = shadow.clone();
                drop(map);
                lost(copy);
                note_small(&shadow);
                return Some(shadow);
            }
            // A taken buffer whose title memory holds bytes the CPU wrote
            // (read here: a close may have said so since the plan) and a
            // buffer object: their bytes go up once, ahead of the next
            // submission, queued before another thread can find the copy
            // ([`first_sends`]).
            let first = copy.uploaded.is_some() || (entry.taken && entry.upload && copy.taken);
            let direct_mapped = !copy.direct_data.is_null() && copy.readback.is_none();
            let sends = if first && !no_memory && !direct_mapped {
                match first_sends(copy.len, &mut upload) {
                    Ok(sends) => Some(sends),
                    Err(want) => {
                        // Nothing stored: both locks let go while it is made.
                        drop(map);
                        drop(upload.take());
                        match want.make() {
                            Some(made) => upload = Some(made),
                            None => no_memory = true,
                        }
                        continue;
                    }
                }
            } else {
                None
            };
            if let Some(object) = &copy.uploaded {
                object.first_use();
            }
            if let Some(rb) = &copy.readback {
                rb.copy_made(&copy);
            }
            if first && copy.uploaded.is_none() {
                entry.upload = false;
            }
            let old = if stale { entry.shadow.take() } else { None };
            if old.is_some() {
                crate::descriptor::stage::changed(key.0, entry.end);
            }
            if direct_mapped {
                // Populate initial data and zero any reused slab tail directly
                // into GPU_UPLOAD VRAM before publishing `entry.shadow` so no
                // concurrent thread can submit a draw reading stale bytes.
                if first {
                    owned_upload_direct(&copy, Upload::First);
                    if needs_zero_size > copy.len {
                        let tail = (needs_zero_size - copy.len) as usize;
                        // SAFETY: `[copy.len, needs_zero_size)` lies inside the
                        // mapped `GPU_UPLOAD` buffer of `size == needs_zero_size` bytes.
                        unsafe {
                            std::ptr::write_bytes(copy.direct_data.add(copy.len as usize), 0, tail)
                        };
                        wc_sfence();
                    }
                } else if needs_zero_size > 0 {
                    // SAFETY: `direct_data` covers `needs_zero_size` bytes.
                    unsafe { std::ptr::write_bytes(copy.direct_data, 0, needs_zero_size as usize) };
                    wc_sfence();
                }
            } else if needs_zero_size > 0 {
                if sends.is_some() {
                    if copy.len < needs_zero_size {
                        crate::ownedslab::queue_zero_range(
                            &copy.buffer,
                            copy.len,
                            needs_zero_size - copy.len,
                        );
                    }
                } else {
                    crate::ownedslab::queue_zero_range(&copy.buffer, 0, needs_zero_size);
                }
            }
            // Registered before the copy is published (#5561): a sweep
            // that finds the entry must already find it in CARDED.
            if copy.card.is_some() {
                let mut carded = CARDED.lock_or_poison();
                carded.retain(|w| w.strong_count() > 0);
                carded.push(Arc::downgrade(&copy));
            }
            entry.shadow = Some(copy.clone());
            drop(map);
            if !direct_mapped {
                match sends {
                    Some((sends, piece)) => owned_upload_held(sends, piece, &copy, Upload::First),
                    None if first => no_upload(&copy, Upload::First),
                    None => {}
                }
            }
            if let Some(old) = old {
                crate::host::retire(old);
            }
            note_small(&copy);
            return Some(copy);
        }
    }
}
