use super::fedlookup::*;
use super::livestats::*;
use super::*;

impl super::Shadow {
    /// Whether what shaders write stays in the host buffer with nothing to
    /// declare, compare or copy back: the fed heap (its card buffer holds
    /// the card's writes alone).
    pub(crate) fn writes_stay(&self) -> bool {
        self.fed
    }

    /// The readback object this is the copy of (`crate::copyback`).
    pub(crate) fn readback(&self) -> Option<&Arc<crate::copyback::readbacks::Readback>> {
        self.readback.as_ref()
    }

    /// Whether this is the copy of a buffer object of `crate::bufobj`'s
    /// class ([`Shadow::uploaded_copy`]).
    pub(crate) fn uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): the buffer
    /// object this is the copy of.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn object(&self) -> Option<&Arc<crate::bufobj::Object>> {
        self.uploaded.as_ref()
    }

    /// The copy of the buffer object `object` (`crate::bufobj`): as
    /// [`Shadow::owned_copy`]'s, a buffer in the card's memory of the
    /// object's size on 64 KiB, made zeroed (or queued for GPU tail/full
    /// zeroing when placed in a reused slab range), that no CPU maps;
    /// counted apart from the copies of memory the GPU owns.
    /// Returns `(shadow, needs_zero_bytes)`.
    pub(super) fn uploaded_copy(object: Arc<crate::bufobj::Object>) -> Option<(Shadow, u64)> {
        let (start, len) = (object.start as u64, object.len as u64);
        let size = len.next_multiple_of(1 << 16);
        let mut needs_zero_bytes = 0u64;
        let mut direct_data = std::ptr::null_mut();
        let buffer = if size > 0
            && fed_gpu_upload_enabled()
            && let Some((buffer, ptr, nz)) = direct_uav_copy(size)
        {
            direct_data = ptr;
            needs_zero_bytes = nz;
            buffer
        } else if size > 0
            && let Some((heap, offset, needs_zero, placed)) = crate::ownedslab::place(size)
            && let Some(buffer) = host()?
                .uav_buffer_from(&heap, offset, size)
                .filter(|buffer| crate::poolheap::hold(buffer, &heap))
        {
            crate::ownedslab::attach(&buffer, placed);
            if needs_zero {
                needs_zero_bytes = size;
            }
            buffer
        } else {
            host()?.uav_buffer(crate::hostmem::Pool::Copies, size)?
        };
        crate::host::name(&buffer, || {
            format!("buffer object {start:#x}+{len:#x}, uploaded")
        });
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.direct_data = direct_data;
        shadow.uploaded = Some(object);
        UPLOADED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        UPLOADED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        Some((shadow, needs_zero_bytes))
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    pub(super) fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    #[track_caller]
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let _zone = luna_tracy::zone_fine!("mirror: shader writes declared");
        // The fed heap: what shaders write stays in its card buffer, and
        // nothing comes back (the title's CPU reads none of it). The list
        // holds it, as any copy it uses.
        if self.fed {
            list.hold_copy(self);
            return;
        }
        let len = len.min(self.left(address));
        // A buffer object's copy: shaders writing it is a fault of the
        // class's rule. The object leaves the class (mirrored from its next
        // lookup); what these shaders write stays in this copy.
        if let Some(object) = &self.uploaded {
            object.leave(crate::bufobj::Leave::ShaderWrites);
            list.hold_copy(self);
            return;
        }
        // Memory the GPU owns: what shaders write stays in the copy; of a
        // readback object it is copied back behind the submission.
        if self.owned {
            if self.pieces {
                crate::pieces::gpu_written(address, len);
            }
            list.hold_copy(self);
            if self.readback.is_some() {
                list.note_readback(self, address as usize, len as usize);
            }
            #[cfg(feature = "diagnostics")]
            crate::regions::unbacked(address as usize, len as usize);
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }
}
