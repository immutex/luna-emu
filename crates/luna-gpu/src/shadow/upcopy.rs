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

    /// The copy of the buffer object `object` (`crate::bufobj`): a buffer
    /// in the card's memory of the object's size on 64 KiB that no CPU
    /// maps, counted apart from the copies of memory the GPU owns.
    /// Returns `(shadow, needs_zero_bytes)`.
    ///
    /// Fallback placement is a piece of one of the layer's card heaps
    /// (`crate::heaps`, pieces up to 32 MiB), not a committed buffer of its
    /// own: a committed buffer is a kernel allocation, and at a world's
    /// first frame the recording threads make thousands of these copies
    /// (about 5,900, 1.1 s of their time, in one measured run). A piece is
    /// not zeroed, which this copy does not need: every byte of the object
    /// goes up to it ahead of the submission that first uses it
    /// ([`first_sends`]). What differs from a committed buffer is the
    /// copy's tail past the object to the next 64 KiB, and a copy that got
    /// no upload memory ([`no_upload`], said). A copy too large for a
    /// piece, or one the device refuses to place, is committed and
    /// zeroed, as before.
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
            let host = host()?;
            uploaded_buffer(&host.device, size, || {
                host.uav_buffer(crate::hostmem::Pool::Copies, size)
            })?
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

/// Whether an uploaded copy was placed in a heap ([`Shadow::uploaded_copy`]),
/// and whether one got no first upload since ([`no_upload`], said once).
pub(super) static UPLOADED_PLACED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(super) static UPLOADED_UNFILLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The buffer of an uploaded copy of `size` bytes
/// ([`Shadow::uploaded_copy`]): a piece of one of the layer's card heaps,
/// and `committed`'s only when no piece is to be had (a copy past the
/// largest piece, or a device that refuses to place it).
pub(super) fn uploaded_buffer(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    size: u64,
    committed: impl FnOnce() -> Option<ID3D12Resource>,
) -> Option<ID3D12Resource> {
    let placed = crate::heaps::buffer(
        device,
        crate::heaps::Kind::Card,
        crate::hostmem::Pool::Copies,
        size,
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    match placed {
        Some(buffer) => {
            UPLOADED_PLACED.store(true, std::sync::atomic::Ordering::Relaxed);
            Some(buffer)
        }
        None => committed(),
    }
}
