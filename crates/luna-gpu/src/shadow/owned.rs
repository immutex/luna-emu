use super::fedlookup::*;
use super::livestats::*;
use super::*;

impl super::Shadow {
    /// The host copy of `[start, start + len)`, memory the GPU owns
    /// (`crate::regions::owned`): a buffer in the card's memory of the
    /// copy's size on 64 KiB, made zeroed, that no CPU maps. Shaped as a
    /// copy so that everything that binds, views or keeps one works on it
    /// unchanged; what copies does nothing ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`], [`Shadow::update`]).
    ///
    /// A buffer of the title's alias pool is placed in the pool's heap
    /// where its host copies share memory (`crate::poolheap`): its bytes
    /// are then another resource's outside its own passes, as on the
    /// console, and it is not zeroed. Another copy of 1 MiB or less is
    /// placed in a heap shared with other such copies (`crate::ownedslab`),
    /// zeroed on first creation or queued for GPU zeroing when reused.
    /// Returns `(shadow, needs_zero_bytes)`.
    pub(super) fn owned_copy(start: u64, len: u64, window: bool) -> Option<(Shadow, u64)> {
        let size = len.next_multiple_of(1 << 16);
        let taken = !window && crate::regions::in_taken(start as usize, len as usize);
        let readback = if taken {
            crate::copyback::readbacks::of(start as usize, len as usize)
        } else {
            None
        };
        let pooled = if window {
            None
        } else {
            crate::poolheap::buffer_where(start as usize, size)
        }
        .and_then(|w| {
            let host = host()?;
            let (heap, buffer) = match &w {
                crate::poolheap::Where::Placed(heap, offset) => {
                    (heap, host.owned_title_buffer(size, Some((heap, *offset))))
                }
                crate::poolheap::Where::Tiled(heap, _) => {
                    (heap, host.owned_title_buffer_reserved(size))
                }
            };
            let buffer = buffer.filter(|buffer| crate::poolheap::hold(buffer, heap));
            let buffer = match (&w, buffer) {
                (crate::poolheap::Where::Tiled(heap, tiles), Some(buffer))
                    if crate::poolheap::map(&buffer, heap, tiles) =>
                {
                    Some(buffer)
                }
                (crate::poolheap::Where::Tiled(..), _) => None,
                (_, buffer) => buffer,
            };
            if buffer.is_none() {
                crate::poolheap::refused();
            }
            buffer
        });
        let mut needs_zero_bytes = 0u64;
        let mut direct_data = std::ptr::null_mut();
        let buffer = if let Some(buffer) = pooled {
            buffer
        } else if taken
            && readback.is_none()
            && fed_gpu_upload_enabled()
            && let Some((buffer, ptr, nz)) = direct_uav_copy(size)
        {
            direct_data = ptr;
            needs_zero_bytes = nz;
            buffer
        } else if let Some((heap, offset, needs_zero, placed)) = crate::ownedslab::place(size)
            && let Some(buffer) = host()?
                .owned_title_buffer(size, Some((&heap, offset)))
                .filter(|buffer| crate::poolheap::hold(buffer, &heap))
        {
            crate::ownedslab::attach(&buffer, placed);
            if needs_zero {
                needs_zero_bytes = size;
            }
            buffer
        } else {
            host()?.owned_title_buffer(size, None)?
        };
        crate::host::name(&buffer, || {
            format!("title memory {start:#x}+{len:#x}, the GPU's")
        });
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.owned = true;
        shadow.taken = taken;
        shadow.direct_data = direct_data;
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        if window {
            OWNED_LIVE[2].fetch_add(1, Ordering::Relaxed);
        }
        if shadow.taken {
            TAKEN_LIVE[0].fetch_add(1, Ordering::Relaxed);
            TAKEN_LIVE[1].fetch_add(size, Ordering::Relaxed);
            shadow.readback = readback;
        }
        tracing::trace!(
            start = format_args!("{start:#x}"),
            len,
            window,
            direct = !direct_data.is_null(),
            "host copy: of memory the GPU owns, made in the card's memory"
        );
        Some((shadow, needs_zero_bytes))
    }

    /// Whether the memory is the GPU's (`crate::regions::owned`): the
    /// copy is the only holder of its bytes, in the card's memory. Not a
    /// buffer object's copy ([`Shadow::uploaded_copy`]) nor the fed heap
    /// ([`Shadow::fed_copy`]): they have that shape, but title memory holds
    /// their bytes too, and the layer's readers read them there.
    pub(crate) fn owned(&self) -> bool {
        self.owned && self.uploaded.is_none() && !self.fed
    }

    /// The title's graphics heap fed (`crate::heapfeed`): a buffer in the
    /// card's memory of the heap's title buffer's size on 64 KiB, made
    /// zeroed, that no CPU maps, placed over a host heap of its own
    /// ([`Shadow::on_element`] places more in it). Shaped as [`Shadow::owned_copy`]'s, so that
    /// everything that binds, views or keeps a copy works on it unchanged:
    /// nothing refreshes it, guards it, compares it or copies it back
    /// ([`Shadow::refresh`], [`Shadow::gpu_writes`], [`Shadow::update`]);
    /// its bytes go up from title memory through the feed. Not counted with
    /// the copies of memory the GPU owns.
    pub(super) fn fed_copy(start: u64, len: u64) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let host = host()?;
        let (buffer, heap, fed_data) = if fed_gpu_upload_enabled()
            && let Some((buffer, heap, data)) =
                host.uav_gpu_upload_buffer_in_heap(crate::hostmem::Pool::FedHeap, size, LEAD)
        {
            (buffer, heap, data)
        } else {
            let (buffer, heap) =
                host.uav_buffer_in_heap(crate::hostmem::Pool::FedHeap, size, LEAD)?;
            (buffer, heap, std::ptr::null_mut())
        };
        crate::host::name(&buffer, || {
            format!("the title's graphics heap {start:#x}+{len:#x}, fed in the card's memory")
        });
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.fed = true;
        shadow.direct_data = fed_data;
        shadow.lines = Some(Lines {
            heap,
            bytes: size,
            made: Mutex::new(Vec::new()),
        });
        Some(shadow)
    }

    /// Permanent write-only CPU mapping of the fed graphics heap when backed
    /// by `D3D12_HEAP_TYPE_GPU_UPLOAD`, or null on the legacy `DEFAULT` path.
    pub(crate) fn fed_data(&self) -> *mut u8 {
        self.direct_data
    }

    /// Whether the copy's bytes can be had in a buffer on another element
    /// grid ([`Shadow::on_element`]): the fed heap.
    pub(crate) fn has_grids(&self) -> bool {
        self.lines.is_some()
    }

    /// A host buffer showing the copy's bytes in which title address
    /// `address` lies a whole number of `element`s from the buffer's first
    /// byte: the buffer, the offset of `address` in it, and its bytes.
    /// `None` if the copy has no such buffer.
    ///
    /// A host typed buffer view begins a whole number of elements into its
    /// buffer (`FirstElement`); the console's begins at any address on 4
    /// bytes. The title's views of 12-byte elements (R32G32B32: the entity
    /// boxes `CS_ShadowTileClassify` reads, which the title puts on a
    /// transient page on 16 bytes each frame) are so on an element of the
    /// copy's buffer one time in three, and the other two the view read
    /// nothing. A buffer placed in the same host heap 64 KiB further moves
    /// the grid by 65,536 mod 12 = 4 bytes, so a buffer from the heap's 0th,
    /// 1st or 2nd line has such a view on an element.
    ///
    /// The fed heap's copy is placed in a heap of the layer's for this
    /// ([`Shadow::fed_copy`]), [`LEAD`] bytes up: the buffers from its other
    /// lines take no memory and show the copy's bytes, which
    /// reach the card through the copy's own buffer alone (the feed's
    /// copies, in submissions of their own ahead of the lists'; shaders'
    /// writes). No aliasing barrier is recorded between a list's write
    /// through the copy's buffer and its read of the same bytes through
    /// one of these, which D3D12 asks for of overlapping placed resources
    /// within one submission: the host is taken to read a buffer's bytes
    /// where they lie.
    ///
    /// A view in the copy's first lines has no line above the copy's start
    /// below it: its buffer starts in the [`LEAD`] lines below the copy,
    /// whose bytes no view reads (a view begins in the copy). Every other
    /// copy is a buffer of its own with no heap to place in: its views off
    /// its elements are left null. Unordered views off an element are not
    /// made here at all (`crate::descriptor::host` `buffer_uav`).
    pub(crate) fn on_element(
        &self,
        address: u64,
        element: u64,
    ) -> Option<(ID3D12Resource, u64, u64)> {
        let lines = self.lines.as_ref()?;
        let offset = address.checked_sub(self.start)?;
        let from = grid_start(offset, element, LEAD)?;
        let end = LEAD + lines.bytes;
        if from >= end {
            return None;
        }
        let bytes = end - from;
        let at = LEAD + offset - from;
        let mut made = lines.made.lock_or_poison();
        if let Some(buffer) = made.iter().find(|m| m.0 == from) {
            return Some((buffer.1.clone(), at, bytes));
        }
        let buffer = host()?.uav_buffer_from(&lines.heap, from, bytes)?;
        crate::host::name(&buffer, || {
            format!(
                "the title's graphics heap fed in the card's memory from {from:#x}, for typed views on an element"
            )
        });
        tracing::debug!(
            "fed graphics heap: a buffer of {} MB placed at {from:#x} of its host heap of {} MB for typed buffer views of \
             {element}-byte elements on its element grid",
            bytes >> 20,
            end >> 20
        );
        made.push((from, buffer.clone()));
        Some((buffer, at, bytes))
    }

    /// Whether this is the fed heap ([`Shadow::fed_copy`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed
    }
}
