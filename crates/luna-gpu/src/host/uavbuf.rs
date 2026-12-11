use super::*;

impl super::Host {
    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                crate::residency::set_resource(
                    &self.device,
                    b,
                    crate::residency::Priority::Elevated,
                );
                note_buffer("unordered access", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no unordered-access buffer");
                None
            }
        }
    }

    /// Title memory synchronized with enhanced barriers. Creating the buffer
    /// with an initial layout keeps copies and shader accesses in the same
    /// barrier model, including when a copy destination becomes a source in
    /// one ExecuteCommandLists scope.
    pub(crate) fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer, with a live heap for a placed allocation.
        let made = unsafe {
            if let Some((heap, offset)) = placement {
                device.CreatePlacedResource2(
                    heap,
                    offset,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    &mut buffer,
                )
            } else {
                crate::made::at("card buffer", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                device
                    .CreateCommittedResource3(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_BARRIER_LAYOUT_UNDEFINED,
                        None,
                        None,
                        None,
                        &mut buffer,
                    )
                    .map(|()| {
                        if let Some(buffer) = &buffer {
                            crate::hostmem::committed(Pool::Copies, &heap, buffer);
                            crate::residency::set_resource(
                                &self.device,
                                buffer,
                                crate::residency::Priority::Elevated,
                            );
                            note_buffer("unordered access", buffer, size);
                        }
                    })
            }
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, placed = placement.is_some(), "host buffers: no GPU-owned title buffer");
                None
            }
        }
    }

    /// A reserved (tiled) GPU-owned title buffer of `size` bytes
    /// (`crate::poolheap::Where::Tiled`): its 64 KiB tiles are mapped to
    /// the pool heap's tiles by the caller (`crate::poolheap::map`)
    /// before any list that uses it runs.
    pub(crate) fn owned_title_buffer_reserved(&self, size: u64) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = crate::poolheap::reserved_desc(&crate::poolheap::buffer_desc(size.max(1)));
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a reserved buffer in 64 KiB tiles, mapped before use.
        let made = unsafe {
            device.CreateReservedResource2(
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                None,
                None::<&ID3D12ProtectedResourceSession>,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::residency::set_resource(
                    &self.device,
                    b,
                    crate::residency::Priority::Elevated,
                );
                note_buffer("unordered access", b, size);
            }),
            Err(error) => {
                tracing::warn!(%error, size, "host buffers: no reserved GPU-owned title buffer");
                None
            }
        }
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes (a multiple of
    /// 64 KiB) placed at byte `lead` (a multiple of 64 KiB) of a heap of its
    /// own in the card's memory, `lead + size` bytes, running to its end,
    /// with the heap: the buffer's bytes are the heap's, so a further buffer
    /// placed in the heap shows the same bytes from another first byte
    /// ([`Host::uav_buffer_from`]), also one from below the buffer's.
    /// Zeroed, as a committed buffer is: the heap is new and made zeroed.
    /// The heap is counted in `pool` (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer_in_heap(
        &self,
        pool: Pool,
        size: u64,
        lead: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap)> {
        self.uav_buffer_in_heap_kind(pool, size, lead, D3D12_HEAP_TYPE_DEFAULT)
    }

    /// Like [`Host::uav_buffer_in_heap`], backed by native `D3D12_HEAP_TYPE_GPU_UPLOAD`
    /// and permanently CPU-mapped (write-only) when the host device advertises
    /// `GPUUploadHeapSupported`. Returns `None` when unsupported or on allocation/map
    /// failure so the caller can fall back to `D3D12_HEAP_TYPE_DEFAULT`.
    #[track_caller]
    pub(crate) fn uav_gpu_upload_buffer_in_heap(
        &self,
        pool: Pool,
        size: u64,
        lead: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap, *mut u8)> {
        if !self.gpu_upload_supported() {
            return None;
        }
        let (buffer, heap) =
            self.uav_buffer_in_heap_kind(pool, size, lead, D3D12_HEAP_TYPE_GPU_UPLOAD)?;
        let data = Self::map_write_only(&buffer)?;
        Some((buffer, heap, data))
    }

    #[track_caller]
    pub(super) fn uav_buffer_in_heap_kind(
        &self,
        pool: Pool,
        size: u64,
        lead: u64,
        heap_type: D3D12_HEAP_TYPE,
    ) -> Option<(ID3D12Resource, ID3D12Heap)> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: lead.saturating_add(size).max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: heap_type,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(
                    size,
                    ?heap_type,
                    "host buffers: no heap in the card's memory for an unordered-access buffer"
                );
                return None;
            }
        };
        crate::hostmem::heap(pool, &heap);
        crate::residency::set_heap(&self.device, &heap, crate::residency::Priority::Elevated);
        let buffer = self.uav_buffer_from(&heap, lead, size)?;
        note_buffer("unordered access, over a heap of its own", &buffer, size);
        Some((buffer, heap))
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes placed at byte
    /// `from` (a multiple of 64 KiB) of `heap`, a heap of
    /// [`Host::uav_buffer_in_heap`]'s: it takes no memory of its own and
    /// shows the heap's bytes from `from` on.
    pub(crate) fn uav_buffer_from(
        &self,
        heap: &ID3D12Heap,
        from: u64,
        size: u64,
    ) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation in a live heap.
        let made = unsafe {
            self.device.CreatePlacedResource(
                heap,
                from,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, from, size, "host buffers: no unordered-access buffer placed in its heap");
                None
            }
        }
    }
}
