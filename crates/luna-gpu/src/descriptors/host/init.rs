use super::*;

impl super::HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // (A view heap's memory is in no pool of the account: the
            // system's figures around its making say what it takes.)
            if !sampler {
                host.log_video_memory(&format!("right before a view heap of {count} is made"));
            }
            // SAFETY: plain heap creation.
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if !sampler {
                host.log_video_memory("right after that view heap is made");
            }
            heap
        };
        // A view heap: a null slot, the single slots and the staged views
        // past the title's.
        let extra = if sampler { 0 } else { 1 + SINGLES + STAGED };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let requested_count = count;
        let null = if sampler {
            0
        } else {
            luna_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`luna_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it. Under vkd3d-proton that stopped the card (an MMU fault in
            // the draw of PS_DecorationBlend, whose title heap has 128
            // samplers; its breadcrumbs named the draw). The slots past the
            // title's hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => {
                    // SAFETY: a live heap; slots inside it.
                    unsafe {
                        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                        let step = host.device.GetDescriptorHandleIncrementSize(kind) as usize;
                        let plain = D3D12_SAMPLER_DESC {
                            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            MaxLOD: f32::MAX,
                            MaxAnisotropy: 1,
                            ..Default::default()
                        };
                        for i in count..size {
                            host.device.CreateSampler(
                                &plain,
                                D3D12_CPU_DESCRIPTOR_HANDLE {
                                    ptr: start + i as usize * step,
                                },
                            );
                        }
                    }
                    (heap, count, size)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // The title's slots end where the translator was told.
            let end = title_end(size);
            if count > end {
                tracing::warn!(
                    count,
                    end,
                    "host view heap: title slots past {end} read a null slot"
                );
            }
            let fitted = count.min(end);
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap: made");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let gpu_bytes = u64::from(size) * u64::from(step);
        GPU_RANGES
            .lock_or_poison()
            .push((gpu, gpu_bytes, u64::from(step), sampler));
        let table = |what: &'static str, bytes: u64| {
            (!sampler)
                .then(|| {
                    // Read by shaders, only written by the CPU: in the card's
                    // memory, as the lists' scratch memory.
                    let made = host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes);
                    let (buffer, data) = match made {
                        Some(made) => made,
                        None => host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    crate::host::name(&buffer, || what.to_owned());
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let strides = table(
            "element strides by view heap slot",
            u64::from(luna_shader::emit::SLOT_STRIDES_COUNT) * 4,
        );
        let shifts = table(
            "raw view shifts by view heap slot",
            u64::from(luna_shader::emit::SLOT_STRIDES_COUNT) * 4,
        )
        .map(|(buffer, gpu, data)| {
            (
                gpu,
                std::sync::Arc::new(Shifts::new(buffer, data as *mut u32)),
            )
        });
        let view_addrs = table(
            "view title addresses by view heap slot",
            u64::from(luna_shader::emit::SLOT_VIEW_ADDR_COUNT) * 4,
        )
        .map(|(buffer, gpu, data)| {
            (
                gpu,
                std::sync::Arc::new(ViewAddrs::new(buffer, data as *mut u32)),
            )
        });
        // A view heap: [0, count) the title's, `title_null` null, the single
        // slots, the staged views, null to the end.
        let (dynamic, dynamic_base) = if sampler {
            (0, count)
        } else {
            let end = if null == 0 { count } else { title_end(size) };
            (SINGLES, end + 1)
        };
        let slots_end = if sampler {
            count
        } else {
            dynamic_base + SINGLES + STAGED
        };
        // The dynamic slots that are never handed out.
        let fixed = if cfg!(feature = "diagnostics") && luna_shader::emit::loop_report() {
            2
        } else {
            1
        };
        let mode = stripes_mode();
        let stripes = Stripes::new(count as usize, mode);
        let h = HostHeap {
            heap,
            cpu,
            gpu,
            gpu_bytes,
            step,
            count,
            dynamic,
            dynamic_base,
            sampler,
            heap_view: Default::default(),
            made_locks: (0..stripes.len())
                .map(|_| MadeStripe(Mutex::new(())))
                .collect(),
            stripes,
            made: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            null_kind: (0..count as usize)
                .map(|_| {
                    std::sync::atomic::AtomicU8::new(if sampler {
                        NULL_KIND_OTHER
                    } else {
                        NULL_KIND_DEFAULT_SRV
                    })
                })
                .collect(),
            view_null_sig: (0..count as usize)
                .map(|_| {
                    std::sync::atomic::AtomicU8::new(if sampler {
                        NULL_KIND_OTHER
                    } else {
                        NULL_KIND_DEFAULT_SRV
                    })
                })
                .collect(),
            kept: (0..slots_end).map(|_| Mutex::new(None)).collect(),
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            next: Mutex::new((0, {
                let mut words = vec![0u64; super::freerun::words_for(dynamic as usize)];
                for at in 0..fixed.min(dynamic) {
                    words[(at / 64) as usize] |= 1u64 << (at % 64);
                }
                words
            })),
            dynamic_kept: std::sync::atomic::AtomicBool::new(false),
            free: std::sync::atomic::AtomicU32::new(dynamic.saturating_sub(fixed)),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides_held: if strides.is_some() {
                let len = (count as usize).min(luna_shader::emit::SLOT_STRIDES_COUNT as usize);
                (0..len)
                    .map(|_| std::sync::atomic::AtomicU32::new(0))
                    .collect()
            } else {
                Box::new([])
            },
            strides,
            shifts,
            view_addrs,
            buffers: Mutex::default(),
            is_buffer: (0..(count as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            changed: Mutex::default(),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { slots_end })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every title slot
        // starts null instead (for sampler heaps, leave the linear fallback
        // slots in `count..size` intact).
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, null_fill_count(sampler, count, size)) {
            tracing::warn!(error = %e, "host descriptor heap: its slots not made null");
        }
        tracing::debug!(
            ms = started.elapsed().as_millis(),
            "host descriptor heap: its slots made null"
        );
        if !sampler {
            VIEW_HEAP_USAGE.record_heap(requested_count, h.count, h.dynamic);
            let shifts = h.shifts.as_ref().map(|s| s.1.clone());
            let view_addrs = h.view_addrs.as_ref().map(|s| s.1.clone());
            super::super::stage::use_region(
                &h.heap,
                h.cpu,
                h.step,
                dynamic_base + SINGLES,
                STAGED,
                shifts,
                view_addrs,
            );
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(
                h.cpu,
                h.step,
                [dynamic_base, dynamic_base + SINGLES, slots_end],
            );
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&h, dynamic_base);
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    pub(crate) fn fill_null(
        &self,
        kind: D3D12_DESCRIPTOR_HEAP_TYPE,
        total: u32,
    ) -> windows::core::Result<()> {
        let block_size = null_fill_block_size(total);
        if block_size == 0 {
            return Ok(());
        }
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: block_size,
                        ..Default::default()
                    })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < block_size {
                let n = filled.min(block_size - filled);
                host.device
                    .CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = block_size.min(total - done);
                host.device
                    .CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    pub(crate) fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// Number of initial slots `fill_null` should populate (`count..size` in a
/// sampler heap holds the linear fallback samplers written during heap setup).
#[inline]
pub(super) fn null_fill_count(sampler: bool, count: u32, size: u32) -> u32 {
    if sampler { count } else { size }
}

/// Staging block size for `fill_null`, capped at 64K descriptors without
/// over-allocating a 64K-slot CPU heap for smaller heaps (such as samplers).
#[inline]
pub(super) fn null_fill_block_size(total: u32) -> u32 {
    total.min(1 << 16)
}

/// Lock-free read of the `is_buffer` atomic bitset (paired with `Release`
/// updates under `self.buffers` in `note_buffer`).
#[inline]
pub(super) fn is_buffer_slot_set(bits: &[std::sync::atomic::AtomicU64], index: u32) -> bool {
    let word = (index as usize) >> 6;
    let bit = 1u64 << (index & 63);
    bits.get(word)
        .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
}

/// A plain point sampler at `at`.
pub(super) fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}
