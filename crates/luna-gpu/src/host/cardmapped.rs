use super::faults::*;
use super::*;

impl super::Host {
    /// A buffer in the card's memory that the CPU maps (write-combined, over
    /// the bus: the CPU should write it and not read it) and shaders read,
    /// if the host has such heaps (`GPUUploadHeapSupported`; a large BAR).
    /// Starts in the common state. Counted in `pool` (`crate::hostmem`).
    pub(crate) fn card_mapped_buffer(
        &self,
        pool: Pool,
        size: u64,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        self.card_mapped_buffer_as(pool, size, false)
    }

    /// Detects whether the host device supports CPU-mapped VRAM (`D3D12_HEAP_TYPE_GPU_UPLOAD`
    /// or NVAPI CVV). Cached once per process.
    pub(super) fn card_mapped_kind(&self) -> Option<CardMappedKind> {
        static KIND: OnceLock<Option<CardMappedKind>> = OnceLock::new();
        *KIND.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: a plain query into a struct of its size.
            let asked = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if asked.is_ok() && options.GPUUploadHeapSupported.as_bool() {
                tracing::info!(
                    supported = true,
                    way = "GPU_UPLOAD",
                    "card memory the CPU maps"
                );
                crate::nvapi::note_status("D3D12 GPU_UPLOAD already active (CVV not needed)");
                Some(CardMappedKind::GpuUpload)
            } else if self.is_discrete_nvidia()
                && let Some(total) = crate::nvapi::cpu_visible_vidmem(&self.device)
            {
                if crate::nvapi::has_expanded_bar(total) {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = true,
                        way = "NVAPI CVV",
                        cvv_mib = mib,
                        "card memory the CPU maps"
                    );
                    crate::nvapi::note_status(format!("active: NVAPI CVV ({mib} MiB BAR1)"));
                    Some(CardMappedKind::Cvv)
                } else {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = false,
                        cvv_mib = mib,
                        "card memory the CPU maps (NVAPI CVV is not larger than 256 MiB)"
                    );
                    crate::nvapi::note_status(format!(
                        "inactive: BAR1 only {mib} MiB (needs > 256 MiB)"
                    ));
                    None
                }
            } else {
                tracing::info!(supported = false, "card memory the CPU maps");
                crate::nvapi::note_status("off or unavailable");
                None
            }
        })
    }

    /// Returns true when the adapter supports native `D3D12_HEAP_TYPE_GPU_UPLOAD`.
    pub(crate) fn gpu_upload_supported(&self) -> bool {
        matches!(self.card_mapped_kind(), Some(CardMappedKind::GpuUpload))
    }

    /// Permanently maps a `D3D12_HEAP_TYPE_GPU_UPLOAD` buffer for write-only CPU access.
    pub(crate) fn map_write_only(buffer: &ID3D12Resource) -> Option<*mut u8> {
        let empty_read = D3D12_RANGE { Begin: 0, End: 0 };
        let mut data = std::ptr::null_mut();
        // SAFETY: `buffer` is a live `GPU_UPLOAD` buffer; `empty_read` declares write-only access.
        match unsafe { buffer.Map(0, Some(&empty_read), Some(&mut data)) } {
            Ok(()) if !data.is_null() => Some(data.cast()),
            Ok(()) => {
                tracing::warn!("host buffers: GPU_UPLOAD buffer Map returned null");
                None
            }
            Err(e) => {
                tracing::warn!(error = %e, "host buffers: could not map GPU_UPLOAD buffer");
                None
            }
        }
    }

    /// [`Host::card_mapped_buffer`], with `uav` one shaders may also write
    /// (unordered access). Uses `D3D12_HEAP_TYPE_GPU_UPLOAD` when advertised,
    /// or opt-in NVAPI CPU-visible VRAM (`nvapi_cvv = on` / `LARP_CVV=1`) on
    /// discrete NVIDIA cards whose BAR1 exceeds 256 MiB (e.g. RTX 20 Turing
    /// with expanded BAR1 or Windows 10 / pre-24H2 RTX 30/40/50 with ReBAR).
    pub(crate) fn card_mapped_buffer_as(
        &self,
        pool: Pool,
        size: u64,
        uav: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        let kind = self.card_mapped_kind()?;
        let reported_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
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
            Flags: if uav {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        // Keep `placed_heap` declared before `buffer` so on any error path `buffer` drops first.
        let mut placed_heap: Option<ID3D12Heap> = None;
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            let created = match kind {
                CardMappedKind::GpuUpload => self.device.CreateCommittedResource(
                    &reported_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                ),
                CardMappedKind::Cvv => {
                    let heap = crate::nvapi::create_cpu_visible_heap(&self.device, size);
                    match heap {
                        Ok(heap) => {
                            let r = self.device.CreatePlacedResource(
                                &heap,
                                0,
                                &desc,
                                D3D12_RESOURCE_STATE_COMMON,
                                None,
                                &mut buffer,
                            );
                            placed_heap = Some(heap);
                            r
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            created.and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                if let Some(heap) = &placed_heap {
                    // Keep the NVAPI CVV heap alive at least as long as its placed buffer.
                    const CVV_HEAP_KEY: windows::core::GUID =
                        windows::core::GUID::from_u128(0x4f78_1c83_9b0a_4d62_a3f1_28e9_6c0d_5a11);
                    b.SetPrivateDataInterface(&CVV_HEAP_KEY, heap)?;
                }
                b.Map(0, None, Some(&mut data))
            })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &reported_heap, b);
                    if let Some(heap) = &placed_heap {
                        crate::residency::set_heap(
                            &self.device,
                            heap,
                            crate::residency::Priority::Elevated,
                        );
                    } else {
                        crate::residency::set_resource(
                            &self.device,
                            b,
                            crate::residency::Priority::Elevated,
                        );
                    }
                    note_buffer("mapped in the card's memory", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no buffer in the card's memory that the CPU maps");
                None
            }
        }
    }
}
