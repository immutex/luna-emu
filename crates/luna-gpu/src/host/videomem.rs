use super::*;

impl super::Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in seven runs, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] =
            [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::debug!(
                "card memory: the system changed its budget from {} MB to {} MB (frame {}); at the last look {} MB of \
                 the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([
            own.Budget,
            own.CurrentUsage,
            shared.Budget,
            shared.CurrentUsage,
        ])
    }

    /// The host adapter's dedicated video memory in bytes (its physical
    /// size), or 0 where it cannot be asked. Unlike [`Self::video_memory`]'s
    /// budget this does not move with other processes or `--card-budget`.
    pub(crate) fn adapter_memory(&self) -> u64 {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .map_or(0, |d| d.DedicatedVideoMemory as u64)
    }

    /// Whether the host GPU adapter is an AMD GPU ([`amd_adapter`]).
    pub(crate) fn is_amd(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| {
                let end = d
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(d.Description.len());
                amd_adapter(d.VendorId, &String::from_utf16_lossy(&d.Description[..end]))
            })
    }

    /// Whether the host GPU adapter is a discrete NVIDIA GPU (`VendorId == 0x10de`).
    pub(crate) fn is_discrete_nvidia(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.VendorId == 0x10de && d.DedicatedVideoMemory > 0)
    }

    /// Whether the active adapter is a native Windows NVIDIA Blackwell GPU
    /// (used to scope `#249`'s `ptxas` OOM workaround away from Ada/Ampere `#1201`).
    pub(crate) fn is_nvidia_blackwell(&self) -> bool {
        static BLACKWELL: OnceLock<bool> = OnceLock::new();
        *BLACKWELL.get_or_init(|| {
            if on_wine() {
                return false;
            }
            let Some(adapter) = self.adapter.as_ref() else {
                return false;
            };
            // SAFETY: plain DXGI descriptor query on live adapter.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                return false;
            };
            if desc.VendorId != 0x10de {
                return false;
            }
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len]);
            is_nvidia_blackwell_description(&name)
        })
    }

    /// Converts the UMD version returned by DXGI to NVIDIA's public driver version.
    pub(super) fn nvidia_driver_version_from_umd(umd: u64) -> u32 {
        let build = ((umd >> 16) & 0xffff) as u32;
        let revision = (umd & 0xffff) as u32;
        (build % 10) * 10_000 + revision
    }

    /// NVIDIA display driver version (e.g. `61664` for `616.64`) on native
    /// Windows (`VendorId == 0x10de` and `!on_wine()`), via `IDXGIAdapter::CheckInterfaceSupport`.
    pub(crate) fn nvidia_driver_version(&self) -> Option<u32> {
        static VERSION: OnceLock<Option<u32>> = OnceLock::new();
        *VERSION.get_or_init(|| {
            if on_wine() {
                return None;
            }
            let adapter = self.adapter.as_ref()?;
            // SAFETY: plain DXGI descriptor query on live adapter.
            let desc = unsafe { adapter.GetDesc1() }.ok()?;
            if desc.VendorId != 0x10de {
                return None;
            }
            // SAFETY: queries the UMD version for IDXGIDevice on this adapter.
            let umd = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok()? as u64;
            Some(Self::nvidia_driver_version_from_umd(umd))
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [
                m.Budget,
                m.CurrentUsage,
                m.AvailableForReservation,
                m.CurrentReservation,
            ]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::debug!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }
}

/// Whether an adapter with this vendor id and description is AMD's
/// (`VendorId == 0x1002`). Under Wine, DXVK's DXGI reports an NVIDIA card with
/// AMD's vendor id unless NVAPI is enabled (`dxgi.hideNvidiaGpu`); the
/// description keeps the card's name, so such a card is not taken for AMD.
fn amd_adapter(vendor: u32, description: &str) -> bool {
    vendor == 0x1002 && !description.to_ascii_uppercase().contains("NVIDIA")
}

#[cfg(test)]
mod amd_adapter_tests {
    use super::amd_adapter;

    #[test]
    fn an_amd_card_is_amd() {
        assert!(amd_adapter(0x1002, "AMD Radeon RX 5700 XT"));
    }

    #[test]
    fn an_nvidia_card_dxvk_reports_with_amds_vendor_id_is_not_amd() {
        assert!(!amd_adapter(0x1002, "NVIDIA GeForce GTX 1080 Ti"));
        assert!(!amd_adapter(0x1002, "NVIDIA GeForce RTX 4070"));
    }

    #[test]
    fn other_vendors_are_not_amd() {
        assert!(!amd_adapter(0x10de, "NVIDIA GeForce RTX 4070"));
        assert!(!amd_adapter(0x8086, "Intel(R) Arc(TM) A770 Graphics"));
    }
}
