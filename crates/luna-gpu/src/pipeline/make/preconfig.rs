use super::*;

/// The pipeline worker count asked for in the settings file's `[layer]`
/// `preload_threads`, set once at startup (`larp run` reads it there, as it
/// reads `keep_graphics_pipelines`). `LARP_PRELOAD_THREADS` (or
/// `LARP_PRELOAD_CPU`) still wins over it in [`worker_count`].
pub(super) static PRELOAD_THREADS: OnceLock<Option<String>> = OnceLock::new();

/// Sets the settings file's pipeline worker count before any host pipelines
/// are created, as [`configure_graphics_pipeline_residency`] sets residency.
pub fn configure_preload_threads(value: Option<String>) {
    let _ = PRELOAD_THREADS.set(value);
}

pub(super) fn configured_preload_threads() -> Option<&'static str> {
    PRELOAD_THREADS.get().and_then(|v| v.as_deref())
}

pub(super) struct SystemCommit {
    pub(super) used: u64,
    pub(super) limit: u64,
}

impl SystemCommit {
    pub(super) fn sample() -> Option<Self> {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetPerformanceInfo, PERFORMANCE_INFORMATION,
        };
        let size = size_of::<PERFORMANCE_INFORMATION>() as u32;
        let mut info = PERFORMANCE_INFORMATION {
            cb: size,
            ..Default::default()
        };
        // SAFETY: the buffer and its size describe a writable PERFORMANCE_INFORMATION.
        if unsafe { K32GetPerformanceInfo(&mut info, size) } == 0
            || info.PageSize == 0
            || info.CommitLimit == 0
        {
            return None;
        }
        Some(Self {
            used: (info.CommitTotal as u64).saturating_mul(info.PageSize as u64),
            limit: (info.CommitLimit as u64).saturating_mul(info.PageSize as u64),
        })
    }

    pub(super) fn headroom(&self) -> u64 {
        self.limit.saturating_sub(self.used)
    }

    pub(super) fn report(&self, threshold: u64, phase: &str) {
        let used_mib = self.used >> 20;
        let limit_mib = self.limit >> 20;
        let headroom_mib = self.headroom() >> 20;
        if self.headroom() < threshold {
            tracing::warn!(
                phase,
                used_mib,
                limit_mib,
                headroom_mib,
                warning_below_mib = threshold >> 20,
                "resident graphics pipelines: Windows commit headroom is low. Close other apps, check the Windows page file, or disable pipeline retention and restart."
            );
        } else {
            tracing::info!(
                phase,
                used_mib,
                limit_mib,
                headroom_mib,
                "resident graphics pipelines: Windows system commit"
            );
        }
    }
}
