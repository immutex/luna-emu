//! Deep pipeline-store facade coordinating shader compilation targets,
//! PR `#376`-scoped PSO blob persistence, warm manifests, and preload progress
//! observers.
//!
//! Overlay and watchdog consumers hook into preload progress via the narrow
//! [`PreloadObserver`] seam rather than coupling directly to `pipeline::make`
//! internals.

use std::sync::atomic::{AtomicU64, Ordering};

use luna_shader::CompileTarget;

/// Snapshot of preload progress delivered to [`PreloadObserver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PreloadProgress {
    pub completed: u64,
    pub total: u64,
    pub holding_input: bool,
}

/// Narrow outbound seam for observing pipeline preloading and on-demand waits
/// without coupling `pipeline::make` to UI overlays or watchdogs.
pub trait PreloadObserver: Send + Sync {
    fn on_progress(&self, _progress: PreloadProgress) {}
    fn on_wait_begin(&self) {}
    fn on_wait_end(&self) {}
}

/// No-op observer for headless execution and unit tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullPreloadObserver;

impl PreloadObserver for NullPreloadObserver {}

/// Read-only runtime telemetry snapshot from [`PipelineStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreSnapshot {
    pub target_fingerprint: [u8; 32],
    pub manifest_skipped: u64,
    pub manifest_mismatched: u64,
    pub finished: u64,
    pub waiting: u64,
    pub holding_input: bool,
}

/// Unified entry point coordinating [`CompileTarget`], warm-manifest telemetry,
/// and observer notifications across `pipeline::{blobs,created,make,manifest}`.
pub struct PipelineStore {
    target: CompileTarget,
    waits: AtomicU64,
}

impl PipelineStore {
    /// Constructs a store bound to an explicit [`CompileTarget`].
    pub fn new(target: CompileTarget) -> Self {
        Self { target, waits: AtomicU64::new(0) }
    }

    /// Constructs a store snapshotting the active host [`CompileTarget`].
    pub fn current() -> Self {
        crate::descriptor::host::probe_view_limit();
        Self::new(CompileTarget::current())
    }

    /// Active shader compilation target.
    pub fn target(&self) -> &CompileTarget {
        &self.target
    }

    /// Deterministic BLAKE3 fingerprint of the compilation target.
    pub fn target_fingerprint(&self) -> [u8; 32] {
        self.target.fingerprint()
    }

    /// Captures a read-only telemetry snapshot of the pipeline subsystem.
    pub fn snapshot(&self) -> StoreSnapshot {
        let (finished, waiting) = super::make::progress_counts();
        StoreSnapshot {
            target_fingerprint: self.target.fingerprint(),
            manifest_skipped: super::manifest::SKIPPED.load(Ordering::Relaxed),
            manifest_mismatched: super::manifest::MISMATCHED.load(Ordering::Relaxed),
            finished,
            waiting,
            holding_input: super::make::holding_input(),
        }
    }

    /// Notifies `observer` with the current preload progress snapshot.
    pub fn notify_progress(&self, observer: &dyn PreloadObserver) {
        let (finished, waiting) = super::make::progress_counts();
        observer.on_progress(PreloadProgress {
            completed: finished,
            total: finished.saturating_add(waiting),
            holding_input: super::make::holding_input(),
        });
    }

    /// Wraps an on-demand pipeline wait with balanced observer notifications.
    pub fn observe_wait<R>(&self, observer: &dyn PreloadObserver, f: impl FnOnce() -> R) -> R {
        self.waits.fetch_add(1, Ordering::Relaxed);
        observer.on_wait_begin();
        let out = f();
        observer.on_wait_end();
        out
    }

    /// Number of observed waits recorded by this store instance.
    pub fn wait_count(&self) -> u64 {
        self.waits.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct RecordingObserver {
        events: Mutex<Vec<&'static str>>,
    }

    impl PreloadObserver for RecordingObserver {
        fn on_wait_begin(&self) {
            self.events.lock().unwrap().push("begin");
        }
        fn on_wait_end(&self) {
            self.events.lock().unwrap().push("end");
        }
    }

    #[test]
    fn pipeline_store_tracks_target_and_observer_waits() {
        let store = PipelineStore::new(CompileTarget::with_host_float_bits(0x7));
        let obs = RecordingObserver { events: Mutex::new(Vec::new()) };
        let value = store.observe_wait(&obs, || 42u32);
        assert_eq!(value, 42);
        assert_eq!(store.wait_count(), 1);
        assert_eq!(*obs.events.lock().unwrap(), vec!["begin", "end"]);
        let snap = store.snapshot();
        assert_eq!(snap.target_fingerprint, store.target_fingerprint());
    }
}
