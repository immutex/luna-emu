use super::heapimpl::*;
use super::shaderheaps::*;
use super::*;

impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        static DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if DROPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::warn!(
                heap = format_args!("{at:#x}"),
                "descriptor heap dropped (title heap released)"
            );
        }
        shader_heaps_change(|heaps| heaps.retain(|&(_, _, h)| h != at));
        // Notify registered per-heap cache owners (e.g. `draw::HEAP_PICKS`,
        // `memory::MEMORY`) via the decoupled heap-drop hook before this heap's
        // fields go.
        if let Some(Some(host)) = self.host.get() {
            super::super::notify_heap_destroyed(std::ptr::from_ref(host) as usize);
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
pub(super) fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}
