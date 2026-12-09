//! Descriptor hosting, staging, slot reclamation, and table-fill subsystem.

pub mod heap;
pub mod slotfree;
pub mod tablefill;

pub use heap::*;
pub(crate) use heap::{host, stage};

use std::sync::Mutex;

/// Listeners notified whenever a title [`Heap`]'s backing [`host::HostHeap`]
/// is destroyed, decoupling `descriptors` from per-heap caches in `draw` and
/// `memory`.
static HEAP_DROP_HOOKS: Mutex<Vec<fn(usize)>> = Mutex::new(Vec::new());

pub(crate) fn register_heap_drop_hook(hook: fn(usize)) {
    let mut hooks = HEAP_DROP_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    if !hooks.iter().any(|&h| std::ptr::fn_addr_eq(h, hook)) {
        hooks.push(hook);
    }
}

pub(crate) fn notify_heap_destroyed(host_ptr: usize) {
    let snapshot: Vec<fn(usize)> = {
        HEAP_DROP_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).clone()
    };
    for hook in snapshot {
        hook(host_ptr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LAST_DROPPED: AtomicUsize = AtomicUsize::new(0);

    fn record_drop(ptr: usize) {
        LAST_DROPPED.store(ptr, Ordering::SeqCst);
    }

    #[test]
    fn heap_drop_hook_broadcasts_without_circular_coupling() {
        register_heap_drop_hook(record_drop);
        notify_heap_destroyed(0xDEAD_BEEF);
        assert_eq!(LAST_DROPPED.load(Ordering::SeqCst), 0xDEAD_BEEF);
    }
}
