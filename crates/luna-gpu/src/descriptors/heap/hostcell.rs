use super::*;

/// The host heap cell: `OnceLock<Option<HostHeap>>` with retry, because a
/// failed make must not be cached for the session (upstream #4942, audit
/// item 1 of #4513). `ready` publishes a made heap; a failed make leaves
/// the cell not ready so the next slow-path call tries again. Written only
/// under the heap's `pending` lock; read lock-free once `ready`.
pub(super) struct HostCell<T> {
    pub(super) ready: std::sync::atomic::AtomicBool,
    pub(super) value: std::cell::UnsafeCell<Option<T>>,
    /// When the last make failed (retry-clock ms, 0: never): a make that
    /// can never succeed (e.g. an oversized sampler count D3D12 always
    /// rejects) must not be retried on every call several times per draw.
    pub(super) last_fail_ms: std::sync::atomic::AtomicU64,
}

// SAFETY: `value` is written only by `set`, whose caller holds the heap's
// `pending` lock and has just observed the cell not ready; it is read only
// after an Acquire load of `ready` saw `true`, which happens-after the
// Release store that published the written value. A published value is
// never written again. The `T: Sync + Send` bound is load-bearing: `get`
// hands shared `&T` references to concurrent readers after publication, so
// an arbitrary non-`Sync` payload must not make the cell `Sync` (the
// `+ Send` keeps the bound `UnsafeCell<T>` supplies for moving the value in).
unsafe impl<T: Sync + Send> Sync for HostCell<T> {}

// Pin the bound to the one payload the cell is used with: if `HostHeap`
// ever stops being `Sync + Send`, this stops compiling instead of silently
// sharing a heap that concurrent `&HostHeap` readers cannot soundly hold.
const _: fn() = assert_host_cell_sync_for_host_heap;

pub(super) fn assert_host_cell_sync_for_host_heap() {
    fn require_sync_send<T: Sync + Send>() {}
    require_sync_send::<HostCell<host::HostHeap>>();
}

impl<T> Default for HostCell<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> HostCell<T> {
    pub(super) const fn new() -> Self {
        Self {
            ready: std::sync::atomic::AtomicBool::new(false),
            value: std::cell::UnsafeCell::new(None),
            last_fail_ms: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// The made value as `OnceLock<Option<T>>::get` would give it:
    /// `Some` once a make succeeded, `None` before (and after a failure).
    pub(super) fn get(&self) -> Option<&Option<T>> {
        if self.ready.load(std::sync::atomic::Ordering::Acquire) {
            // SAFETY: published by `set`'s Release store, never rewritten.
            Some(unsafe { &*self.value.get() })
        } else {
            None
        }
    }

    /// Publishes a make's result, called under the heap's `pending` lock
    /// with the cell observed not ready. A failed make (`None`) leaves
    /// `ready` false: the next call retries.
    pub(super) fn set(&self, made: Option<T>) {
        let ready = made.is_some();
        // SAFETY: the caller holds the pending lock and observed the cell
        // not ready; readers touch `value` only when `ready` is true.
        unsafe { *self.value.get() = made };
        if ready {
            self.ready.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

// The failed-make rest bound and clock are `luna_core::retry`'s, shared
// with the texheap allocator cell: host() is called several times per draw,
// and a make that can never succeed must not become a CreateDescriptorHeap
// call plus warnings on every one of them.

/// One slow-path make attempt under the pending lock: returns the published
/// value if a make already succeeded; while the last failure still rests
/// makes nothing and returns `None` (the caller checked before the lock
/// too, so a resting failure costs no lock either); otherwise runs `make`,
/// which may drain `pending` only on success (mirroring the queued writes
/// into the new heap). A failed make publishes nothing, records the
/// failure time, and leaves `pending` intact for the retry after the rest.
pub(super) fn make_or_retry<'a, T>(
    cell: &'a HostCell<T>,
    pending: &mut Vec<u32>,
    now_ms: u64,
    make: impl FnOnce(&mut Vec<u32>) -> Option<T>,
) -> Option<&'a T> {
    if let Some(h) = cell.get() {
        return h.as_ref();
    }
    if !retry_due(
        cell.last_fail_ms.load(std::sync::atomic::Ordering::Relaxed),
        now_ms,
    ) {
        return None;
    }
    let made = make(pending);
    if made.is_none() {
        tracing::debug!(
            queued = pending.len(),
            "host heap: make failed, queued writes kept for retry"
        );
        // At least 1, so `retry_due`'s never-failed 0 stays distinct.
        cell.last_fail_ms
            .store(now_ms.max(1), std::sync::atomic::Ordering::Relaxed);
    }
    cell.set(made);
    cell.get().and_then(|h| h.as_ref())
}
