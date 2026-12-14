use super::dropheap::*;
use super::hostcell::*;
use super::shaderheaps::*;
use super::*;

impl super::Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        // A failed make rests for `luna_core::retry::RETRY_REST_MS`: checked before the lock so
        // the several host() calls per draw cost nothing while it rests
        // (and make nothing, so no repeated CreateDescriptorHeap warnings).
        if !retry_due(
            self.host
                .last_fail_ms
                .load(std::sync::atomic::Ordering::Relaxed),
            retry_now_ms(),
        ) {
            return None;
        }
        let mut pending = self.pending.lock_or_poison();
        // A recorder can take the fast path as soon as the cell is ready.
        // Publish only after replaying the queued writes. A make that
        // fails (a transient `CreateDescriptorHeap` out of memory) leaves
        // the cell not ready, so the next call tries again instead of
        // dropping this heap's draws for the rest of the session.
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        make_or_retry(&self.host, &mut pending, retry_now_ms(), |pending| {
            tracing::debug!(
                queued = pending.len(),
                "host heap: making, queued writes to replay"
            );
            let step = u64::from(increment(self.desc.kind)?);
            let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
            for i in pending.drain(..) {
                h.mirror(i, self.start + u64::from(i) * step, false);
            }
            Some(h)
        })
    }

    /// The handle of descriptor `index` of this heap.
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// The handle past this heap's last descriptor (its start for a kind
    /// with no step, where [`Heap::index`] finds none). A handle at or past
    /// the start lies in the heap exactly when it is below this: for
    /// integers, floor((handle - start) / step) < count is
    /// handle - start < step * count. A run of handles from one that lies in
    /// the heap is so tested with no division.
    pub(crate) fn end(&self) -> u64 {
        increment(self.desc.kind).map_or(self.start, |step| {
            self.start + u64::from(step) * u64::from(self.desc.count)
        })
    }
}
#[repr(C)]
pub(crate) struct Heap {
    pub(super) object: Object,
    pub(super) desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    pub(super) memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    pub(super) host: HostCell<host::HostHeap>,
    pub(super) pending: std::sync::Mutex<Vec<u32>>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: from descriptor heap methods (the title holds the heap
    // across its own call), and from draw code on `State.heaps` pointers
    // only: `set_heaps` stored them live-validated and AddRef-held for
    // the state's life, so the object cannot be freed under the cast.
    // Any other pointer must go through `live_kind`/`live_host_heap`.
    unsafe { &*this.cast::<Heap>() }
}

/// Whether `ptr` names a live registered heap, and whether it is a
/// sampler heap: the registry read lock held over the cast, which
/// `Heap::drop` waits out to unregister before its fields go.
pub(crate) fn live_kind(ptr: usize) -> Option<bool> {
    let heaps = SHADER_HEAPS.read_or_poison();
    heaps
        .iter()
        .any(|&(_, _, h)| h == ptr)
        // SAFETY: registered heaps are live (removed when dropped).
        .then(|| unsafe { &*(ptr as *const Heap) }.samplers())
}

/// The host heap behind live registered title heap `ptr`, cloned (safe
/// to keep after it drops). The caller must hold the title heap
/// (`State::set_heaps` AddRefs it): then the lock-free published
/// registry snapshot is enough, and the locked registry is only the
/// fallback for a heap whose publication is still in flight.
pub(crate) fn live_host_heap(
    ptr: usize,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap> {
    // SAFETY: null, or a list published for the run.
    let snapshot = unsafe {
        SHADER_HEAPS_READ
            .load(std::sync::atomic::Ordering::Acquire)
            .as_ref()
    };
    if snapshot.is_some_and(|heaps| heaps.iter().any(|&(_, _, h)| h == ptr)) {
        // SAFETY: registered in the snapshot and held by the caller, so
        // it cannot be dropped under us.
        return unsafe { &*(ptr as *const Heap) }
            .host()
            .map(|h| h.heap.clone());
    }
    let heaps = SHADER_HEAPS.read_or_poison();
    if !heaps.iter().any(|&(_, _, h)| h == ptr) {
        return None;
    }
    // SAFETY: registered, alive while the read lock is held.
    unsafe { &*(ptr as *const Heap) }
        .host()
        .map(|h| h.heap.clone())
}
