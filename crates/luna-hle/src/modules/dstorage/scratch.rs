use super::*;

/// Largest per-worker scratch buffer retained per slot between requests
/// (4 MiB per slot). Larger outlier requests allocate and free immediately
/// without evicting the warm thread-local buffer.
pub(super) const SCRATCH_RETAIN_CAP: usize = 4 << 20;

/// Process-wide ceiling on total retained scratch capacity across all workers
/// combined (64 MiB). Even with `LARP_DSTORAGE_WORKERS` set up to its max (64),
/// total retained scratch across all threads cannot exceed this budget.
pub(super) const PROCESS_SCRATCH_BUDGET: usize = 64 << 20;

/// Total `Vec::capacity()` bytes currently retained inside all threads'
/// [`WORKER_SCRATCH`] slots.
pub(super) static RETAINED_BYTES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn try_reserve_in(counter: &AtomicUsize, bytes: usize, budget: usize) -> bool {
    if bytes == 0 {
        return true;
    }
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(bytes) else {
            return false;
        };
        if next > budget {
            return false;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

pub(super) fn release_retained(bytes: usize) {
    if bytes > 0 {
        RETAINED_BYTES.fetch_sub(bytes, Ordering::AcqRel);
    }
}

#[derive(Clone, Copy)]
pub(super) enum ScratchSlot {
    /// Compressed or plain file read bounce buffer.
    Source,
    /// Intermediate buffer between zlib inflate and BCPack decode.
    Intermediate,
}

pub(super) struct WorkerScratch {
    pub(super) source: Vec<u8>,
    pub(super) intermediate: Vec<u8>,
}

impl WorkerScratch {
    pub(super) const fn new() -> Self {
        Self {
            source: Vec::new(),
            intermediate: Vec::new(),
        }
    }

    pub(super) fn slot_mut(&mut self, slot: ScratchSlot) -> &mut Vec<u8> {
        match slot {
            ScratchSlot::Source => &mut self.source,
            ScratchSlot::Intermediate => &mut self.intermediate,
        }
    }
}

impl Drop for WorkerScratch {
    fn drop(&mut self) {
        release_retained(self.source.capacity() + self.intermediate.capacity());
    }
}

thread_local! {
    static WORKER_SCRATCH: std::cell::RefCell<WorkerScratch> =
        const { std::cell::RefCell::new(WorkerScratch::new()) };
}

/// Reusable per-worker byte buffer checked out from [`WORKER_SCRATCH`] and
/// returned on drop (subject to both [`SCRATCH_RETAIN_CAP`] and the
/// process-wide [`PROCESS_SCRATCH_BUDGET`]).
///
/// The backing `Vec<u8>` keeps its high-water initialized length so repeat
/// requests avoid per-request `VirtualAlloc`/`VirtualFree` TLB shootdowns and
/// redundant zero-fills while remaining 100% safe Rust.
pub(super) struct ScratchBuf {
    pub(super) buf: Vec<u8>,
    pub(super) len: usize,
    pub(super) slot: ScratchSlot,
}

impl ScratchBuf {
    pub(super) fn take(slot: ScratchSlot, len: usize) -> Self {
        if len == 0 {
            return Self {
                buf: Vec::new(),
                len: 0,
                slot,
            };
        }
        if len > SCRATCH_RETAIN_CAP {
            return Self {
                buf: vec![0; len],
                len,
                slot,
            };
        }
        let mut buf = WORKER_SCRATCH.with(|cell| {
            cell.try_borrow_mut()
                .map(|mut scratch| {
                    let taken = std::mem::take(scratch.slot_mut(slot));
                    release_retained(taken.capacity());
                    taken
                })
                .unwrap_or_default()
        });
        if buf.len() < len {
            if buf.capacity() < len {
                // Allocate fresh power-of-two capacity clamped to `SCRATCH_RETAIN_CAP`
                // so requests near the cap stay retainable and never memcpy stale bytes.
                let target = len.next_power_of_two().min(SCRATCH_RETAIN_CAP);
                buf = Vec::with_capacity(target);
            }
            buf.resize(len, 0);
        }
        Self { buf, len, slot }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf[..self.len]
    }

    pub(super) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

impl std::ops::Deref for ScratchBuf {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl Drop for ScratchBuf {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        let cap = buf.capacity();
        if cap > 0 && cap <= SCRATCH_RETAIN_CAP {
            let slot = self.slot;
            let _ = WORKER_SCRATCH.try_with(|cell| {
                if let Ok(mut scratch) = cell.try_borrow_mut() {
                    let retained = scratch.slot_mut(slot);
                    let old_cap = retained.capacity();
                    if cap > old_cap || (cap == old_cap && buf.len() > retained.len()) {
                        let delta = cap - old_cap;
                        if try_reserve_in(&RETAINED_BYTES, delta, PROCESS_SCRATCH_BUDGET) {
                            *retained = buf;
                        }
                    }
                }
            });
        }
    }
}

/// Source bytes for the decode stage: either borrowed directly from a memory
/// source or backed by a reusable per-worker [`ScratchBuf`].
pub(super) enum SourceBytes {
    Borrowed(&'static [u8]),
    Scratch(ScratchBuf),
}

impl std::ops::Deref for SourceBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Scratch(buf) => buf,
        }
    }
}
