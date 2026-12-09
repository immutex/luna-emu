//! Deep descriptor hosting, staging, slot reclamation, and root-table
//! compilation subsystem.
//!
//! Consolidates `descriptor` ([`heap`]), `descriptor::host` ([`host`]),
//! `descriptor::stage` ([`stage`]), `slotfree`, and `tablefill` behind
//! explicit seams:
//! - [`register_heap_drop_hook`] / [`notify_heap_destroyed`]: breaks the
//!   circular `descriptors <-> draw / memory` raw-pointer cache coupling so
//!   consumers subscribe to heap teardown instead of `descriptors` importing
//!   them.
//! - [`DescriptorBackend`]: outbound seam abstracting host descriptor slot
//!   allocation, nulling, and copies (with deterministic
//!   [`FakeDescriptorBackend`] for tests).
//! - [`DescriptorSpace`]: instantiable slot allocator with flight-fenced
//!   reclamation (unifying staged/dynamic slot lifetime management).
//! - [`TableCompiler`]: generation-stamped root-table compiler caching
//!   compiled descriptor tables across draws.

pub mod heap;
pub mod slotfree;
pub mod tablefill;

pub use heap::*;
pub(crate) use heap::{host, stage};

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Listeners notified whenever a title [`Heap`]'s backing [`host::HostHeap`]
/// is destroyed, breaking reverse coupling from `descriptors` into `draw` and
/// `memory`.
static HEAP_DROP_HOOKS: Mutex<Vec<fn(usize)>> = Mutex::new(Vec::new());

/// Registers a callback invoked with the destroyed `HostHeap` address whenever
/// a title descriptor heap is dropped. Deduplicated by function pointer.
pub(crate) fn register_heap_drop_hook(hook: fn(usize)) {
    let mut hooks = HEAP_DROP_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    if !hooks.iter().any(|&h| std::ptr::fn_addr_eq(h, hook)) {
        hooks.push(hook);
    }
}

/// Broadcasts heap destruction to all registered drop listeners outside the
/// registry lock.
pub(crate) fn notify_heap_destroyed(host_ptr: usize) {
    let snapshot: Vec<fn(usize)> = {
        let hooks = HEAP_DROP_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
        hooks.clone()
    };
    for hook in snapshot {
        hook(host_ptr);
    }
}

/// Outbound seam abstracting low-level host descriptor heap operations so
/// [`DescriptorSpace`] and [`TableCompiler`] can be tested deterministically
/// without a D3D12 device.
pub trait DescriptorBackend: Send + Sync {
    fn write_null(&self, slot: u32);
    fn copy_slot(&self, dst_slot: u32, src_slot: u32);
}

/// Deterministic in-memory [`DescriptorBackend`] for unit tests.
#[derive(Default)]
pub struct FakeDescriptorBackend {
    pub ops: Mutex<Vec<BackendOp>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendOp {
    WriteNull(u32),
    Copy { dst: u32, src: u32 },
}

impl FakeDescriptorBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn take_ops(&self) -> Vec<BackendOp> {
        std::mem::take(&mut *self.ops.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl DescriptorBackend for FakeDescriptorBackend {
    fn write_null(&self, slot: u32) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(BackendOp::WriteNull(slot));
    }

    fn copy_slot(&self, dst_slot: u32, src_slot: u32) {
        self.ops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(BackendOp::Copy { dst: dst_slot, src: src_slot });
    }
}

/// Instantiable dynamic descriptor slot allocator with flight-fenced
/// reclamation.
pub struct DescriptorSpace {
    capacity: u32,
    next_free: u32,
    free_list: Vec<u32>,
    pending_reclaim: BTreeMap<u64, Vec<u32>>,
}

impl DescriptorSpace {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            next_free: 0,
            free_list: Vec::new(),
            pending_reclaim: BTreeMap::new(),
        }
    }

    /// Allocates one descriptor slot, reusing reclaimed slots before bumping.
    pub fn alloc(&mut self) -> Option<u32> {
        if let Some(slot) = self.free_list.pop() {
            return Some(slot);
        }
        if self.next_free < self.capacity {
            let slot = self.next_free;
            self.next_free += 1;
            return Some(slot);
        }
        None
    }

    /// Stages `slot` for reclamation once `flight` completes on the GPU.
    pub fn retire_slot(&mut self, slot: u32, flight: u64) {
        self.pending_reclaim.entry(flight).or_default().push(slot);
    }

    /// Reclaims every retired slot whose flight has completed (`<= completed`),
    /// nulling it via `backend` before returning it to the free pool.
    pub fn reclaim_completed(
        &mut self,
        completed_flight: u64,
        backend: &dyn DescriptorBackend,
    ) -> usize {
        let ready_keys: Vec<u64> = self.pending_reclaim.range(..=completed_flight).map(|(&k, _)| k).collect();
        let mut reclaimed = 0usize;
        for key in ready_keys {
            if let Some(slots) = self.pending_reclaim.remove(&key) {
                for slot in slots {
                    backend.write_null(slot);
                    self.free_list.push(slot);
                    reclaimed += 1;
                }
            }
        }
        reclaimed
    }

    pub fn pending_count(&self) -> usize {
        self.pending_reclaim.values().map(Vec::len).sum()
    }
}

/// Generation-stamped root-table compiler caching compiled `(table_addr -> host_slots)`
/// mappings across draws and invalidating only when `generation` advances.
#[derive(Default)]
pub struct TableCompiler {
    cache: HashMap<u64, (u64, Vec<u32>)>,
}

impl TableCompiler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns cached host slots for `(table_addr, generation)`, or compiles
    /// and caches fresh host slots from `source_slots` via `space` + `backend`.
    pub fn compile(
        &mut self,
        table_addr: u64,
        generation: u64,
        source_slots: &[u32],
        space: &mut DescriptorSpace,
        backend: &dyn DescriptorBackend,
        flight: u64,
    ) -> Option<&[u32]> {
        if let Some((cached_gen, _)) = self.cache.get(&table_addr)
            && *cached_gen == generation
        {
            return self.cache.get(&table_addr).map(|(_, s)| s.as_slice());
        }
        // Retire old slots for this table before allocating replacements.
        if let Some((_, old_slots)) = self.cache.remove(&table_addr) {
            for slot in old_slots {
                space.retire_slot(slot, flight);
            }
        }
        let mut compiled = Vec::with_capacity(source_slots.len());
        for &src in source_slots {
            let dst = space.alloc()?;
            backend.copy_slot(dst, src);
            compiled.push(dst);
        }
        self.cache.insert(table_addr, (generation, compiled));
        self.cache.get(&table_addr).map(|(_, s)| s.as_slice())
    }

    pub fn invalidate(&mut self, table_addr: u64, space: &mut DescriptorSpace, flight: u64) {
        if let Some((_, old_slots)) = self.cache.remove(&table_addr) {
            for slot in old_slots {
                space.retire_slot(slot, flight);
            }
        }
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
    fn descriptor_space_and_table_compiler_cache_invalidate_and_reclaim() {
        let mut space = DescriptorSpace::new(4);
        let backend = FakeDescriptorBackend::new();
        let mut compiler = TableCompiler::new();

        // First compile allocates slots 0 and 1.
        let s1 = compiler.compile(0x1000, 1, &[10, 20], &mut space, &backend, 1).unwrap().to_vec();
        assert_eq!(s1, vec![0, 1]);
        assert_eq!(
            backend.take_ops(),
            vec![BackendOp::Copy { dst: 0, src: 10 }, BackendOp::Copy { dst: 1, src: 20 }]
        );

        // Same generation hits cache with zero backend copies.
        let s1_hit = compiler.compile(0x1000, 1, &[10, 20], &mut space, &backend, 1).unwrap().to_vec();
        assert_eq!(s1_hit, s1);
        assert!(backend.take_ops().is_empty());

        // New generation retires 0,1 at flight 2 and allocates 2,3.
        let s2 = compiler.compile(0x1000, 2, &[30, 40], &mut space, &backend, 2).unwrap().to_vec();
        assert_eq!(s2, vec![2, 3]);
        assert_eq!(space.pending_count(), 2);
        assert_eq!(space.reclaim_completed(1, &backend), 0);
        assert_eq!(space.reclaim_completed(2, &backend), 2);
        assert_eq!(space.pending_count(), 0);
        assert_eq!(
            backend.take_ops(),
            vec![
                BackendOp::Copy { dst: 2, src: 30 },
                BackendOp::Copy { dst: 3, src: 40 },
                BackendOp::WriteNull(0),
                BackendOp::WriteNull(1),
            ]
        );

        // Reclaimed slots are reused on subsequent compile after invalidate.
        compiler.invalidate(0x1000, &mut space, 3);
        let s3 = compiler.compile(0x1000, 3, &[50], &mut space, &backend, 3).unwrap().to_vec();
        assert_eq!(s3, vec![1]);
    }

    #[test]
    fn heap_drop_hook_broadcasts_without_circular_coupling() {
        register_heap_drop_hook(record_drop);
        notify_heap_destroyed(0xDEAD_BEEF);
        assert_eq!(LAST_DROPPED.load(Ordering::SeqCst), 0xDEAD_BEEF);
    }
}
