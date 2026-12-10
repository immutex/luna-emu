use super::order::*;
use super::*;

/// On lines of memory of its own (64 bytes each): what recording threads
/// write, kept off the lines of what every one of them reads at each view
/// it names (a write to a line sends it from the other processors' caches).
#[repr(align(64))]
pub(super) struct Apart<T>(T);

impl<T> std::ops::Deref for Apart<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

pub(super) struct Heap {
    /// Held for its slots.
    pub(super) _heap: ID3D12DescriptorHeap,
    pub(super) cpu: usize,
    pub(super) step: usize,
    /// The heap's slot of staging slot 0 (the region's first slot in the
    /// shader-visible view heap), and how many staging slots there are.
    pub(super) base: u32,
    pub(super) slots: u32,
    /// Slots never handed out start here.
    pub(super) next: Apart<AtomicU32>,
    /// The heap's table of raw view shifts (`super::super::host::write_shift`).
    pub(super) shifts: Option<Arc<super::super::host::Shifts>>,
    /// Slots given back.
    pub(super) free: Apart<Mutex<Vec<u32>>>,
    /// Of each staging slot, the serial of the set of views of per-frame
    /// memory ([`FrameSet`]) that has it while the view there stands; 0:
    /// none (a slot of a kept view, a free one, or a view a change met).
    pub(super) owner: Box<[AtomicU64]>,
    /// Of each staging slot, the view of per-frame memory a set made there
    /// ([`FrameSet::add`], stored before the owner): what a record that
    /// carries the slot is found by while its owner is the record's set.
    /// Null once the slot went back.
    pub(super) framed: Box<[AtomicPtr<Framed>]>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Heap {}
// SAFETY: as above.
unsafe impl Sync for Heap {}

/// The region of the shader-visible view heap made first
/// (`super::super::host::HostHeap::new`).
pub(super) static REGION: Apart<OnceLock<Heap>> = Apart(OnceLock::new());

/// Staging slots `base..base + slots` of the
/// shader-visible view heap `heap` (its slot 0 at `cpu`, `step` bytes
/// apart) hold the staged views; its table of raw view shifts is
/// `shifts`. The first view heap made gives them; a later one is told
/// nothing.
pub(crate) fn use_region(
    heap: &ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    base: u32,
    slots: u32,
    shifts: Option<Arc<super::super::host::Shifts>>,
) {
    let made = REGION.set(Heap {
        _heap: heap.clone(),
        cpu: cpu + base as usize * step as usize,
        step: step as usize,
        next: Apart(AtomicU32::new(0)),
        shifts,
        free: Apart(Mutex::new(Vec::new())),
        base,
        slots,
        owner: (0..slots).map(|_| AtomicU64::new(0)).collect(),
        framed: (0..slots)
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect(),
    });
    if made.is_err() {
        tracing::warn!(
            "staged views: a second shader-visible view heap, the lists of its tables name single slots, not staged views"
        );
    }
}

/// Whether `heap` is the view heap that holds the staged views.
pub(crate) fn region_in(heap: &ID3D12DescriptorHeap) -> bool {
    REGION.get().is_some_and(|r| {
        windows::core::Interface::as_raw(&r._heap) == windows::core::Interface::as_raw(heap)
    })
}

pub(super) fn heap() -> Option<&'static Heap> {
    REGION.get()
}

/// The staging slot heap slot `index` is, numbered from 0 (`crate::draw`'s
/// bits per slot); none outside the region.
pub(crate) fn numbered(index: u32) -> Option<usize> {
    let heap = heap()?;
    index
        .checked_sub(heap.base)
        .filter(|&n| n < heap.slots)
        .map(|n| n as usize)
}

/// Where staging slot `slot` is.
pub(super) fn cpu(heap: &Heap, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap.cpu + slot as usize * heap.step,
    }
}
