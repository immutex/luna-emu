use super::heap::*;
use super::order::*;
use super::*;

/// The staging slots of the views one thread made of per-frame memory
/// while it had this set (one frame of its views, or [`FRAMED_MOST`]),
/// the views, and the host resources they show, each once. The thread
/// holds its current set (and a change looking through the sets, for the
/// while it looks): when it lets go, the set ends, its slots answering no
/// more, and its slots, views and resources wait together as a staged
/// view does ([`retire`]).
pub(crate) struct FrameSet {
    /// Its number, never 0 and never another set's: what a record that
    /// carries one of its slots names it by.
    pub(super) serial: u64,
    pub(super) inner: Mutex<SetInner>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for FrameSet {}
// SAFETY: as above.
unsafe impl Sync for FrameSet {}

#[derive(Default)]
pub(super) struct SetInner {
    pub(super) slots: Vec<u32>,
    pub(super) resources: Vec<ID3D12Resource>,
    /// `resources`' pointers, for the dedup in `add` (a set-membership
    /// test instead of a scan of every resource already kept).
    pub(super) resource_ptrs: crate::host::FastSet<usize>,
    /// Its views, by their place in the set (what a record carries).
    pub(super) framed: Vec<Arc<Framed>>,
    /// The span its views' ranges lie in (lowest start to highest end;
    /// none: no view yet), updated in [`FrameSet::add`] under the same
    /// lock as the push, so a change can skip a set it cannot meet.
    pub(super) span: Option<(u64, u64)>,
}

/// Sets not yet ended, now (the slots they hold are counted from
/// [`OPEN_SETS`] when asked, not at each view made); sets given back after
/// they ended and slots they held, since the start.
pub(super) static SETS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) static SERIALS: AtomicU64 = AtomicU64::new(1);
/// The sets not ended: what a change looks through ([`changed`]).
pub(super) static OPEN_SETS: Mutex<Vec<Weak<FrameSet>>> = Mutex::new(Vec::new());
/// The memory every set's views lie in, since the start: from the lowest
/// start to the highest end. A change outside it looks through no set
/// ([`changed`]).
pub(super) static FRAMED_FROM: AtomicU64 = AtomicU64::new(u64::MAX);
pub(super) static FRAMED_TO: AtomicU64 = AtomicU64::new(0);

impl FrameSet {
    pub(super) fn new() -> Arc<Self> {
        SETS[0].fetch_add(1, Relaxed);
        let set = Arc::new(FrameSet {
            serial: SERIALS.fetch_add(1, Relaxed),
            inner: Mutex::default(),
        });
        let mut open = OPEN_SETS.lock_or_poison();
        open.retain(|s| s.strong_count() > 0);
        open.push(Arc::downgrade(&set));
        set
    }

    /// The set has `framed`, in its slot, showing `resource`. The slot
    /// is the set's from here on ([`Heap::owner`]), and the view is found
    /// there ([`Heap::framed`], stored first: a bind that finds the
    /// owner finds the view).
    pub(super) fn add(
        &self,
        heap: &Heap,
        framed: Framed,
        resource: Option<ID3D12Resource>,
    ) -> Arc<Framed> {
        use windows::core::Interface;
        let slot = framed.slot;
        let range = framed.range;
        // Before it is among the set's views: a change that does not find
        // it there, or that found its memory outside all the sets' views,
        // was told before the making's check ([`Mine::frame`]).
        // (Each only ever moves outward: one that holds the range already
        // is left unwritten, as nearly every view finds it.)
        if framed.range.0 < FRAMED_FROM.load(SeqCst) {
            FRAMED_FROM.fetch_min(framed.range.0, SeqCst);
        }
        if framed.range.1 > FRAMED_TO.load(SeqCst) {
            FRAMED_TO.fetch_max(framed.range.1, SeqCst);
        }
        let framed = Arc::new(framed);
        heap.framed[slot as usize].store(Arc::as_ptr(&framed).cast_mut(), Release);
        heap.owner[slot as usize].store(self.serial, Release);
        let mut inner = self.inner.lock_or_poison();
        inner.slots.push(slot);
        if let Some(resource) = resource
            && inner.resource_ptrs.insert(resource.as_raw() as usize)
        {
            inner.resources.push(resource);
        }
        inner.framed.push(framed.clone());
        inner.span = Some(match inner.span {
            Some((from, to)) => (from.min(range.0), to.max(range.1)),
            None => range,
        });
        framed
    }

    /// The slots it has.
    #[cfg(feature = "diagnostics")]
    pub(super) fn len(&self) -> usize {
        self.inner.lock_or_poison().slots.len()
    }
}

impl Drop for FrameSet {
    /// The set ends: its slots answer no more (their owners cleared), and
    /// only then do they wait, with its views and resources ([`retire`]).
    fn drop(&mut self) {
        let inner = std::mem::take(self.inner.get_mut().unwrap_or_else(|e| e.into_inner()));
        SETS[0].fetch_sub(1, Relaxed);
        if let Some(heap) = heap() {
            for &slot in &inner.slots {
                heap.owner[slot as usize].store(0, Release);
            }
        }
        retire(Ended::Set(inner));
    }
}
