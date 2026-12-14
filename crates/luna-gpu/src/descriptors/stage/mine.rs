use super::consts::*;
use super::counts::*;
use super::frameset::*;
use super::got::*;
use super::heap::*;
use super::live::*;
use super::order::*;
use super::ranged::*;
use super::shared::*;
use super::table::*;
use super::*;

/// A thread's own: the staging slots it took and has not used, its set of
/// views of per-frame memory, and the views it made at a bind in that set.
pub(super) struct Mine {
    pub(super) slots: Vec<u32>,
    pub(super) set: Arc<FrameSet>,
    /// The frame it began `set` in.
    pub(super) framed_in: u64,
    /// The views of per-frame memory it made at a bind since it began
    /// `set`, by record words.
    pub(super) fallback: Map<Arc<Framed>>,
    /// The views it made in `set`.
    pub(super) made: usize,
    /// The graphics heap's runs (`crate::regions::graphics_heap`), as of
    /// `heap_told` reservations told.
    pub(super) heap: Vec<(u64, u64)>,
    pub(super) heap_told: u64,
}

/// Every thread's own, weakly: a dead thread's `Mine` drops with its
/// thread-local (returning its unused staging slots, [`Mine::drop`]), and
/// [`sweep`] prunes its entry here instead of keeping it for the run.
pub(super) static MINES: Mutex<Vec<std::sync::Weak<Mutex<Mine>>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Arc<Mutex<Mine>> = {
        let mine = Arc::new(Mutex::new(Mine {
            slots: Vec::new(),
            set: FrameSet::new(),
            framed_in: 0,
            fallback: Map::default(),
            made: 0,
            heap: Vec::new(),
            heap_told: u64::MAX,
        }));
        MINES.lock_or_poison().push(Arc::downgrade(&mine));
        mine
    };
}

/// `f` with the calling thread's own locked (by that thread, and by the
/// submitting thread's sweep, which only tries).
pub(super) fn with_mine<R>(f: impl FnOnce(&mut Mine) -> R) -> R {
    MINE.with(|m| f(&mut m.lock_or_poison()))
}

/// Makes `view`'s host view in staging slot `slot` of `heap`, with the
/// slot's shift and title address written and (in diagnostics) what it
/// shows noted: the host resource it views and its shift, or `None` if
/// the making was refused.
pub(super) fn make_in_slot(
    heap: &Heap,
    slot: u32,
    view: &View,
) -> Option<(Option<ID3D12Resource>, u32)> {
    let made = super::super::host::make(view, cpu(heap, slot))?;
    super::super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, made.1);
    super::super::host::write_view_addr(
        heap.view_addrs.as_deref(),
        heap.base + slot,
        super::super::host::view_title_address(view),
    );
    #[cfg(feature = "diagnostics")]
    if let Some(resource) = &made.0 {
        crate::host::shown_after_let_go(resource, heap.base + slot, "a staged view");
    }
    Some(made)
}

impl Mine {
    /// Before a view of per-frame memory is made or looked for: another set
    /// at a new frame, and the graphics heap's runs as told.
    pub(super) fn begin(&mut self) {
        let frame = crate::frame::current();
        if frame != self.framed_in || self.made >= FRAMED_MOST {
            self.next_set(frame);
        }
        let told = crate::regions::told();
        if told != self.heap_told {
            self.heap_told = told;
            self.heap = crate::regions::graphics_heap();
        }
    }

    /// Ends the thread's set of views of per-frame memory and begins
    /// another: the old set ends when the thread lets go of it (its slots
    /// wait for the lists that may name them, [`retire`]), and a record that
    /// carries none of the new set's is made again in it.
    pub(super) fn next_set(&mut self, frame: u64) {
        self.framed_in = frame;
        if self.made == 0 {
            return;
        }
        self.made = 0;
        self.fallback.clear();
        self.set = FrameSet::new();
        count(N::Sets);
    }

    /// Makes `view`, a placed buffer view of per-frame memory `range`, in a
    /// slot of the thread's set; what the list's entry is instead if it
    /// cannot.
    #[allow(clippy::result_large_err)]
    pub(super) fn frame(
        &mut self,
        heap: &Heap,
        view: View,
        range: (u64, u64),
    ) -> Result<Arc<Framed>, Got> {
        let Some(slot) = self.slot(heap) else {
            count(N::Direct);
            return Err(Got::Direct(view));
        };
        // Before the making: a change it does not see comes after.
        let stamp = SEQ.load(SeqCst);
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let Some((resource, _shift)) = make_in_slot(heap, slot, &view) else {
            self.slots.push(slot);
            count(N::Refused + refused_kind(&view));
            return Err(Got::Refused(view));
        };
        #[cfg(feature = "diagnostics")]
        {
            use super::super::host::drawstat;
            drawstat::add(drawstat::FINDS + drawstat::FIND_KINDS - 1, 1);
        }
        // As for a kept view ([`make_kept`]).
        let resolved = super::super::host::buffer_copy_by(&view)
            .filter(|(_, (at, len))| *at >= range.0 && at.saturating_add((*len).max(1)) <= range.1)
            .map(|((copy, at, len), _)| (copy.shared(), at, len));
        let framed = Framed {
            view,
            slot,
            index: heap.base + slot,
            range,
            stamp,
            resolved,
            #[cfg(feature = "diagnostics")]
            why: crate::nullviews::last(),
        };
        let framed = self.set.add(heap, framed, resource);
        self.made += 1;
        // A change told while it was made that meets it: its slot is not
        // its set's. (A change told after this look finds it in its set.)
        if SEQ.load(SeqCst) != stamp && met_since(stamp, range) {
            if heap.owner[slot as usize]
                .compare_exchange(self.set.serial, 0, AcqRel, Relaxed)
                .is_ok()
            {
                moved_now();
            }
            count(N::MetWhileMade);
        }
        Ok(framed)
    }

    /// A staging slot: one of the thread's, or of a block newly taken.
    pub(super) fn slot(&mut self, heap: &Heap) -> Option<u32> {
        if let Some(slot) = self.slots.pop() {
            return Some(slot);
        }
        {
            let mut free = heap.free.lock_or_poison();
            let n = free.len().min(BLOCK as usize);
            let at = free.len() - n;
            self.slots.extend(free.drain(at..));
        }
        if self.slots.is_empty() {
            let first = heap.next.fetch_add(BLOCK, Relaxed);
            if first.checked_add(BLOCK).is_none_or(|end| end > heap.slots) {
                heap.next.fetch_sub(BLOCK, Relaxed);
                STAGED_FULL.fetch_add(1, Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        slots = heap.slots,
                        "staged views: the staged region is full; views are made at single slots of their lists"
                    )
                });
                return None;
            }
            self.slots.extend(first..first + BLOCK);
        }
        self.slots.pop()
    }
}

impl Mine {
    /// Its unused cached slots go back to the heap's free list (zeroed
    /// shifts/view-addresses): used at thread death ([`Mine::drop`]) and
    /// by the sweep for idle threads' sets, whose hoarded slots would
    /// otherwise starve other threads into `STAGED_FULL` fallbacks.
    pub(super) fn give_back_slots(&mut self) {
        let slots = std::mem::take(&mut self.slots);
        if slots.is_empty() {
            return;
        }
        let Some(heap) = heap() else { return };
        for &slot in &slots {
            super::super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, 0);
            super::super::host::write_view_addr(heap.view_addrs.as_deref(), heap.base + slot, 0);
        }
        heap.free.lock_or_poison().extend(slots);
    }
}

impl Drop for Mine {
    /// The thread is gone (its thread-local was the last strong reference;
    /// [`MINES`] holds only a weak one): its unused staging slots go back
    /// to the heap's free list (up to a block per dead thread, leaked for
    /// the run before). They hold no view any record names — a slot is
    /// popped only to make one, and a refused making pushes it back for
    /// reuse as-is — so no live list can read them; the field drop after
    /// this body ends the thread's set through [`retire`] as before.
    fn drop(&mut self) {
        self.give_back_slots();
    }
}

/// The kept view of table entry `i`, retired now because the title
/// released the resource it answers for `generation`: its key cleared
/// first (a bind finds it answers no more), its place cleared with it,
/// and its view handed back for the caller to [`retire`] (its slot and
/// host resource let go only once no live list could still be reading
/// it, the module notes "The order of lists"). `None` if `generation` no
/// longer answers (a later generation's making already replaced or is
/// replacing it, which retires this one on its own path), or the entry
/// holds no view to retire (already let go by [`sweep`]).
pub(super) fn forgot_in(
    table: &Table,
    ranged: &Mutex<Option<Ranged<u32, u32>>>,
    i: u32,
    generation: u32,
) -> Option<Ended> {
    let e = table.made(i)?;
    // Under the lock before the CAS: a maker installs its successor
    // (view+key) only under this lock, so CAS-then-lock could retire
    // the successor it just installed while its key stays live.
    let mut held = e.kept.lock_or_poison();
    let key = e.key.load(Acquire);
    if !answers(key, generation) || e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_err() {
        return None;
    }
    moved_now();
    count(N::Cleared);
    e.view.store(std::ptr::null_mut(), Release);
    let kept = held.take()?;
    if kept.range.is_some()
        && let Some(ranged) = ranged.lock_or_poison().as_mut()
    {
        ranged.remove(i);
    }
    Some(Ended::Kept(kept))
}

/// The title released the resource table entry `i` answers for at
/// `generation`: its kept view, if it still has one, is retired now
/// (not left for [`sweep`] to find, which may be held back for seconds
/// under load, `#4810`), so the layer's own reference beside the slot
/// (`Staged::resource`) is let go in the release path, before the title's
/// other references are, and the host cannot destroy the object while a
/// descriptor still shows it.
pub(crate) fn forgot(i: u32, generation: u32) {
    count(N::Releases);
    if let Some(ended) = forgot_in(&TABLE, &RANGED, i, generation) {
        retire(ended);
    }
}

/// Whether `view` is one the title made of no resource: a null view of its
/// own. It keeps one for each kind of view a shader declares (shader and
/// unordered views of 1D, 2D, cube or 2D array, and 3D textures and of
/// buffers), and its tables show them where a pass binds nothing.
pub(crate) fn of_nothing(view: &View) -> bool {
    matches!(view, View::Shader(0, _) | View::Unordered(0, ..))
}

/// What a view whose making was refused views, for the report: a shader
/// view of a texture (0) or of a buffer (1), an unordered view of a texture
/// (2) or of a buffer (3), a placed buffer view (4), a placed texture view
/// (5).
pub(super) fn refused_kind(view: &View) -> usize {
    let buffer = |r: &usize| usize::from(crate::resource::buffer_bytes(*r as This).is_some());
    match view {
        View::Shader(r, _) => buffer(r),
        View::Unordered(r, ..) => 2 + buffer(r),
        View::Placed(_, resource, _) if resource[0] == BUFFER => 4,
        _ => 5,
    }
}

pub(super) fn is_placed_texture(view: &View) -> bool {
    matches!(view, View::Placed(_, resource, _) if resource[0] != BUFFER)
}

pub(super) fn is_buffer_kept(view: &View, range: Option<(u64, u64)>) -> bool {
    range.is_some() && !is_placed_texture(view)
}

/// The addresses whose changes ([`changed`]) `view` is made again for: the
/// title memory a buffer view's host copy is found by; the address of a
/// placed texture (for the title's texture events, for `crate::formatviews`,
/// and for placed texture UAVs resolved via `TARGETS_AT` / `uav_texture_at`:
/// a view there may resolve to another texture or none); none for another
/// view of a texture.
pub(super) fn range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Placed(_, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(1)))
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(len.max(1))))
        }
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            let (data, len) = crate::resource::buffer_bytes(*r as This)?;
            Some((data as u64, (data as u64).saturating_add(len.max(1))))
        }
        _ => None,
    }
}
