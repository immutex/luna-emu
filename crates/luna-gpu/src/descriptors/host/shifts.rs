/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, mapped, and what each of them holds, in memory of
/// ours.
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) struct Shifts<B = ID3D12Resource> {
    /// Backing resource owning the mapped memory at `card`, kept alive for as
    /// long as any `Arc<Shifts>` (including `stage::REGION`) exists.
    pub(super) buffer: B,
    card: *mut u32,
    /// The shift each dword holds (0, 4, 8 or 12: `raw_window`).
    held: Box<[std::sync::atomic::AtomicU8]>,
}
// SAFETY: `buffer` owns the mapping for as long as `Shifts` lives; a slot's
// dword has one writer at a time ([`write_shift`]).
unsafe impl Send for Shifts<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for Shifts<ID3D12Resource> {}

/// Shifts stored to a table, and those its slot held already (diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
static SHIFTS_SET: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl<B> Shifts<B> {
    /// Over the table mapped at `card`, kept alive by `buffer`:
    /// `SLOT_STRIDES_COUNT` dwords of zero.
    pub(super) fn new(buffer: B, card: *mut u32) -> Self {
        let held = (0..luna_shader::emit::SLOT_STRIDES_COUNT)
            .map(|_| std::sync::atomic::AtomicU8::new(0))
            .collect();
        Self { buffer, card, held }
    }

    /// The shift in bytes recorded for host slot `index` (0 for slots
    /// past the table), for packing into table words (`t252`).
    pub(crate) fn held_shift(&self, index: u32) -> u32 {
        self.held.get(index as usize).map_or(0, |h| {
            u32::from(h.load(std::sync::atomic::Ordering::Acquire))
        })
    }
}

/// A view heap's table of view title addresses ([`HostHeap::set_view_address`]):
/// two dwords per slot (lo, hi of the title address of the buffer a view
/// names), for shaders that pick a buffer descriptor from a table at a
/// computed index and read its address dwords as numbers
/// (`luna_shader::emit::SLOT_VIEW_ADDR`). Its bytes are in the mapped
/// buffer, like [`Shifts`]' — a dword is stored only when its slot's
/// address changes, and the table is never read back.
pub(crate) struct ViewAddrs<B = ID3D12Resource> {
    pub(super) buffer: B,
    card: *mut u32,
    /// The address each slot's pair holds (0: none written).
    held: Box<[std::sync::atomic::AtomicU64]>,
}
// SAFETY: as for `Shifts`.
unsafe impl Send for ViewAddrs<ID3D12Resource> {}
// SAFETY: as for `Shifts`.
unsafe impl Sync for ViewAddrs<ID3D12Resource> {}

impl<B> ViewAddrs<B> {
    /// Over the table mapped at `card`, kept alive by `buffer`:
    /// `SLOT_VIEW_ADDR_COUNT` dwords of zero.
    pub(super) fn new(buffer: B, card: *mut u32) -> Self {
        let held = (0..luna_shader::emit::SLOT_STRIDES_COUNT)
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect();
        Self { buffer, card, held }
    }
}

/// Host slot `index` of the heap whose table is `addrs` (none: no
/// table) holds a view of the title buffer at `addr` (0: no view, or
/// none whose address a shader may read). By the slot's one maker at a
/// time, as [`write_shift`].
pub(crate) fn write_view_addr<B>(addrs: Option<&ViewAddrs<B>>, index: u32, addr: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(addrs) = addrs else {
        return;
    };
    let Some(held) = addrs.held.get(index as usize) else {
        return;
    };
    if held.load(Relaxed) == addr {
        return;
    }
    held.store(addr, Relaxed);
    // SAFETY: inside the mapping (two dwords a slot); shaders read it
    // while we write (written with the slot's descriptor, likewise).
    unsafe {
        addrs
            .card
            .add(2 * index as usize)
            .write_volatile(addr as u32);
        addrs
            .card
            .add(2 * index as usize + 1)
            .write_volatile((addr >> 32) as u32);
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
pub(crate) fn write_shift<B>(shifts: Option<&Shifts<B>>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let same = u32::from(held.load(Relaxed)) == shift;
    #[cfg(feature = "diagnostics")]
    SHIFTS_SET[usize::from(same)].fetch_add(1, Relaxed);
    if same {
        return;
    }
    held.store(u8::try_from(shift).unwrap_or(u8::MAX), Release);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
}

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, same] = [0, 1].map(|i| SHIFTS_SET[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} stored to the heap's table, {same:.0} left as the slot's shift was already"
    );
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::{Shifts, write_shift};

    struct Backing {
        dropped: Arc<AtomicBool>,
        _mem: Box<[u32]>,
    }
    impl Drop for Backing {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn shifts_keeps_backing_buffer_alive_after_heap_handle_drops() {
        let dropped = Arc::new(AtomicBool::new(false));
        let mut mem = vec![0u32; luna_shader::emit::SLOT_STRIDES_COUNT as usize].into_boxed_slice();
        let ptr = mem.as_mut_ptr();
        let backing = Backing {
            dropped: dropped.clone(),
            _mem: mem,
        };

        let heap_side = Rc::new(Shifts::new(backing, ptr));
        // Simulates `stage::REGION` cloning its shared `Shifts` handle from `HostHeap::new`.
        let stage_side = Rc::clone(&heap_side);

        // Dropping the `HostHeap`-side owner must NOT drop the backing buffer
        // while `stage::REGION` still holds its clone.
        drop(heap_side);
        assert!(!dropped.load(Ordering::SeqCst));

        // Writes through the surviving clone land in the still-live buffer,
        // skip unchanged shifts, and ignore out-of-bounds indices.
        write_shift(Some(&stage_side), 7, 12);
        // SAFETY: `stage_side` still owns `backing._mem` (`ptr` is live).
        assert_eq!(unsafe { ptr.add(7).read_volatile() }, 12);

        // Unchanged shift (12) skips the write (verified by overwriting the
        // backing slot with a sentinel and observing `write_shift` leaves it).
        // SAFETY: `ptr` is live and exclusively accessed by this test.
        unsafe { ptr.add(7).write_volatile(0xDEAD_BEEF) };
        write_shift(Some(&stage_side), 7, 12);
        assert_eq!(unsafe { ptr.add(7).read_volatile() }, 0xDEAD_BEEF);

        // Changing back to 4 updates the backing slot.
        write_shift(Some(&stage_side), 7, 4);
        assert_eq!(unsafe { ptr.add(7).read_volatile() }, 4);

        // Out-of-bounds index is a no-op.
        write_shift(Some(&stage_side), luna_shader::emit::SLOT_STRIDES_COUNT, 8);

        // Only dropping the final handle releases the backing buffer.
        drop(stage_side);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn view_addrs_write_lo_hi_and_skip_unchanged() {
        use super::super::write_view_addr;
        use super::ViewAddrs;
        let mut mem = vec![0u32; luna_shader::emit::SLOT_VIEW_ADDR_COUNT as usize];
        let ptr = mem.as_mut_ptr();
        let addrs = ViewAddrs::new((), ptr);
        write_view_addr(Some(&addrs), 3, 0x1234_5678_9ABC_DEF0);
        assert_eq!(unsafe { ptr.add(6).read_volatile() }, 0x9ABC_DEF0);
        assert_eq!(unsafe { ptr.add(7).read_volatile() }, 0x1234_5678);
        // Unchanged address: the write is skipped (sentinel survives).
        unsafe { ptr.add(6).write_volatile(0xDEAD_BEEF) };
        write_view_addr(Some(&addrs), 3, 0x1234_5678_9ABC_DEF0);
        assert_eq!(unsafe { ptr.add(6).read_volatile() }, 0xDEAD_BEEF);
        // Out-of-bounds index is a no-op; None table is a no-op.
        write_view_addr(Some(&addrs), luna_shader::emit::SLOT_STRIDES_COUNT, 1);
        write_view_addr(None::<&ViewAddrs>, 0, 1);
        drop(addrs);
        drop(mem);
    }
}
