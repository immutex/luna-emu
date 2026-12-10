use super::*;

/// The most bytes of windows outside buffers whose copies are buffers in
/// the card's memory that the CPU maps (a GPU upload heap: write-combined
/// over the large BAR): 4,096 MB.
///
/// Windows hold what draws and dispatches read from the title's own
/// allocator (root views, vertices, indices, views of memory): one run had
/// 1,452 of them alive, 5,976 MB, every one in the PC's memory, so every
/// such read crossed the bus (the walks' page directory, in that memory,
/// cost the walks 71 ms a frame against 12 in the card's). A mapped window
/// is one buffer: the refresh copies title memory into it as before, the
/// stores going over the bus as the card's copies do now ("sent up"), and
/// shaders read it in the card's memory. Nothing is staged, hashed or sent.
///
/// What it needs is that the CPU never reads the copy: the refresh writes
/// it, and the paths that read a copy are those for shader writes (the
/// snapshot before a submission, the compare and copy-back after), which
/// windows do not take (that run: "0.0 MB compared in 0 ranges of windows outside
/// buffers"; counted on the memory line if one does: it works, slowly),
/// and diagnostics.
///
/// A window is mapped while the bytes are under this number and the card
/// has room by the layer's budget, as for title buffers (`card_for`).
pub(super) const WINDOW_MAPPED_MOST: u64 = 4096 << 20;

/// Mapped windows ([`WINDOW_MAPPED_MOST`]): bytes alive, windows made,
/// windows left in the PC's memory for room, and declarations of shader
/// writes to them (each makes the CPU read the copy over the bus).
pub(crate) static MAPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes the CPU read from copies mapped in the card's memory (`data` of a
/// copy with `mapped`, write-combined over the bus) since the last
/// frame-rate line, by caller: a snapshot of a declared range (0), the
/// compare of the relay's landing and of a waited-for submission (1,
/// `find_all`), unused (2), the relay's merge (3), diagnostics (4:
/// `cpu_side`).
pub(crate) static MAPPED_READ: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts `bytes` read by the CPU from a mapped copy, for `caller` of
/// [`MAPPED_READ`].
pub(super) fn mapped_read(caller: usize, bytes: usize) {
    MAPPED_READ[caller].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// What can lose or spoil bytes shaders wrote between their submission
/// and its landing, counted since the last frame-rate line (each also said
/// in a warning, the first few times):
///
/// 0. a declared range released (no longer closed to refreshes, its
///    snapshot free to be given back or taken again) by a landing flight
///    while another flight still in the air declared it too
///    (`crate::host`'s landing);
/// 1. a range a landing flight would have released twice, once as a range
///    its shaders write and once as a range its card copies write (it is
///    released once);
/// 2. a snapshot given back with parts still noted for
///    [`take_snapshots`] (they would be copied into memory handed to
///    another copy, and the range compared with nothing);
/// 3. unused;
/// 4. a landing's compare or merge of a declared range of a copy in the
///    PC's memory that found no snapshot: what shaders wrote there is not
///    put back;
/// 5. pieces a landing's merge left because title memory was not there
///    (for a copy in the card's memory: its CPU side took the card's bytes
///    and title memory did not);
/// 6. snapshot parts taken by [`take_snapshots`] (for scale);
/// 7. 4 KiB pieces of our writes into title memory
///    (`crate::host::write_mapped`) that failed: a page not there, or one
///    guarded again between its opening and the write
///    (`crate::watch::our_write`).
pub(crate) static RACE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Counts one of [`RACE`]'s kinds and, the first eight times of each,
/// says it with `what`.
pub(crate) fn race(kind: usize, what: impl FnOnce() -> String) {
    let n = RACE[kind].fetch_add(1, Ordering::Relaxed);
    static SAID: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    if kind != 6 && SAID[kind].fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(
            kind,
            count = n + 1,
            "shader-written bytes at risk: {}",
            what()
        );
    }
}

/// A buffer of `size` bytes in the card's memory that the CPU maps, for a
/// window, if it is to be there ([`WINDOW_MAPPED_MOST`]).
pub(super) fn window_mapped_most() -> u64 {
    if crate::cardmem::share_pool() {
        1536 << 20
    } else {
        WINDOW_MAPPED_MOST
    }
}

pub(super) fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = host()?;
    let room = crate::cardmem::may_place(size);
    if !room || MAPPED[0].fetch_add(size, Ordering::Relaxed) + size > window_mapped_most() {
        if room {
            MAPPED[0].fetch_sub(size, Ordering::Relaxed);
        }
        MAPPED[2].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let made = host.card_mapped_buffer_as(crate::hostmem::Pool::Copies, size, true);
    if made.is_none() {
        MAPPED[0].fetch_sub(size, Ordering::Relaxed);
    } else {
        MAPPED[1].fetch_add(1, Ordering::Relaxed);
    }
    made
}
