use super::*;

/// Small title buffers' copies (under [`CARD_LEAST`]), alive
/// (they stay in the PC's memory). Then, since the frame-rate line that
/// last logged them (it takes them): 1/2 copies asked for (bound, or brought
/// up to date) in the card's memory and in the PC's only.
pub(crate) static SMALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame line, why `Shadow::merge_under_writes` asked for
/// a settle: the copy not write-watched, the journal could not say what
/// the title wrote, no snapshot, more changed runs than a submission
/// takes for copies in the card's memory.
pub(crate) static MERGE_SETTLES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The host copies of big title buffers are in the card's own memory
/// (since one run showed it holds: the BVH skinning list went from 50.5 to
/// 4.5 ms on the card).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of one run, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card:
/// the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// A title buffer of [`CARD_LEAST`] bytes or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back_with`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
///
/// The smallest title buffer whose copy goes to the card's memory, in
/// bytes. One run's gameplay has ten title buffers of 16 MiB or more, 494
/// MB, and 1,650 MB of the card's budget free. From 1 MiB up and 1,024 MB
/// in all ([`CARD_MOST`]; it was 16 and 512): the shader writes of the
/// smaller buffers are then found by the card's hashes too, and with that
/// the first room's walls were drawn in every run.
pub(super) const CARD_LEAST: u64 = 1 << 20;
/// The most bytes of copies in the card's memory (their "before" twins not
/// counted: a copy shaders write takes its size twice).
pub(super) const CARD_MOST: u64 = 1024 << 20;

/// Bytes alive of copies' card sides, and of their "before" twins.
pub(super) static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The copies in the card's memory.
pub(super) static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Fast check set whenever any card-memory shadow records dirty CPU ranges
/// ([`Shadow::card_changed`]) and cleared when [`card_dirty`] drains them.
pub(super) static CARD_DIRTY_ANY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Lock-free fast-path hint for [`card_dirty`]: how many cards hold
/// unmerged `sent` ranges, so a sweep with nothing dirty still runs to
/// prune them (and a sweep with neither hint set takes no lock at all).
pub(super) static CARD_ACTIVE_SENT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Reusable buffer for [`crate::watch::writes_into`] across parallel refresh workers.
    pub(super) static WATCH_SCRATCH: std::cell::RefCell<Vec<(usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether any card-memory shadow may have un-sent dirty CPU ranges.
#[inline]
pub(crate) fn has_card_dirty() -> bool {
    CARD_DIRTY_ANY.load(Ordering::Acquire)
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    // Pruned here as [`card_dirty`] prunes: a dead copy's weak entry
    // otherwise stays in the vec for the run, counted around forever.
    {
        let mut carded = CARDED.lock_or_poison();
        carded.retain(|w| w.strong_count() > 0);
        out[7] = carded.len() as u64;
    }
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: the size is at least [`CARD_LEAST`]
/// and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
pub(super) fn card_most() -> u64 {
    if crate::cardmem::share_pool() {
        512 << 20
    } else {
        CARD_MOST
    }
}

pub(super) fn card_for(size: u64) -> Option<ID3D12Resource> {
    let (least, most) = (CARD_LEAST, card_most());
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Below the host RAM floor (Kelvaroq 0091/0099, ported) a new card
    // copy is not made either: the copy stays on the host. Uploads that
    // return host memory are never gated on this.
    if !crate::host::host_ram_ok() {
        return None;
    }
    // Only while the card has room by the layer's budget
    // (`crate::cardmem::may_place`), and [`CARD_MOST`] at most.
    if !crate::cardmem::may_place(size) {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(crate::hostmem::Pool::Copies, size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}
