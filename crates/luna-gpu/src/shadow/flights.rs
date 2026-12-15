use super::*;

/// How many submissions that are not copied back yet declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
///
/// A map by range (one run: a list searched from the start at each of the
/// 6,900 declarations a frame, with every flight in the air holding its
/// ranges once the settles were gone).
/// A copy's ranges shaders may be writing ([`Shadow::writing`]), in the
/// order declared, with a set of them: whether a range is there already is
/// asked at every declaration (6,900 a frame in that run), and a list of the
/// ranges of every flight in the air was searched from the start each
/// time.
///
/// `closed` holds the ranges declared only by [`Shadow::closing`]: closed
/// to refreshes and with no snapshot (nothing of them is put back).
#[derive(Default)]
pub(super) struct Pending {
    pub(super) list: Vec<(usize, usize)>,
    pub(super) set: crate::host::FastSet<(usize, usize)>,
    pub(super) closed: crate::host::FastSet<(usize, usize)>,
}

impl Pending {
    pub(super) fn contains(&self, range: &(usize, usize)) -> bool {
        self.set.contains(range)
    }

    pub(super) fn push(&mut self, range: (usize, usize)) {
        if self.set.insert(range) {
            self.list.push(range);
        }
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&(usize, usize)) -> bool) {
        let (set, closed) = (&mut self.set, &mut self.closed);
        self.list.retain(|r| {
            let kept = keep(r);
            if !kept {
                set.remove(r);
                closed.remove(r);
            }
            kept
        });
    }

    /// Whether `range` is declared only as closed ([`Shadow::closing`]).
    pub(super) fn closed(&self, range: &(usize, usize)) -> bool {
        !self.closed.is_empty() && self.closed.contains(range)
    }
}

impl std::ops::Deref for Pending {
    type Target = [(usize, usize)];
    fn deref(&self) -> &[(usize, usize)] {
        &self.list
    }
}

#[derive(Default)]
pub(super) struct Flights(pub(super) crate::host::FastMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    pub(super) fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, 0));
        if f.0 == 0 || f.1 != number {
            f.0 += 1;
            f.1 = number;
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    pub(super) fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) => {
                    f.0 = f.0.saturating_sub(1);
                    if f.0 == 0 {
                        self.0.remove(range);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The merge of what the card wrote in a stretch of a copy. `now` is what
/// the card's memory holds there, read once; `was` is the copy's reference
/// for the stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `was`) goes into `title`; every other byte of
/// `title` keeps what was read, so a byte the title wrote and the card did
/// not keeps the title's value. The runs of changed bytes that title memory
/// did not already hold are added to `runs`, as (offset in the stretch plus
/// `at`, bytes): those, and only those, are stored into title memory
/// ([`store_runs`]). A byte between them is not stored, not even with the
/// value just read: a title thread may write it between the read and the
/// store, and nothing excludes it (title writes to write-watched memory
/// fault nowhere), so the store would undo the title's write.
///
/// Nothing is stored into `now`'s source here, and the relay's callers
/// store nothing there: the card may be writing it for a later flight at
/// this moment, and a store there, even of the value just read, could undo
/// that write. Each caller sets the reference itself. (The merge of a
/// waited-for submission stores the merged stretch back into the copy.)
pub(super) fn merge_piece(
    now: &[u8],
    was: &[u8],
    title: &mut [u8],
    at: usize,
    runs: &mut Vec<(usize, usize)>,
) {
    for (a, n) in changed_runs(now, was) {
        let (card, title) = (&now[a..a + n], &mut title[a..a + n]);
        if title != card {
            title.copy_from_slice(card);
            runs.push((at + a, n));
        }
    }
}

/// Stores the runs of a merge ([`merge_piece`]) into title memory: `runs`
/// are (offset, bytes) in `bytes`, whose offset 0 is title address `start`,
/// in order. One [`crate::watch::our_write`] over the runs' cover, from the
/// first run's first byte to the last run's last: the notices of a layer
/// write (final ranges, buffer objects, the title's textures, the fed heap)
/// and the opening of the guarded blocks are made once for the cover, under
/// one hold of the guards' lock, and the runs are written one by one
/// inside it. The notices over the cover are more than was stored, never
/// less: each only makes its consumer take title memory again. The bytes
/// between runs are not written, so the kernel's write watch marks only
/// the pages of runs; a title write between them marks its own.
///
/// What it costs: one kernel write (`crate::host::write_mapped`) per run,
/// all of them inside the one hold of the guards' lock, which a title
/// write to a guarded block anywhere waits for. A stretch of values the
/// card changed in some bytes and not others (floats whose high byte
/// stays) is a run every few bytes ([`STORED`] counts them). The bytes
/// stored; the runs not wholly stored (title memory not writable there,
/// `crate::host::write_mapped`) are added to `failed`, in order.
pub(super) fn store_runs(
    start: usize,
    bytes: &[u8],
    runs: &[(usize, usize)],
    failed: &mut Vec<(usize, usize)>,
) -> usize {
    let (Some(&(first, _)), Some(&(last, n))) = (runs.first(), runs.last()) else {
        return 0;
    };
    let mut stored = 0;
    crate::watch::our_write(start + first, last + n - first, || {
        for &(a, n) in runs {
            if crate::host::write_mapped((start + a) as *mut u8, bytes[a..a + n].as_ptr(), n) {
                stored += n;
            } else {
                failed.push((a, n));
            }
        }
    });
    #[cfg(feature = "diagnostics")]
    for (count, v) in STORED.iter().zip([1, runs.len(), last + n - first, stored]) {
        count.fetch_add(v as u64, Ordering::Relaxed);
    }
    stored
}

/// A relay's reference (`held`, the stretch of the copy's reference that
/// starts at offset `from` of the merged stretch) takes what the card wrote
/// (`now`), except where a run of the merge could not be stored (`failed`,
/// offsets in the merged stretch, in order): there it keeps what it held,
/// so the card's bytes still differ from it and the next merge that looks
/// at the piece (a later flight's relay while a flight declares the range,
/// or a card copy's landing) stores them again. Once the range is done
/// with, a PC copy's snapshot goes, and bytes still not stored are lost.
pub(super) fn take_stored(held: &mut [u8], now: &[u8], from: usize, failed: &[(usize, usize)]) {
    let end = from + held.len();
    let mut at = from;
    for &(a, n) in failed {
        let (a, b) = (a.max(from), (a + n).min(end));
        if a >= b {
            continue;
        }
        if at < a {
            held[at - from..a - from].copy_from_slice(&now[at - from..a - from]);
        }
        at = at.max(b);
    }
    if at < end {
        held[at - from..].copy_from_slice(&now[at - from..]);
    }
}

/// Diagnostics, since the last frame-rate line, of [`store_runs`]: stores,
/// their runs, the bytes from each store's first run to its last, and the
/// bytes stored ([`back_line`] says them).
#[cfg(feature = "diagnostics")]
pub(super) static STORED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

// Range subtraction lives in `crate::regions::gaps` (one implementation,
// sorted-skip); this module's callers sort their skip lists once (in
// `busy` and after collecting `pending`) and iterate the gaps directly.

/// Snapshot memory kept for reuse (already touched, so no page faults).
pub(super) static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in one run).
pub(super) fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock_or_poison();
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Maximum total capacity (64 MiB) and single-buffer ceiling retained in [`POOL`].
pub(super) const SNAPSHOT_POOL_KEPT: usize = 64 << 20;

/// Returns a snapshot buffer to the pool: refuses zero-capacity buffers and
/// single buffers larger than [`SNAPSHOT_POOL_KEPT`], keeps at most 8 buffers
/// totaling at most [`SNAPSHOT_POOL_KEPT`] bytes, and drops evictions outside
/// [`POOL`]'s lock.
pub(super) fn give_back(v: Vec<u8>) {
    if v.capacity() == 0 || v.capacity() > SNAPSHOT_POOL_KEPT {
        return;
    }
    let dropped = {
        let mut pool = POOL.lock_or_poison();
        pool.push(v);
        pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
        let mut dropped = if pool.len() > 8 {
            pool.drain(8..).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut total = 0usize;
        let mut i = 0;
        while i < pool.len() {
            let next = total.saturating_add(pool[i].capacity());
            if next <= SNAPSHOT_POOL_KEPT {
                total = next;
                i += 1;
            } else {
                dropped.push(pool.remove(i));
            }
        }
        dropped
    };
    drop(dropped);
}

pub(super) const NOT_WATCHED: u8 = 2;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
pub(super) const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
pub(super) fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
pub(super) fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// The unit shader writes are looked for and put back in.
pub(super) const PIECE: usize = 64 << 10;

// The snapshots of a submission's shader-written ranges, and the compare
// that finds what the shaders wrote, run on several threads across ranges.
//
// Both ran range by range on the submitting thread, a range on several
// threads only if it was 16 MiB or more. The ranges left on the CPU's side
// since the big buffers went to the card are small and many: in one run,
// 7,024 declared ranges a frame, 375 MB of them compared after the card
// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
// and 35 ms of comparing, one thread, bound by one core's memory speed.
//
// So a submission's snapshots are noted as it is prepared
// and taken together when its refreshes are done, just before it goes to
// the card ([`take_snapshots`]), and the compares of everything declared
// run together after the card ([`find_all`]), both cut into pieces of
// work of about 1 MiB for a few threads that are kept ([`wide`]). The
// bytes taken and the bytes compared are the same ones: a range's bytes
// cannot change between the moment it is declared and the end of the
// preparing (a declared range is left alone by every refresh, the title's
// own copies write title memory and not the copy, and the card runs the
// lists only afterwards).

pub(super) type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: active batches queued in FIFO order, and the
/// word that a batch has unclaimed jobs.
pub(super) struct Workers {
    batches: Mutex<std::collections::VecDeque<Arc<WideBatch>>>,
    more: std::sync::Condvar,
}

/// The jobs of one call of [`wide`], stolen in small chunks by atomic index
/// without per-job allocations or per-job locks.
pub(super) struct WideBatch {
    pub(super) id: u64,
    pub(super) next: AtomicUsize,
    pub(super) remaining: AtomicUsize,
    pub(super) slots: Box<[std::cell::UnsafeCell<Option<Job>>]>,
    pub(super) done: (Mutex<bool>, std::sync::Condvar),
    pub(super) panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

// SAFETY: Each index in `slots` is claimed exclusively by one thread via
// `next.fetch_add`, `Job: Send`, and `WideBatch` is shared via `Arc`.
unsafe impl Sync for WideBatch {}

impl WideBatch {
    fn chunk_size(&self) -> usize {
        (self.slots.len() / 16).clamp(1, 4)
    }

    fn record_panic(&self, panic: Box<dyn std::any::Any + Send>) {
        let mut slot = self.panic.lock_or_poison();
        if slot.is_none() {
            *slot = Some(panic);
            return;
        }
        drop(slot);
        drop(panic);
    }
}

pub(super) struct ChunkDone<'a> {
    batch: &'a WideBatch,
    left: usize,
}

impl ChunkDone<'_> {
    fn finish(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        self.left -= n;
        if self.batch.remaining.fetch_sub(n, Ordering::AcqRel) == n {
            let mut done = self.batch.done.0.lock_or_poison();
            *done = true;
            self.batch.done.1.notify_all();
        }
    }
}

impl Drop for ChunkDone<'_> {
    fn drop(&mut self) {
        self.finish(self.left);
    }
}

pub(super) fn next_batch(
    batches: &mut std::collections::VecDeque<Arc<WideBatch>>,
) -> Option<Arc<WideBatch>> {
    // Advisory "fully claimed" hint: monotonic fetch_add only under-reports, never over-claims.
    while batches
        .front()
        .is_some_and(|b| b.next.load(Ordering::Relaxed) >= b.slots.len())
    {
        batches.pop_front();
    }
    batches.front().cloned()
}

pub(super) fn run_batch(batch: &WideBatch, stop_when: Option<&AtomicUsize>) -> usize {
    let total = batch.slots.len();
    let chunk = batch.chunk_size();
    let mut ran = 0usize;
    loop {
        if stop_when.is_some_and(|rem| rem.load(Ordering::Acquire) == 0) {
            break;
        }
        let start = batch.next.fetch_add(chunk, Ordering::Relaxed);
        if start >= total {
            break;
        }
        let end = (start + chunk).min(total);
        let _done = ChunkDone {
            batch,
            left: end - start,
        };
        let mut panicked = false;
        for i in start..end {
            // SAFETY: `next.fetch_add` gives this thread exclusive access to
            // indices `start..end`, and `slots` was initialized before publishing `batch`.
            let job = unsafe { (*batch.slots[i].get()).take() };
            if let Some(job) = job {
                let _zone = luna_tracy::zone!("refresh job");
                if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
                    && !panicked
                {
                    batch.record_panic(panic);
                    panicked = true;
                }
                ran += 1;
            }
            // The chunk is finished whole by `done`'s Drop at the loop's
            // end, not per item.
        }
    }
    ran
}

thread_local! {
    /// This thread's calls of [`wide`] are counted apart ([`wide_behind`]).
    static WIDE_BEHIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread's calls of [`wide`] are counted apart from the
/// submitting side's ([`WIDE_POOL`]: the thread that lands flights).
pub(crate) fn wide_behind() {
    WIDE_BEHIND.with(|b| b.set(true));
}

/// Slot in [`WIDE_POOL`] / [`wide_stats`] counting individual foreign jobs
/// executed directly by a [`wide`] caller while waiting on its own batch.
pub(super) const WIDE_FOREIGN_JOBS: usize = 6;

/// Since the last frame-rate line, of [`wide`] calls of more than one job:
/// - `0..=2`: submitting-side calls, total wall microseconds, microseconds
///   spent waiting for kept threads after the caller finished running jobs;
/// - `3..=5`: the same for [`wide_behind`] calls (flight-landing thread);
/// - `6` ([`WIDE_FOREIGN_JOBS`]): individual jobs (not stolen chunks or
///   batches) from another [`wide`] call run directly by a caller while its
///   own batch still had remaining work.
pub(super) static WIDE_POOL: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Takes and resets [`WIDE_POOL`], preserving the 7-slot layout for callers:
/// - `0..=2`: `submit_calls`, `submit_wall_us`, `submit_wait_us`
/// - `3..=5`: `behind_calls`, `behind_wall_us`, `behind_wait_us`
/// - `6` (`WIDE_FOREIGN_JOBS`): individual foreign jobs run on calling threads
///   across chunk-steals (not chunk claims or batches).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_stats() -> [u64; 7] {
    std::array::from_fn(|i| WIDE_POOL[i].swap(0, Ordering::Relaxed))
}

pub(super) fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        batches: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = std::thread::available_parallelism()
            .map_or(4, |n| n.get() / 4)
            .clamp(2, 6);
        for i in 0..n {
            let _ = std::thread::Builder::new()
                .name(format!("luna-wide-{i}"))
                .spawn(move || {
                    crate::host::frame_thread();
                    let workers = WORKERS.get().expect("made above");
                    loop {
                        let batch = {
                            let mut batches = workers.batches.lock_or_poison();
                            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                            loop {
                                if let Some(batch) = next_batch(&mut batches) {
                                    break batch;
                                }
                                batches = workers
                                    .more
                                    .wait(batches)
                                    .unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let _ = run_batch(&batch, None);
                        }));
                    }
                });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. If any job panics, all remaining jobs still run to
/// completion before the first panic is resumed on the calling thread.
pub(super) fn wide(jobs: Vec<Job>) {
    let _zone = luna_tracy::zone!("refreshes spread over threads");
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let id = CALLS.fetch_add(1, Ordering::Relaxed);
    let behind = WIDE_BEHIND.with(|b| b.get());
    let started = std::time::Instant::now();
    let workers = workers();
    let total = jobs.len();
    let slots = jobs
        .into_iter()
        .map(|j| std::cell::UnsafeCell::new(Some(j)))
        .collect();
    let batch = Arc::new(WideBatch {
        id,
        next: AtomicUsize::new(0),
        remaining: AtomicUsize::new(total),
        slots,
        done: (Mutex::new(false), std::sync::Condvar::new()),
        panic: Mutex::new(None),
    });
    {
        let mut batches = workers.batches.lock_or_poison();
        batches.push_back(batch.clone());
    }
    workers.more.notify_all();
    while batch.remaining.load(Ordering::Acquire) > 0 {
        let Some(target) = next_batch(&mut workers.batches.lock_or_poison()) else {
            break;
        };
        let foreign = target.id != id;
        let stop = foreign.then_some(&batch.remaining);
        let ran_jobs = run_batch(&target, stop);
        if foreign && ran_jobs > 0 {
            // Count individual jobs executed from the foreign batch (not chunk claims).
            WIDE_POOL[WIDE_FOREIGN_JOBS].fetch_add(ran_jobs as u64, Ordering::Relaxed);
        }
    }
    let ran = started.elapsed();
    if batch.remaining.load(Ordering::Acquire) > 0 {
        let mut done = batch.done.0.lock_or_poison();
        while !*done {
            let left = batch.remaining.load(Ordering::Relaxed);
            let _noted = crate::stall::doing(crate::stall::Doing::WideWait, left as u64);
            done = batch.done.1.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
    let at = if behind { 3 } else { 0 };
    WIDE_POOL[at].fetch_add(1, Ordering::Relaxed);
    WIDE_POOL[at + 1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    WIDE_POOL[at + 2].fetch_add(
        started.elapsed().saturating_sub(ran).as_micros() as u64,
        Ordering::Relaxed,
    );
    if let Some(panic) = batch.panic.lock_or_poison().take() {
        std::panic::resume_unwind(panic);
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
pub(super) const WIDE_JOB: usize = 1 << 18;

/// The snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
pub(super) static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
pub(super) static HAS_SNAPS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// Reusable snapshot buffer swapped with [`SNAPS`] on the submitting thread
    /// so [`take_snapshots`] retains capacity across submissions without
    /// re-entrancy hazards.
    static SNAP_SCRATCH: std::cell::RefCell<Vec<(usize, usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs snapshot copies inline on the submitting thread when total volume fits
/// inside one [`WIDE_JOB`] (256 KiB, L2/L3-cache hot) to avoid per-submission
/// `Vec<Job>` / `Box` / `Arc<WideBatch>` / condvar overhead, falling back to
/// [`wide`] for larger batches. Returns the cleared vector for capacity reuse
/// when executed inline.
pub(super) fn run_snapshots(mut snaps: Vec<(usize, usize, usize)>) -> Vec<(usize, usize, usize)> {
    let total_bytes: usize = snaps
        .iter()
        .fold(0usize, |acc, &(_, _, len)| acc.saturating_add(len));
    if total_bytes <= WIDE_JOB {
        for &(src, dst, len) in &snaps {
            // SAFETY: caller's ranges: a host copy's mapping and its snapshot,
            // which do not overlap.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
        snaps.clear();
        return snaps;
    }
    wide(copy_jobs(snaps));
    Vec::new()
}

/// When a submission's refreshes are done and before its lists go to the
/// card: takes the snapshots [`Shadow::writing`] noted.
pub(crate) fn take_snapshots() {
    if !HAS_SNAPS.load(Ordering::Acquire) {
        return;
    }
    let _zone = luna_tracy::zone!("snapshots of ranges shaders may write");
    let snaps = SNAP_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.clear();
        let mut guard = SNAPS.lock_or_poison();
        HAS_SNAPS.store(false, Ordering::Release);
        std::mem::swap(&mut *guard, &mut *scratch);
        std::mem::take(&mut *scratch)
    });
    if snaps.is_empty() {
        return;
    }
    RACE[6].fetch_add(snaps.len() as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), 9);
    #[cfg(feature = "diagnostics")]
    SNAP_STATS[8].fetch_add(1, Ordering::Relaxed);
    let kept = run_snapshots(snaps);
    if kept.capacity() > 0 && kept.capacity() <= 16_384 {
        SNAP_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if scratch.capacity() == 0 {
                *scratch = kept;
            }
        });
    }
}

/// Diagnostics, since the last frame-rate line: refreshes around declared
/// ranges ([`Shadow::update`]) and the gaps they refreshed.
#[cfg(feature = "diagnostics")]
pub(super) static GAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`GAPS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn gaps_stats() -> [u64; 2] {
    std::array::from_fn(|i| GAPS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics, since the last frame-rate line, of [`Shadow::writing`]:
/// calls (0), declared ranges they found in the copy (1), microseconds
/// waiting for the lock of `pending` (2), of the flights' counts (3), of
/// `before` (4), (5 unused); snapshot buffers made (6) and
/// the microseconds that took (7); [`take_snapshots`] calls (8) and their
/// microseconds (9); bytes noted for snapshots (10); flights' counted
/// ranges the calls found (11); calls that found the snapshot's memory
/// without `before`'s lock (12).
#[cfg(feature = "diagnostics")]
pub(super) static SNAP_STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// [`SNAP_STATS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn snap_stats() -> [u64; 13] {
    std::array::from_fn(|i| SNAP_STATS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics: adds the microseconds since its start to [`SNAP_STATS`]'s
/// slot when dropped.
#[cfg(feature = "diagnostics")]
pub(super) struct Timed(std::time::Instant, usize);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        SNAP_STATS[self.1].fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// `m` locked; with diagnostics, the time spent waiting for it (only when
/// it was held) counted in [`SNAP_STATS`]'s slot `slot`.
pub(super) fn locked<T>(m: &Mutex<T>, slot: usize) -> std::sync::MutexGuard<'_, T> {
    match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            #[cfg(feature = "diagnostics")]
            let waiting = std::time::Instant::now();
            let g = m.lock_or_poison();
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[slot].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(not(feature = "diagnostics"))]
            let _ = slot;
            g
        }
    }
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
pub(super) fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// For each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let _zone = luna_tracy::zone!("what shaders wrote: find changed pieces");
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            if shadow.mapped {
                mapped_read(1, to.saturating_sub(from));
            }
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock_or_poison().as_ref() {
                Some(before) => (
                    shadow.data as usize,
                    before.as_ptr() as usize,
                    shadow.start as usize,
                    from,
                    to,
                ),
                None => {
                    if from < to {
                        let id = shadow.id;
                        race(4, || {
                            format!(
                                "copy {id}: compare of {address:#x}..{end:#x} found no snapshot"
                            )
                        });
                    }
                    (0, 0, 0, 0, 0)
                }
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
pub(super) fn find_pieces(
    scans: Vec<(usize, usize, usize, usize, usize)>,
) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock_or_poison().extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock_or_poison());
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

#[cfg(test)]
mod snapshot_fastpath_tests {
    use super::*;

    #[test]
    fn run_snapshots_matches_inline_and_wide_paths_bit_exact() {
        // Small batch (<= WIDE_JOB): executes inline and returns cleared capacity for reuse.
        let src_a: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        let src_b: Vec<u8> = (17u8..=255).cycle().take(8192).collect();
        let mut dst_a = vec![0u8; src_a.len()];
        let mut dst_b = vec![0u8; src_b.len()];
        let kept = run_snapshots(vec![
            (
                src_a.as_ptr() as usize,
                dst_a.as_mut_ptr() as usize,
                src_a.len(),
            ),
            (
                src_b.as_ptr() as usize,
                dst_b.as_mut_ptr() as usize,
                src_b.len(),
            ),
        ]);
        assert_eq!(dst_a, src_a);
        assert_eq!(dst_b, src_b);
        assert!(kept.is_empty());
        assert!(kept.capacity() >= 2);

        // Large batch (> WIDE_JOB): fans out through `wide(copy_jobs(...))`.
        let big_len = WIDE_JOB + 65_536;
        let big_src: Vec<u8> = (0..big_len)
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        let mut big_dst = vec![0u8; big_len];
        let _ = run_snapshots(vec![(
            big_src.as_ptr() as usize,
            big_dst.as_mut_ptr() as usize,
            big_len,
        )]);
        assert_eq!(big_dst, big_src);
    }
}
