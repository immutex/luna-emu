use super::check::*;
use super::drawn::*;
use super::held::*;
use super::hosted::*;
use super::lookup::*;
use super::queue::*;
use super::reporting::*;
use super::shapes::*;
use super::*;

/// A texture the title placed, by its start address.
pub(super) struct Entry {
    pub(super) key: [u32; 14],
    /// The first level its last event showed.
    pub(super) first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) kind: usize,
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    pub(super) chain: [u64; crate::writers::DEPTH],
}

#[derive(Default)]
pub(super) struct Registry {
    pub(super) entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    pub(super) by_handle: BTreeMap<u64, Shown>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    pub(super) written: BTreeMap<u64, u64>,
    pub(super) by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Live streamed mip handles awaiting their first publication.
    pub(super) mip_creations: BTreeSet<u64>,
    /// The one slot index: a title slot whose mirror found no texture for
    /// a creating handle, by slot to its handle. A slot waited under a new
    /// handle overwrites its entry here and is that handle's from then on.
    pub(super) creation_slots: BTreeMap<u64, u64>,
    /// [`creation_slots`] by handle, so taking one handle's slots is
    /// `remove(handle)` instead of a full-map retain scan per handle.
    pub(super) creation_by_handle: BTreeMap<u64, BTreeSet<u64>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    pub(super) lingering: BTreeMap<u64, Shown>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handle_sent`]).
    pub(super) waiting: BTreeMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) cursor: u64,
}

impl Registry {
    /// The title slot at `handle` is made from `view` of the texture
    /// `found` has, or (none) shows no texture of the registry.
    pub(super) fn show(&mut self, handle: u64, view: &View, found: &Found) {
        self.forget_slot(handle);
        let (Ok((hosted, _)), View::Placed(_, resource, desc)) = (&found.texture, view) else {
            return;
        };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        // The entry's texture, cloned for the slot's two notes of it.
        let shown_hosted = hosted.clone();
        self.by_handle.insert(
            handle,
            Shown {
                address: at,
                key: crate::resource::placed_desc_key(resource),
                view: words,
                hosted: shown_hosted,
            },
        );
        self.by_address
            .entry(at)
            .or_default()
            .push((handle, hosted.clone()));
    }

    pub(super) fn forget_slot(&mut self, handle: u64) {
        self.forget_creation_slot(handle);
        self.forget_shown(handle);
    }

    pub(super) fn forget_shown(&mut self, handle: u64) {
        self.lingering.remove(&handle);
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else {
            return;
        };
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    /// Drops `slot` from its handle's set in [`creation_by_handle`].
    fn unindex_creation_slot(&mut self, handle: u64, slot: u64) {
        if let Some(slots) = self.creation_by_handle.get_mut(&handle) {
            slots.remove(&slot);
            if slots.is_empty() {
                self.creation_by_handle.remove(&handle);
            }
        }
    }

    pub(super) fn forget_creation_slot(&mut self, slot: u64) {
        if let Some(handle) = self.creation_slots.remove(&slot) {
            self.unindex_creation_slot(handle, slot);
        }
    }

    pub(super) fn wait_for_mip(&mut self, handle: u64, slot: u64) {
        if self.mip_creations.contains(&handle) {
            if let Some(old) = self.creation_slots.insert(slot, handle)
                && old != handle
            {
                self.unindex_creation_slot(old, slot);
            }
            self.creation_by_handle
                .entry(handle)
                .or_default()
                .insert(slot);
        }
    }

    pub(super) fn take_creation_slots(&mut self, handle: u64) -> BTreeSet<u64> {
        self.mip_creations.remove(&handle);
        let slots = self.creation_by_handle.remove(&handle).unwrap_or_default();
        for slot in &slots {
            self.creation_slots.remove(slot);
        }
        slots
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    pub(super) fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    pub(super) fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
        }
        self.remove_waiting(address);
    }

    pub(super) fn remove_waiting(&mut self, address: u64) {
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`.
    pub(super) fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .entries
            .range(..start)
            .next_back()
            .filter(|(a, e)| e.shape.meets(**a, start, end))
            .map(|(a, _)| *a);
        before
            .into_iter()
            .chain(self.entries.range(start..end).map(|(a, _)| *a))
            .collect()
    }
}

pub(super) static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

pub(super) fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = REGISTRY.lock_or_poison();
    f(g.get_or_insert_with(Registry::default))
}

/// An upload waiting for a drain.
pub(super) struct Pending {
    pub(super) late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
pub(super) struct Late {
    pub(super) hosted: Arc<Hosted>,
    pub(super) shape: Arc<Shape>,
    pub(super) address: u64,
    pub(super) state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read the texture thread is in).
    pub(super) settled: std::sync::Condvar,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

pub(super) enum Bytes {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (the buffer, offset, and staging arena index if not
    /// an own buffer; none: they could not be detiled, no copy), with the
    /// bytes counted against [`BOUND`].
    Read(Option<(ID3D12Resource, u64, Option<usize>)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    pub(super) fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late {
            hosted,
            shape,
            address,
            state: Mutex::new(Bytes::Waiting),
            settled: std::sync::Condvar::new(),
        })
    }

    pub(super) fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock_or_poison()
    }
}

/// Whether an upload's bytes were dropped: its memory was released while
/// it waited or was being read ([`release`] marks it before the memory
/// goes). Pure over the state, so the truth table is testable without a
/// read in flight.
pub(super) fn dropped(state: &Bytes) -> bool {
    matches!(state, Bytes::Dropped)
}

/// Gives a cut piece back before its read is published ([`read_late`]'s two
/// released-under-the-read ends): the arena is cancelled, `counted` bytes
/// come off the queue's total (none by the drain), and the read is counted
/// released. The published end keeps its own bookkeeping.
pub(super) fn cancel_counted(arena: Option<usize>, counted: u64) {
    cancel_upload(arena);
    if counted > 0 {
        with_queue(|q| q.bytes = q.bytes.saturating_sub(counted));
    }
    add(READ_RELEASED, 1);
}

/// Reads and detiles `late`'s bytes unless that is done, being done by the
/// other reader (a drain then waits for it) or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
pub(super) fn read_late(late: &Late, by_drain: bool) {
    {
        let mut state = late.state();
        while by_drain && matches!(*state, Bytes::Reading) {
            state = late.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if !matches!(*state, Bytes::Waiting) {
            return;
        }
        *state = Bytes::Reading;
    }
    let _zone = luna_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload and goes on.
    let settle = |to: Bytes| {
        let mut state = late.state();
        let kept = matches!(*state, Bytes::Reading);
        if kept {
            *state = to;
        }
        drop(state);
        late.settled.notify_all();
        kept
    };
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late
        .hosted
        .texture(if by_drain {
            Maker::Drain
        } else {
            Maker::Thread
        })
        .is_none()
    {
        if settle(Bytes::Read(None, 0)) {
            add(REFUSED, 1);
            let gone = with_registry(|r| {
                let its = r
                    .entries
                    .get(&late.address)
                    .is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    r.unplace(late.address);
                }
                its
            });
            if gone {
                told(late.address);
            }
        } else {
            // Released under the read: counted here as at the settle below.
            add(READ_RELEASED, 1);
        }
        return;
    }
    // Released while the texture was made: nothing was cut yet, and the
    // settle that would publish the read must not be reached.
    if dropped(&late.state()) {
        add(READ_RELEASED, 1);
        return;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            |q| by_drain || q.bytes == 0 || q.bytes + f.total <= BOUND,
            |q, cut| {
                if !by_drain {
                    q.bytes += f.total;
                }
                cut
            },
        )
    });
    let (Some(f), Some((buffer, offset, at, arena))) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        settle(if by_drain {
            Bytes::Read(None, 0)
        } else {
            Bytes::Waiting
        });
        return;
    };
    // Released while the upload memory was cut: give the piece and its
    // counted bytes back, and do not reach the settle that publishes a read.
    if dropped(&late.state()) {
        cancel_counted(arena, if by_drain { 0 } else { f.total });
        return;
    }
    let mut hash = None;
    let reader = if by_drain {
        Reader::Drain
    } else {
        Reader::Thread
    };
    let (detiled, _missing) = with_runs(
        late.address,
        late.shape.size,
        &late.shape.runs,
        reader,
        |tiled| {
            if check_on() {
                hash = Some(hash_runs(tiled, &late.shape.runs));
            }
            crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
        },
    );
    let counted = if by_drain { 0 } else { f.total };
    if !settle(Bytes::Read(
        detiled.then_some((buffer, offset, arena)),
        counted,
    )) {
        // Released while it was read: the bytes may be anything. Their
        // counted bytes (none by the drain) come off the queue's total, as
        // a release of a read upload does.
        cancel_counted(arena, counted);
        return;
    }
    #[cfg(feature = "diagnostics")]
    add(
        if by_drain { DRAIN_READ_US } else { LATE_US },
        began.elapsed().as_micros() as u64,
    );
    if !detiled {
        cancel_upload(arena);
        add(NOT_DETILED, 1);
        return;
    }
    add(
        if by_drain {
            BYTES_AT_DRAIN
        } else {
            BYTES_AT_EVENT
        },
        f.total,
    );
    if by_drain {
        add(DEFERRED, 1);
    }
    let before = late
        .hosted
        .read_for_copy(late.address, &late.shape, _missing);
    if filled_on() {
        filled_read(late, before);
    }
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(
                        r,
                        (late.address, serial),
                        &late.shape,
                        _missing,
                        by_drain,
                        crate::frame::current(),
                    );
                }
            }
        });
    }
}

/// `LARP_FILLED_LEVELS` (off by default; `1`, `on` or `true` turns it on):
/// a placed texture whose read found pages of its finer levels not there
/// (zeros, black) is shown from the first level whose bytes were all there
/// ([`find`], [`shown_from`]); its slots are made again when that level
/// changes ([`filled_read`]), and its memory is looked at again every
/// [`WATCH_FRAMES`] frames until all its levels are there, read again once
/// more of them are ([`filled_watch`]).
/// Whether `LARP_FILLED_LEVELS`'s value turns it on: `1`, `on` or `true`.
pub(super) fn filled_asked(value: &str) -> bool {
    let v = value.trim();
    v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
}

pub(super) fn filled_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = luna_core::config::env_var("FILLED_LEVELS").is_some_and(|v| filled_asked(&v));
        tracing::info!(
            on,
            "textures: views start at the first level whose bytes are there (LARP_FILLED_LEVELS)"
        );
        on
    })
}

/// The first title level a view of an entry shows: `held`, or with
/// [`filled_on`] the first level whose bytes were there at its last read
/// (`present`) where that is a later level below `end` (the host
/// texture's last level + 1, in title levels).
pub(super) fn shown_from(held: u32, present: u32, end: u32) -> u32 {
    if filled_on() {
        shown_from_levels(held, present, end)
    } else {
        held
    }
}

pub(super) fn shown_from_levels(held: u32, present: u32, end: u32) -> u32 {
    if present > held && present < end {
        present
    } else {
        held
    }
}

/// Frames between looks at the memory of textures that lack levels.
const WATCH_FRAMES: u64 = 8;
/// Textures looked at in one pass, at most.
const WATCH_MOST: usize = 256;

/// The starts of the entries whose last read lacked levels ([`filled_watch`]).
static LACKING: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
/// Since the start: reads that lacked levels, slots made again for a change
/// of the first level with bytes, reads again for levels come since.
static FILLED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn lacking() -> std::sync::MutexGuard<'static, BTreeSet<u64>> {
    LACKING.lock_or_poison()
}

/// After `late`'s read ([`read_late`]), whose texture noted `before` as its
/// first level with bytes at the read before: one that lacks levels is
/// watched, and if the level its views start at changed, the slots showing
/// it are made again at the drain that sends this copy (the view's kept
/// copies end, `crate::descriptor::stage::left`).
fn filled_read(late: &Late, before: u32) {
    let (held, end) = (late.shape.held, late.shape.base + late.shape.levels);
    let now = late.hosted.present.load(Relaxed);
    if now != held {
        lacking().insert(late.address);
        let n = FILLED[0].fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                reads = n,
                remade = FILLED[1].load(Relaxed),
                read_again = FILLED[2].load(Relaxed),
                address = format_args!("{:#x}", late.address),
                held,
                first_with_bytes = now,
                "textures: a read found levels without bytes; its views start at the first level with bytes (LARP_FILLED_LEVELS; said at powers of two)"
            );
        }
    }
    if shown_from_levels(held, before, end) == shown_from_levels(held, now, end) {
        return;
    }
    let slots = super::linger::slots_showing(late.address);
    crate::descriptor::stage::left(late.address, late.address + 1);
    FILLED[1].fetch_add(slots.len() as u64, Relaxed);
    with_queue(|q| q.remakes.extend(slots));
}

/// One rotating window of at most `most` addresses of `lacking`: those
/// after `cursor` first (in order), then those at or before it, so a pass
/// starts where the last stopped instead of starving all past the first
/// window. The two ranges are taken bounded — as many as the window still
/// has room for from the first, then the rest from the second — which is
/// the concatenation of both ranges truncated to `most`, as collecting
/// both whole and truncating gave.
pub(super) fn window(
    lacking: &std::collections::BTreeSet<u64>,
    cursor: u64,
    most: usize,
) -> Vec<u64> {
    let mut v: Vec<u64> = lacking
        .range((
            std::ops::Bound::Excluded(cursor),
            std::ops::Bound::Unbounded,
        ))
        .take(most)
        .copied()
        .collect();
    if v.len() < most {
        v.extend(
            lacking
                .range((
                    std::ops::Bound::Unbounded,
                    std::ops::Bound::Included(cursor),
                ))
                .take(most - v.len())
                .copied(),
        );
    }
    v
}

/// Every [`WATCH_FRAMES`] frames (at a drain): the entries whose last read
/// lacked levels are looked at again, and one with more levels there now
/// is read again, as an event of the same view would ([`placed`]).
pub(super) fn filled_watch() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Relaxed);
    if frame < last + WATCH_FRAMES
        || LAST
            .compare_exchange(last, frame, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    // Rotating window over the lacking set: starting every pass at the
    // lowest address would starve everything past the first WATCH_MOST
    // while the head of the set pends (never read, or a read queued).
    static CURSOR: AtomicU64 = AtomicU64::new(0);
    let cursor = CURSOR.load(Relaxed);
    let addresses: Vec<u64> = {
        let lacking = lacking();
        window(&lacking, cursor, WATCH_MOST)
    };
    if let Some(last) = addresses.last() {
        CURSOR.store(*last, Relaxed);
    }
    let mut done = Vec::new();
    for address in addresses {
        let Some((shape, hosted)) = with_registry(|r| {
            r.entries
                .get(&address)
                .map(|e| (e.shape.clone(), e.hosted.clone()))
        }) else {
            done.push(address);
            continue;
        };
        let present = hosted.present.load(Relaxed);
        if present == shape.held {
            done.push(address);
            continue;
        }
        // (Not read yet, or a read queued: that read notes the levels.)
        if present == NEVER_READ || hosted.queued.load(Relaxed) > 0 {
            continue;
        }
        if complete_from(address, &shape) >= present {
            continue;
        }
        let _one = EVENT.lock_or_poison();
        with_registry(|r| {
            if !r
                .entries
                .get(&address)
                .is_some_and(|e| Arc::ptr_eq(&e.hosted, &hosted))
            {
                return;
            }
            FILLED[2].fetch_add(1, Relaxed);
            hosted.queued.fetch_add(1, Relaxed);
            let late = Late::new(hosted.clone(), shape.clone(), address);
            with_queue(|q| {
                q.uploads.push(Pending {
                    late: late.clone(),
                    frame,
                })
            });
            send_late(&late);
        });
    }
    if !done.is_empty() {
        let mut l = lacking();
        for address in done {
            l.remove(&address);
        }
    }
}

/// Hands `late` to the background texture worker pool, started at the first
/// upload. Without any worker thread the drain reads it synchronously.
pub(super) fn send_late(late: &Arc<Late>) {
    struct Pool {
        queue: Mutex<std::collections::VecDeque<Arc<Late>>>,
        ready: std::sync::Condvar,
    }
    static POOL: OnceLock<Option<Arc<Pool>>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 4));
        let pool = Arc::new(Pool {
            queue: Mutex::new(std::collections::VecDeque::new()),
            ready: std::sync::Condvar::new(),
        });
        let mut spawned = 0usize;
        for i in 0..workers {
            let shared = Arc::clone(&pool);
            let work = move || {
                crate::host::frame_thread();
                loop {
                    let late = {
                        let mut q = shared.queue.lock_or_poison();
                        while q.is_empty() {
                            q = shared.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front().expect("non-empty texture queue")
                    };
                    read_late(&late, false);
                }
            };
            match std::thread::Builder::new()
                .name(format!("luna-textures-{i}"))
                .spawn(work)
            {
                Ok(_) => spawned += 1,
                Err(e) => {
                    tracing::warn!(
                        worker = i,
                        "texture events: failed to spawn texture worker: {e}"
                    );
                }
            }
        }
        if spawned > 0 {
            Some(pool)
        } else {
            tracing::warn!(
                "texture events: no texture worker threads, the drains read the textures' bytes"
            );
            None
        }
    });
    if let Some(pool) = pool {
        pool.queue.lock_or_poison().push_back(late.clone());
        pool.ready.notify_one();
    }
}

#[cfg(test)]
mod filled_tests {
    use super::{Bytes, dropped, filled_asked, shown_from_levels, window};
    use std::collections::BTreeSet;

    fn lacking_of(values: &[u64]) -> BTreeSet<u64> {
        values.iter().copied().collect()
    }

    #[test]
    fn window_rotates_from_the_cursor_and_wraps() {
        let lacking = lacking_of(&[10, 20, 30, 40, 50]);
        // Cursor below all: from the smallest; above all: wraps to the smallest.
        assert_eq!(window(&lacking, 0, 256), vec![10, 20, 30, 40, 50]);
        assert_eq!(window(&lacking, 99, 256), vec![10, 20, 30, 40, 50]);
        // Cursor at an element: it is not in the after part, and wraps last.
        assert_eq!(window(&lacking, 20, 256), vec![30, 40, 50, 10, 20]);
        // Cursor between elements: the wrap starts at the smallest.
        assert_eq!(window(&lacking, 25, 256), vec![30, 40, 50, 10, 20]);
        assert_eq!(window(&lacking, 50, 256), vec![10, 20, 30, 40, 50]);
    }

    #[test]
    fn window_truncates_rotated_and_needs_no_wrap_when_full() {
        let lacking = lacking_of(&[10, 20, 30, 40, 50]);
        assert_eq!(window(&lacking, 20, 2), vec![30, 40]);
        assert_eq!(window(&lacking, 20, 4), vec![30, 40, 50, 10]);
        assert_eq!(window(&lacking, 20, 0), Vec::<u64>::new());
        assert_eq!(window(&BTreeSet::new(), 20, 256), Vec::<u64>::new());
        // Successive windows from each last element cover the set in order.
        let mut covered = Vec::new();
        let mut cursor = 0;
        loop {
            let w = window(&lacking, cursor, 2);
            if w.is_empty() || covered.len() >= lacking.len() {
                break;
            }
            cursor = *w.last().expect("a window's last");
            covered.extend(w);
        }
        // The first five rotated addresses are the set in order; the window
        // after them wraps to the smallest again.
        assert_eq!(covered[..5], [10, 20, 30, 40, 50]);
        assert_eq!(covered[5], 10);
    }

    #[test]
    fn filled_switch_accepts_only_its_on_values() {
        for on in ["1", "on", "ON", "true", "True", " on "] {
            assert!(filled_asked(on), "{on:?}");
        }
        for off in ["0", "off", "false", "", "2", "yes"] {
            assert!(!filled_asked(off), "{off:?}");
        }
    }

    #[test]
    fn dropped_only_after_a_release() {
        assert!(!dropped(&Bytes::Waiting));
        assert!(!dropped(&Bytes::Reading));
        assert!(!dropped(&Bytes::Read(None, 0)));
        assert!(!dropped(&Bytes::Read(None, 512)));
        assert!(dropped(&Bytes::Dropped));
    }

    #[test]
    fn shown_from_levels_uses_first_level_with_bytes_only_inside() {
        assert_eq!(shown_from_levels(0, 0, 4), 0);
        assert_eq!(shown_from_levels(0, 2, 4), 2);
        assert_eq!(shown_from_levels(1, 3, 4), 3);
        // Not later than the held level, or at/past the last level: held stands.
        assert_eq!(shown_from_levels(2, 1, 4), 2);
        assert_eq!(shown_from_levels(0, 4, 4), 0);
        assert_eq!(shown_from_levels(0, 9, 4), 0);
    }
}
