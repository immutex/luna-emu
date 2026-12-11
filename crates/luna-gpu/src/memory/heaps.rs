//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and buffer objects'
//! uploaded copies, whose every byte of the object goes up before their
//! first use (`crate::shadow`'s `Shadow::uploaded_copy`). Other host copies
//! of title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it (the tightest piece inside it, [`tightest_piece`]), so that
//! pieces gather in few heaps and the others empty. A heap with every
//! piece free is released, but for the spares of its kind kept empty for
//! the next buffers ([`spares`]: one, upload heaps
//! `LARP_UPLOAD_HEAP_SPARES`): made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. Extra
//! empty system-memory heaps sit out a 60 s grace first ([`PC_EMPTY_HOLD`],
//! [`trim_idle`]); empty card heaps go at once, and [`trim_empty_card`]
//! releases spare card heaps while the card is over its target. So
//! memory the reserved buffers give back is the system/card's again, but
//! for the spares. A heap's number stays its own while it lives (pieces
//! name it); a released one's number is taken by the next heap made.
//! Releasing is safe once every piece is free: a buffer's piece is given
//! back when the host destroys the buffer, and a [`Tiles`] only once no
//! tile is mapped to it and no submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held (serialized
//! per kind by `MAKE_LOCK`, re-checked on reacquiring `POOLS`); the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use luna_core::LockOrPoison as _;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's default size, low-VRAM card-heap size, and the largest buffer cut
/// from one (larger ones are committed, as before).
const HEAP: u64 = 128 << 20;
const LOW_VRAM_CARD_HEAP: u64 = 64 << 20;
const MOST: u64 = 32 << 20;

#[inline]
const fn heap_size_for(kind: Kind, physical: u64) -> u64 {
    match kind {
        Kind::Card if physical > 0 && physical < (10 << 30) => LOW_VRAM_CARD_HEAP,
        Kind::ReadBack | Kind::Shared => MOST,
        _ => HEAP,
    }
}

fn card_physical_vram() -> u64 {
    static PHYSICAL: AtomicU64 = AtomicU64::new(0);
    let known = PHYSICAL.load(Ordering::Relaxed);
    if known != 0 {
        return known;
    }
    let bytes = crate::host::host_if_initialized().map_or(0, |h| h.adapter_memory());
    if bytes != 0 {
        PHYSICAL.store(bytes, Ordering::Relaxed);
    }
    bytes
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Grace period before releasing an extra empty system-memory heap
/// (`Upload`, `ReadBack`, `Shared`): upstream #5695-cluster commit
/// `929487d8` (`PC_EMPTY_HOLD`). Stops bursty streaming frames from
/// rapidly creating and destroying heaps (and triggering OS page-zeroing
/// stutters), while [`trim_idle`] still returns truly idle heaps.
/// `Kind::Card` (VRAM) keeps immediate release.
const PC_EMPTY_HOLD: std::time::Duration = std::time::Duration::from_secs(60);

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card {
            crate::hostmem::Place::Card
        } else {
            crate::hostmem::Place::Pc
        }
    }
}

struct Heap {
    heap: ID3D12Heap,
    size: u64,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// When this heap last became completely empty, if it is empty now.
    empty_since: Option<std::time::Instant>,
}

#[inline]
const fn heap_is_empty(free_bytes: u64, size: u64) -> bool {
    free_bytes == size
}

impl Heap {
    fn empty(&self) -> bool {
        heap_is_empty(self.free_bytes, self.size)
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool {
        heaps: Vec::new(),
        refused: false,
    },
    Pool {
        heaps: Vec::new(),
        refused: false,
    },
    Pool {
        heaps: Vec::new(),
        refused: false,
    },
    Pool {
        heaps: Vec::new(),
        refused: false,
    },
]);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock_or_poison()
}

/// Serializes slow-path `CreateHeap` per heap kind (upstream `929487d8`):
/// concurrent callers that miss the fast path wait on their kind's lock
/// and re-check for room (another take may have installed a heap
/// meanwhile) instead of stampeding into duplicate heap creations.
/// Lock ordering is strictly `MAKE_LOCK` -> `POOLS`; `POOLS` is never
/// held across `CreateHeap`, so [`put_back`] and fast-path [`take`]
/// stay unblocked.
static MAKE_LOCK: [Mutex<()>; 4] = [const { Mutex::new(()) }; 4];

/// The tightest free piece of `len` bytes or more: the smallest such
/// piece (ties: the lowest offset, `BTreeMap` order), leaving larger
/// pieces whole for larger buffers. Upstream's best-fit piece choice
/// within the chosen heap (task 4d).
fn tightest_piece(free: &BTreeMap<u64, u64>, len: u64) -> Option<(u64, u64)> {
    free.iter()
        .filter(|entry| *entry.1 >= len)
        .min_by_key(|entry| (*entry.1, *entry.0))
        .map(|entry| (*entry.0, *entry.1))
}

/// Takes a piece of `len` from the fullest heap that has a tightest
/// piece that long (`pool` already locked).
fn try_take_locked(pool: &mut Pool, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let fullest = pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (at, n) = tightest_piece(&h.free, len)?;
            Some((h.free_bytes, i, at, n))
        })
        .min_by_key(|&(free, ..)| free);
    let (_, i, at, n) = fullest?;
    let h = pool.heaps[i].as_mut()?;
    h.free.remove(&at);
    if n > len {
        h.free.insert(at + len, n - len);
    }
    h.free_bytes -= len;
    h.empty_since = None;
    Some((h.heap.clone(), i, at))
}

/// Empty heaps of a kind kept for the next buffers, others released: one,
/// but for upload heaps `LARP_UPLOAD_HEAP_SPARES` (1-16; unset: 1;
/// upstream `e9e5ec9d`). The texture uploads of a streaming burst take
/// arenas from upload heaps; with one spare, the heaps a burst made were
/// released as the card read them and made again at the next burst, each
/// make (the driver zeroing the heap) on a storage worker the title
/// waited on. Promote/remove plan: documented with the variable in
/// `docs/environment-variables.md` (`LARP_UPLOAD_HEAP_SPARES` row).
fn spares(kind: usize) -> usize {
    if kind != Kind::Upload as usize {
        return 1;
    }
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = parse_spares(luna_core::config::env_var("UPLOAD_HEAP_SPARES").as_deref());
        if n != 1 {
            tracing::info!(
                spares = n,
                "heaps: empty upload heaps kept for the next buffers (LARP_UPLOAD_HEAP_SPARES)"
            );
        }
        n
    })
}

/// `LARP_UPLOAD_HEAP_SPARES`'s value: 1 to 16, 1 if unset or not a number.
fn parse_spares(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(1, |n| n.clamp(1, 16))
}

/// Indices of extra empty heaps (beyond `keep` spares) whose idle hold
/// has expired, oldest first. Pure; `empty` is `(heap index, when it
/// became empty)` per heap.
fn expired_extra_empty(
    empty: &[(usize, Option<std::time::Instant>)],
    now: std::time::Instant,
    hold: std::time::Duration,
    keep: usize,
) -> Vec<usize> {
    let mut empties: Vec<(usize, std::time::Instant)> = empty
        .iter()
        .filter_map(|&(i, t)| t.map(|since| (i, since)))
        .collect();
    if empties.len() <= keep {
        return Vec::new();
    }
    empties.sort_by_key(|&(_, since)| since);
    let max_release = empties.len() - keep;
    empties
        .into_iter()
        .take(max_release)
        .filter(|&(_, since)| now.saturating_duration_since(since) >= hold)
        .map(|(i, _)| i)
        .collect()
}

/// Empty-heap indices a trim releases at once (no hold): the oldest
/// beyond `keep` spares (`None` timestamps, never stamped, first).
/// Pure; used by [`trim_empty_card`].
#[allow(dead_code)] // until `trim_empty_card` is wired (its doc says where)
fn trim_candidates(empty: &[(usize, Option<std::time::Instant>)], keep: usize) -> Vec<usize> {
    if empty.len() <= keep {
        return Vec::new();
    }
    let mut empties: Vec<(usize, Option<std::time::Instant>)> = empty.to_vec();
    // `Option<Instant>` orders `None` before `Some(..)`: unstamped first.
    empties.sort_by_key(|&(_, since)| since);
    empties
        .into_iter()
        .take(empty.len() - keep)
        .map(|(i, _)| i)
        .collect()
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), the tightest such piece within it
/// ([`tightest_piece`]); a heap is made when none has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The slow
/// path is serialized per kind under [`MAKE_LOCK`] with a re-check of the
/// table (a take ahead may have installed the heap this one needs), then
/// the made heap is installed under `POOLS`, in a free number looked for
/// again (one may have been released meanwhile), with its first piece cut
/// from it. A heap is in `POOLS` only once installed, so nothing cuts from
/// it or releases it before. A heap that empties goes by the rule for empty
/// heaps, as any other.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(hit) = try_take_locked(pool, len) {
            return Some(hit);
        }
        if pool.refused {
            return None;
        }
    }
    // Slow path, one maker per kind at a time: re-check first, another
    // take may have made the heap while this one waited.
    let _making = MAKE_LOCK[kind as usize]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(hit) = try_take_locked(pool, len) {
            return Some(hit);
        }
        if pool.refused {
            return None;
        }
    }
    let physical = if kind == Kind::Card {
        card_physical_vram()
    } else {
        0
    };
    let heap_bytes = heap_size_for(kind, physical);
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Kind::Upload => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let making = std::time::Instant::now();
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    slow_heap_make(kind, heap_bytes, making.elapsed());
    let Some(heap) = made.ok().and(heap) else {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(
                kind = kind as usize,
                "no heap for placed buffers: buffers of this kind are committed from now on"
            );
        }
        return None;
    };
    crate::made::at("heap of placed buffers", heap_bytes);
    crate::hostmem::heap_of_pieces(kind.place(), heap_bytes);
    crate::residency::set_heap(
        device,
        &heap,
        if kind == Kind::Card {
            crate::residency::Priority::Critical
        } else {
            crate::residency::Priority::Low
        },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let mut free = BTreeMap::new();
    if heap_bytes > len {
        free.insert(len, heap_bytes - len);
    }
    let made = Heap {
        heap: heap.clone(),
        size: heap_bytes,
        free,
        free_bytes: heap_bytes - len,
        empty_since: None,
    };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    Some((heap, number, 0))
}

/// A heap make this long or longer is said ([`slow_heap_make`]; upstream
/// `e9e5ec9d`).
const SLOW_HEAP_MAKE: std::time::Duration = std::time::Duration::from_millis(20);

const fn slow_make_too(took: std::time::Duration) -> bool {
    took.as_millis() >= SLOW_HEAP_MAKE.as_millis()
}

/// Says a heap whose making took [`SLOW_HEAP_MAKE`] or more, at most one
/// line a quarter second: the driver zeroes and maps a heap, on the thread
/// that asked for a buffer (a storage worker the title waits on, for
/// texture upload memory).
fn slow_heap_make(kind: Kind, bytes: u64, took: std::time::Duration) {
    if !slow_make_too(took) {
        return;
    }
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now_ms = EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let last = LAST_MS.load(Ordering::Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < 250 {
        return;
    }
    if LAST_MS
        .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        tracing::info!(
            kind = kind as usize,
            ms = format_args!("{:.1}", took.as_secs_f64() * 1e3),
            mb = bytes >> 20,
            "heaps: making a heap of placed buffers took long"
        );
    }
}

/// Makes the spare upload heaps ([`spares`]) at the first upload buffer
/// (the title's loading), once (upstream `98c8a0e8`): each is taken whole
/// and given back at once, so they stay as the empty heaps kept. Without
/// it the first burst of streaming in play made them, a heap make of
/// 20-91 ms each on a storage worker the title waited on. Nothing with
/// one spare. (No background refill thread: upstream `a1ac0d43` is left
/// out per this lane's brief — prewarm only.)
fn prewarm_upload(device: &ID3D12Device) {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        let n = spares(Kind::Upload as usize);
        if n <= 1 {
            return;
        }
        let started = std::time::Instant::now();
        let taken: Vec<(usize, u64)> = (0..n)
            .filter_map(|_| take(device, Kind::Upload, HEAP).map(|(_, number, at)| (number, at)))
            .collect();
        let made = taken.len();
        for (number, at) in taken {
            put_back(Kind::Upload as usize, number, at, HEAP);
        }
        tracing::info!(
            heaps = made,
            mb = made as u64 * (HEAP >> 20),
            ms = format_args!("{:.1}", started.elapsed().as_secs_f64() * 1e3),
            "heaps: spare upload heaps made ahead (LARP_UPLOAD_HEAP_SPARES)"
        );
    });
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// `put_back`'s work on one pool (already locked): merge the piece, stamp
/// the heap empty-since, and take out the heaps to release (dropped by the
/// caller outside the lock). A `Card` heap left empty beyond its spares is
/// released at once; an extra empty system-memory heap only once it has
/// sat empty for [`PC_EMPTY_HOLD`] ([`expired_extra_empty`]).
fn put_back_locked(
    pool: &mut Pool,
    is_card: bool,
    keep: usize,
    heap: usize,
    mut at: u64,
    mut len: u64,
    now: std::time::Instant,
) -> Vec<Heap> {
    let Some(Some(h)) = pool.heaps.get_mut(heap) else {
        return Vec::new();
    };
    h.free_bytes += len;
    if let Some((&before, &n)) = h.free.range(..at).next_back()
        && before + n == at
    {
        h.free.remove(&before);
        at = before;
        len += n;
    }
    if let Some(&n) = h.free.get(&(at + len)) {
        h.free.remove(&(at + len));
        len += n;
    }
    h.free.insert(at, len);
    let became_empty = pool.heaps[heap].as_ref().is_some_and(Heap::empty);
    if became_empty && let Some(h) = pool.heaps[heap].as_mut() {
        h.empty_since.get_or_insert(now);
    }
    let empties: Vec<(usize, Option<std::time::Instant>)> = pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| {
            let h = slot.as_ref().filter(|h| h.empty())?;
            Some((i, h.empty_since))
        })
        .collect();
    if empties.len() <= keep {
        return Vec::new();
    }
    let drop_now: Vec<usize> = if is_card {
        // Immediate, as before: release this heap (only) once another
        // empty spare remains.
        if became_empty { vec![heap] } else { Vec::new() }
    } else {
        expired_extra_empty(&empties, now, PC_EMPTY_HOLD, keep)
    };
    let mut out = Vec::with_capacity(drop_now.len());
    for idx in drop_now {
        if let Some(h) = pool.heaps[idx].take() {
            out.push(h);
        }
    }
    out
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back"); extra empty system-memory heaps wait out
/// [`PC_EMPTY_HOLD`] first ([`trim_idle`] releases them at idle).
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let is_card = kind == Kind::Card as usize;
    let released = {
        let mut pools = pools();
        put_back_locked(
            &mut pools[kind],
            is_card,
            spares(kind),
            heap,
            at,
            len,
            std::time::Instant::now(),
        )
    };
    release_heaps(released, is_card);
}

/// Drops released heaps outside the lock, counted with `hostmem`.
fn release_heaps(released: Vec<Heap>, is_card: bool) {
    let place = if is_card {
        crate::hostmem::Place::Card
    } else {
        crate::hostmem::Place::Pc
    };
    for h in released {
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// Releases any extra empty system-memory heaps whose [`PC_EMPTY_HOLD`]
/// grace has expired (upstream `929487d8`'s `trim_idle`, wired there into
/// `host::sweep`). Skips immediately if `POOLS` is contended. The sweep
/// call site is outside this lane (`host/submit.rs`/`host/make.rs`'s
/// owner): add `crate::heaps::trim_idle();` there — until then expiry is
/// driven by [`put_back`] alone. Returns heaps released.
#[allow(dead_code)] // until the sweep call site lands (see doc)
pub(crate) fn trim_idle() -> usize {
    let released = {
        let Ok(mut pools) = POOLS.try_lock() else {
            return 0;
        };
        let now = std::time::Instant::now();
        let mut out = Vec::new();
        for (kind, pool) in pools.iter_mut().enumerate().skip(1) {
            let empties: Vec<(usize, Option<std::time::Instant>)> = pool
                .heaps
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let h = slot.as_ref().filter(|h| h.empty())?;
                    Some((i, h.empty_since))
                })
                .collect();
            for idx in expired_extra_empty(&empties, now, PC_EMPTY_HOLD, spares(kind)) {
                if let Some(h) = pool.heaps[idx].take() {
                    out.push(h);
                }
            }
        }
        out
    };
    let n = released.len();
    release_heaps(released, false);
    n
}

/// Over-target trim of spare empty `Card` heaps (task 4d): while the card
/// is over its target (`over_target`, the caller's `cardmem` word), empty
/// card heaps beyond the spare are released at once — VRAM held by an
/// empty heap is budget the streamer cannot use. The over-target call
/// site is outside this lane (`memory/cardmem.rs`'s owner, e.g. beside
/// its pressure look): call `crate::heaps::trim_empty_card(bool)` there.
/// Returns heaps released.
#[allow(dead_code)] // until the over-target call site lands (see doc)
pub(crate) fn trim_empty_card(over_target: bool) -> usize {
    if !over_target {
        return 0;
    }
    let released = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Card as usize];
        let empties: Vec<(usize, Option<std::time::Instant>)> = pool
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                let h = slot.as_ref().filter(|h| h.empty())?;
                Some((i, h.empty_since))
            })
            .collect();
        let mut out = Vec::new();
        for idx in trim_candidates(&empties, spares(Kind::Card as usize)) {
            if let Some(h) = pool.heaps[idx].take() {
                out.push(h);
            }
        }
        out
    };
    let n = released.len();
    release_heaps(released, true);
    n
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods {
    query: Piece::query,
    add_ref: Piece::add_ref,
    release: Piece::release,
};

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(
        this: *mut c_void,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }
            .refs
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }
            .refs
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return None;
    }
    if kind == Kind::Upload {
        prewarm_upload(device);
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    len: u64,
) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles {
        heap,
        number,
        at,
        len,
        kind,
        pool,
    })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools()
        .iter()
        .map(|p| p.heaps.iter().flatten().count() as u64)
        .sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::{
        HEAP, Kind, LOW_VRAM_CARD_HEAP, MOST, STEP, buffer, expired_extra_empty, heap_is_empty,
        heap_size_for, parse_spares, slow_make_too, tightest_piece, trim_candidates,
    };
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    #[test]
    fn tightest_piece_takes_the_smallest_fit_and_leaves_large_pieces_whole() {
        let mut free = BTreeMap::new();
        free.insert(0, 10 * STEP);
        free.insert(20 * STEP, 2 * STEP);
        free.insert(30 * STEP, 5 * STEP);
        assert_eq!(tightest_piece(&free, 3 * STEP), Some((30 * STEP, 5 * STEP)));
        assert_eq!(tightest_piece(&free, 2 * STEP), Some((20 * STEP, 2 * STEP)));
        assert_eq!(tightest_piece(&free, 10 * STEP), Some((0, 10 * STEP)));
        assert_eq!(tightest_piece(&free, 11 * STEP), None);
        // Ties go to the lowest offset.
        let mut tied = BTreeMap::new();
        tied.insert(9 * STEP, 4 * STEP);
        tied.insert(3 * STEP, 4 * STEP);
        assert_eq!(tightest_piece(&tied, STEP), Some((3 * STEP, 4 * STEP)));
    }

    #[test]
    fn upload_heap_spares_default_to_one_and_are_clamped() {
        assert_eq!(parse_spares(None), 1);
        assert_eq!(parse_spares(Some("x")), 1);
        assert_eq!(parse_spares(Some(" 4 ")), 4);
        assert_eq!(parse_spares(Some("0")), 1);
        assert_eq!(parse_spares(Some("99")), 16);
        assert_eq!(parse_spares(Some("16")), 16);
    }

    #[test]
    fn expired_extra_empty_keeps_spares_and_honors_the_hold() {
        let hold = Duration::from_secs(60);
        let base = Instant::now();
        let now = base + Duration::from_secs(90);
        // Nothing to spare beyond the keep count: keep all.
        assert!(expired_extra_empty(&[(0, Some(base))], now, hold, 1).is_empty());
        assert!(
            expired_extra_empty(
                &[(0, Some(base)), (1, Some(base + Duration::from_secs(80)))],
                now,
                hold,
                2
            )
            .is_empty()
        );
        // Two empty, one spare, oldest expired: drop oldest only.
        assert_eq!(
            expired_extra_empty(
                &[(0, Some(now - Duration::from_secs(1))), (2, Some(base))],
                now,
                hold,
                1
            ),
            vec![2]
        );
        // Three empty, all expired, keep 1: drop the two oldest.
        let t0 = now - Duration::from_secs(90);
        let t1 = now - Duration::from_secs(75);
        let t2 = now - Duration::from_secs(60);
        assert_eq!(
            expired_extra_empty(&[(0, Some(t1)), (1, Some(t2)), (2, Some(t0))], now, hold, 1),
            vec![2, 0]
        );
        // Inside the hold: nothing goes.
        assert!(
            expired_extra_empty(
                &[
                    (0, Some(now - Duration::from_secs(15))),
                    (1, Some(now - Duration::from_secs(1)))
                ],
                now,
                hold,
                1
            )
            .is_empty()
        );
    }

    #[test]
    fn trim_candidates_drop_the_oldest_beyond_the_spares() {
        let base = Instant::now();
        let empties = [
            (0, Some(base + Duration::from_secs(2))),
            (1, Some(base + Duration::from_secs(1))),
            (2, None),
        ];
        assert_eq!(trim_candidates(&empties, 1), vec![2, 1]);
        assert!(trim_candidates(&empties[..1], 1).is_empty());
        assert!(trim_candidates(&empties, 3).is_empty());
    }

    #[test]
    fn a_heap_make_of_twenty_milliseconds_or_more_is_said() {
        assert!(!slow_make_too(Duration::from_millis(0)));
        assert!(!slow_make_too(Duration::from_millis(19)));
        assert!(slow_make_too(Duration::from_millis(20)));
        assert!(slow_make_too(Duration::from_millis(250)));
    }

    #[test]
    fn card_heaps_shrink_on_low_vram_cards_while_other_kinds_stay_unchanged() {
        assert_eq!(heap_size_for(Kind::Card, 0), HEAP);
        assert_eq!(heap_size_for(Kind::Card, 12 << 30), HEAP);
        assert_eq!(heap_size_for(Kind::Card, 10 << 30), HEAP);
        assert_eq!(heap_size_for(Kind::Card, 8 << 30), LOW_VRAM_CARD_HEAP);
        assert_eq!(heap_size_for(Kind::Card, 6 << 30), LOW_VRAM_CARD_HEAP);
        const { assert!(LOW_VRAM_CARD_HEAP >= MOST * 2) };
        assert_eq!(heap_size_for(Kind::Upload, 6 << 30), HEAP);
        assert_eq!(heap_size_for(Kind::ReadBack, 6 << 30), MOST);
        assert_eq!(heap_size_for(Kind::Shared, 6 << 30), MOST);
    }

    #[test]
    fn mixed_64_and_128_mib_heap_accounting_uses_each_heaps_own_size() {
        let small = heap_size_for(Kind::Card, 8 << 30);
        let large = heap_size_for(Kind::Upload, 8 << 30);
        assert_eq!(small, LOW_VRAM_CARD_HEAP);
        assert_eq!(large, HEAP);
        // A 64 MiB heap becomes empty at 64 MiB free; a 128 MiB heap does not.
        assert!(heap_is_empty(small, small));
        assert!(!heap_is_empty(small - 65536, small));
        assert!(!heap_is_empty(small, large));
        assert!(heap_is_empty(large, large));
    }

    /// A buffer object's uploaded copy (`crate::shadow`'s
    /// `Shadow::uploaded_copy`) as it asks for it: a card-heap piece in the
    /// copies' pool with unordered access, of the asked width, given back
    /// when the host destroys it and then taken by the next one; a copy past
    /// the largest piece is left to the caller, which commits it. Skipped
    /// without a D3D12 device.
    #[test]
    fn uploaded_copies_are_card_heap_pieces_up_to_the_largest() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
            D3D12CreateDevice as CreateDevice, ID3D12Device,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("a device");
        let copy = |size| {
            buffer(
                &device,
                Kind::Card,
                crate::hostmem::Pool::Copies,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        };
        for size in [STEP, 3 * STEP, MOST] {
            let placed = copy(size).expect("placed in a card heap");
            // SAFETY: a live buffer.
            let desc = unsafe { placed.GetDesc() };
            assert_eq!(desc.Width, size);
            assert!(
                desc.Flags
                    .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            );
            // SAFETY: as above.
            let at = unsafe { placed.GetGPUVirtualAddress() };
            drop(placed);
            let again = copy(size).expect("placed again");
            // SAFETY: as above.
            assert_eq!(
                unsafe { again.GetGPUVirtualAddress() },
                at,
                "the piece given back is taken again"
            );
        }
        assert!(
            copy(MOST + STEP).is_none(),
            "past the largest piece: committed by the caller"
        );
    }
}
