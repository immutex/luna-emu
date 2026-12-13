//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! Root views of the engine's size are taken exactly that far, whole
//! (`crate::rootsize`, `Shadow::take_exact`).
//! The rules about ranges shaders write are the same there.
//!
//! The copy-back of what shaders wrote runs on a thread of its own (the
//! relay), beside the submitting thread and outside the submission lock;
//! `crate::host::late` says what it does (it is off in the timing run;
//! what follows is not). So a copy keeps:
//!
//! - the ranges shaders may be writing are counted per submission
//!   ([`Flights`]): a range two flights declared stays closed to refreshes
//!   until both have been copied back;
//! - the merge of what the card wrote never stores into memory the card
//!   may be writing ([`merge_piece`]): what it learns goes into title
//!   memory and into the copy's reference (the snapshot, or the CPU's side
//!   of a copy in the card's memory), under that reference's lock. Into
//!   title memory it stores only the bytes the card changed: the title's
//!   threads may be writing the bytes between them ([`store_runs`]);
//! - what goes up to a copy in the card's memory is numbered
//!   ([`card_dirty`]), so that a merge can tell the title's bytes the card
//!   had not received from bytes the card wrote.
//!
//! The table of title buffers' lock, and the lock of the uploads waiting
//! ([`first_sends`]), protect what they hold; a host call that makes memory
//! is made with no such lock held, since the frame's threads wait for
//! them, and its result is stored under the lock with the entry looked up
//! again ([`lookup`], [`owned_upload`], `crate::staging`).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use luna_core::LockOrPoison as _;
use luna_core::RwLockOrPoison as _;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

mod accessors;
mod backline;
mod carddirty;
mod carded;
mod cardmem;
mod changed;
mod compared;
mod ctor;
mod cut;
mod drop;
mod fedlookup;
mod idle;
mod livestats;
mod lookup1;
mod lookup2;
mod mapped;
mod merge;
mod nullpage;
mod owned;
mod paddedrep;
mod pieces;
mod placement;
mod refresh;
mod upcopy;
mod update;
mod winlookup;
mod writing;

mod flights;
mod registry;
mod uploads;

pub(crate) use backline::{back_line, preparing, relay_fetched};
pub(crate) use carddirty::{CardSpan, card_dirty, joined};
pub(crate) use cardmem::{
    CARD_STATS, MERGE_SETTLES, SMALL, card_hash_bytes, card_stats, has_card_dirty,
};
use changed::changed_runs;
pub(crate) use changed::merged_stats;
use flights::{
    Flights, HAS_SNAPS, NOT_WATCHED, PIECE, POOL, Pending, SNAPS, first_difference, give_back,
    last_difference, locked, merge_piece, pooled, store_runs, take_stored,
};
#[cfg(feature = "diagnostics")]
use flights::{GAPS, SNAP_STATS, STORED};
#[cfg(test)]
use flights::{Job, SNAPSHOT_POOL_KEPT, WideBatch, next_batch, run_batch, wide};
pub(crate) use flights::{find_all, take_snapshots, wide_behind, wide_run};
#[cfg(feature = "diagnostics")]
pub(crate) use flights::{gaps_stats, snap_stats, wide_stats};
#[cfg(feature = "diagnostics")]
pub(crate) use idle::memory;
pub(crate) use idle::{let_go_idle, memory_line};
#[cfg(feature = "diagnostics")]
pub(crate) use livestats::owned_copies;
#[cfg(feature = "diagnostics")]
pub(crate) use livestats::owned_in;
#[cfg(feature = "diagnostics")]
pub(crate) use livestats::{taken_copies, uploaded_copies};
#[cfg(feature = "diagnostics")]
pub(crate) use lookup1::extent;
pub(crate) use lookup1::{find, found, has_registered, unregister};
use mapped::mapped_read;
pub(crate) use mapped::{MAPPED, MAPPED_READ, RACE, race};
pub(crate) use nullpage::{in_null_page, view_extent, zeros};
#[cfg(feature = "diagnostics")]
pub(crate) use paddedrep::padded_report;
#[cfg(feature = "diagnostics")]
use paddedrep::{LOST, windows_in_heaps};
#[cfg(feature = "diagnostics")]
pub(crate) use pieces::{window_use, windows};
#[cfg(feature = "diagnostics")]
#[allow(unused_imports)]
pub(crate) use registry::CAP_HITS;
#[cfg(feature = "diagnostics")]
use registry::KEPT_ASKS;
#[cfg(feature = "diagnostics")]
pub(crate) use registry::kept_report;
use registry::{Buffers, Entry, KEPT_ANSWERS, Kept, OPENED, buffers, buffers_mut, keep, kept};
pub(crate) use registry::{
    Found, Registered, let_go_object, let_go_taken, meets_registered, object_written,
    readback_written, register, register_object, taken_written,
};
#[cfg(feature = "diagnostics")]
pub(crate) use uploads::OWNED_UPLOADS;
#[cfg(test)]
use uploads::{BUFOBJ_DIFF_BLOCK, BUFOBJ_MAX_SPANS, bufobj_dirty_spans, try_reserve_mirror_in};
pub(crate) use uploads::{OwnedSend, owned_sends, owned_sends_waiting, trim_uploads};
use uploads::{
    Upload, direct_uav_copy, first_sends, no_upload, owned_upload, owned_upload_direct,
    owned_upload_held, release_bufobj_mirror_bytes, wc_sfence,
};
pub(crate) use winlookup::near;
#[cfg(feature = "diagnostics")]
pub(crate) use winlookup::window_cover;
use winlookup::{LOOSE, LOOSE_LEN, WINDOW};

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    /// `buffer`'s bytes and creation flags, asked of the host once
    /// ([`Shadow::host_shape`]).
    host_shape: std::sync::OnceLock<(
        u64,
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    )>,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Pending>,
    /// How many submissions not yet copied back declared each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// The frame a title buffer's copy was last asked for in (for the
    /// count of small copies asked for per frame, [`SMALL`]).
    seen: AtomicU64,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// `buffer` is in the card's memory and `data` maps it there
    /// (write-combined, over the bus): the CPU writes it and must not read
    /// it ([`WINDOW_MAPPED_MOST`]).
    mapped: bool,
    /// The memory is the GPU's
    /// ([`Shadow::owned`]). `buffer` is in the card's memory and the only
    /// holder of the bytes; `data` is null and nothing is copied either way.
    owned: bool,
    /// Of such a copy: a buffer of the write-combined heap the GPU owns from
    /// its creation to its release (`crate::wcheap`), not the alias pool.
    taken: bool,
    /// Of such a copy: a buffer of pieces (`crate::pieces`), over the
    /// pieces' addresses of its slots, not a title buffer's.
    pieces: bool,
    /// Of such a copy: the title's graphics heap fed in the card's memory
    /// (`crate::heapfeed`, [`Shadow::fed_copy`]). Shaped as the copy of
    /// memory the GPU owns, but its truth is title memory, whose bytes go
    /// up to it at its making and at each range the title announces
    /// written; what shaders write stays in it.
    fed: bool,
    /// When a fed heap, `taken` (`wcheap`), or `bufobj` copy is backed by native
    /// `D3D12_HEAP_TYPE_GPU_UPLOAD`, its permanent write-only CPU mapping
    /// (`null_mut()` on the legacy `DEFAULT` + copy-queue path). Kept separate
    /// from `data` so no mirrored-shadow path ever treats it as CPU-mirrored.
    direct_data: *mut u8,
    /// Of the fed heap: the host heap `buffer` is placed over, for buffers
    /// of the same bytes on another element grid ([`Shadow::on_element`]).
    lines: Option<Lines>,
    /// Of such a copy: a buffer object the CPU writes and the GPU only
    /// reads (`crate::bufobj`). Shaped as the copy of memory the GPU owns,
    /// but its truth is title memory, whose bytes go up to it at its first
    /// use and at each close of a write lock on it.
    uploaded: Option<Arc<crate::bufobj::Object>>,
    /// CPU-side mirror of the bytes last queued to the card for a dynamically
    /// updated `bufobj` shadow (`uploaded.is_some()`), lazily allocated on its
    /// first `Upload::Written` so static buffer objects pay zero RAM. Accessed
    /// only under `OWNED_SENDS` so updates stay strictly serialized with sends.
    bufobj_mirror: Mutex<Option<Vec<u8>>>,
    /// Of a taken buffer's copy: a readback object (`crate::copyback`),
    /// whose ranges the lists declare written are copied back into title
    /// memory behind their submission.
    readback: Option<Arc<crate::copyback::readbacks::Readback>>,
    /// What the copy holds of final ranges (streamed chunks, the
    /// write-combined heap's buffers), and at which generation
    /// (`crate::finals`).
    held: crate::finals::Held,
}

/// The host heap a copy's buffer is placed in, from [`LEAD`] to its end,
/// and the buffers placed in it from another 64 KiB line on
/// ([`Shadow::on_element`]).
struct Lines {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    /// The copy's buffer's bytes; the heap has [`LEAD`] more below them.
    bytes: u64,
    /// By the heap byte it starts at: the buffer from there to the heap's
    /// end. Made at the first view that needs it and kept while the copy
    /// stands.
    made: Mutex<Vec<(u64, ID3D12Resource)>>,
}

/// Bytes of a fed heap's host heap below its copy's buffer: two 64 KiB
/// lines, from which buffers start before the copy, for typed views in
/// its first lines off the copy's element grid (12-byte elements move
/// 4 bytes a line, so two lines below reach every dword) ([`grid_start`]).
const LEAD: u64 = 2 << 16;

/// For a view `offset` bytes into a copy placed `lead` bytes into its host
/// heap, with elements of `element` bytes: the heap byte, on a 64 KiB line
/// and not the copy's own first byte, from which a buffer has the view's
/// first byte a whole number of elements in. Lines above the copy's start
/// are tried before those below it, nearest first. `None` if no line up to
/// the view's byte has it, or `element` is 0.
fn grid_start(offset: u64, element: u64, lead: u64) -> Option<u64> {
    const LINE: u64 = 1 << 16;
    if element == 0 {
        return None;
    }
    let at = lead.checked_add(offset)?;
    // The grid repeats within `element` lines either way.
    let above = (1..element).map(|k| lead + k * LINE);
    let below = (1..element).filter_map(|k| lead.checked_sub(k * LINE));
    above
        .chain(below)
        .find(|&from| from <= at && (at - from).is_multiple_of(element))
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Lock-free hint: true whenever `dirty` may be non-empty.
    has_dirty: AtomicBool,
    /// The offsets that went from `dirty` to the card's side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// Lock-free hint: true whenever `sent` is non-empty (tracked in
    /// [`cardmem::CARD_ACTIVE_SENT`]).
    has_sent: AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

impl Drop for Card {
    fn drop(&mut self) {
        if *self.has_sent.get_mut() {
            cardmem::CARD_ACTIVE_SENT.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

/// Diagnostics of [`view_extent`] and of the windows outside buffers in the
/// two heaps.
#[cfg(feature = "diagnostics")]
mod padded;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod window_reach_tests;

#[cfg(test)]
mod grid_start_tests;

#[cfg(test)]
mod bufobj_diff_tests;

#[cfg(test)]
mod let_go_idle_tests;
