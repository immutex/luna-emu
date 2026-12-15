//! Host command list recording (`HostList`), plane passes, scratch/spare pools, and deferred work batches.

use super::*;

/// A host command list, recorded from allocators of the threads that open
/// it (`crate::allocators`).
pub(crate) struct HostList {
    pub(crate) list: ID3D12GraphicsCommandList,
    /// The same list as `ID3D12CommandList`, for `ExecuteCommandLists`: cast
    /// once at creation instead of calling COM `QueryInterface` ~230×/frame.
    pub(crate) list_base: ID3D12CommandList,
    /// The same list as `ID3D12GraphicsCommandList7`, for its `Barrier`
    /// (`crate::barriers`): cast once when the list is made.
    pub(crate) list7: ID3D12GraphicsCommandList7,
    /// Work for submission time, in recorded order.
    pub(super) deferred: Mutex<Deferred>,
    /// Copies the list holds (`Deferred::copies_held`), each at the place
    /// its address falls on, 0 for none: [`HostList::hold_copy`] of one of
    /// them returns with no lock. Written with `deferred` locked, and
    /// emptied with it ([`HostList::clear`]), so a copy found here is held.
    pub(super) held_lately: [std::sync::atomic::AtomicUsize; HELD_LATELY],
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    pub(super) scratch: Mutex<Scratch>,
    /// The title textures the list names, by host copy: by a use of a
    /// command of the title's ([`HostList::uses`]) or by a barrier of the
    /// title's ([`HostList::stated`]). The list moves none of them itself
    /// (`crate::barriers`): what it reads and writes is for the order
    /// between the host queues ([`Touch`]). Holding the copies keeps every
    /// texture the list names alive until it is reset, even if the title
    /// releases the resource first.
    pub(super) named: Mutex<FastMap<usize, Named>>,
    /// The layouts the list's title barriers leave their textures in, in
    /// recorded order: host copy, subresource range, host layout. Applied
    /// to the textures when the list is submitted
    /// ([`HostList::layouts_submitted`]).
    pub(super) entries: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, [u32; 6], u32)>>,
    /// The textures of the layer's own that the list has out of their
    /// resting state now, each with the state it is in
    /// ([`HostList::own_use`]): back there before the list closes.
    pub(super) away: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// True when `away` may be non-empty, so `own_back` skips locking `away`
    /// on lists that never moved an owned texture.
    pub(super) has_away: std::sync::atomic::AtomicBool,
    /// True after a buffer/global barrier was recorded on the list, so
    /// [`HostList::skippable_after_steps`] does not skip submitting a list that
    /// carries barriers.
    pub(super) has_barrier: std::sync::atomic::AtomicBool,
    /// A barrier recorded on this list took a texture to `UNDEFINED`
    /// (`SyncAfter = NONE`): no access to that texture/subresource may follow
    /// in the same `ExecuteCommandLists` scope (`HostList::mark_discarded`, `host::submit`).
    pub(super) discarded: std::sync::atomic::AtomicBool,
    /// A title barrier on this list entered a pooled (`poolheap`) texture from
    /// `LAYOUT_UNDEFINED` with `SYNC_NONE`: if an earlier list in the same
    /// submission discarded a pooled texture overlapping the same heap tiles,
    /// this list must start a new scope so aliased heap pages cannot overlap
    /// unsynchronized. Fast atomic guard avoids locking `entered_pooled` when empty.
    pub(super) entered_pooled_unsynced: std::sync::atomic::AtomicBool,
    pub(super) entered_pooled: Mutex<Vec<std::sync::Arc<crate::resource::PoolSpan>>>,
    /// The frame stamp of this frame's heap pass this list recorded a
    /// strides root against while the pass was still mirroring
    /// (`crate::draw::State::heap_buffers`): `Host::submit` waits for
    /// it once per submission batch. Atomic so the submit-side read
    /// takes no `deferred` lock per list.
    pub(super) heap_stamp: std::sync::atomic::AtomicU64,
    /// True for title-owned command lists created by `crate::list`; false for
    /// internal layer lists (`present`, `rt`, `capture`, `passrec`), which
    /// record commands directly onto the host list without touching `deferred`.
    pub(super) title: bool,
    /// True after the list has been opened for recording and not yet cleared
    /// by `clear()`, so `reset()` skips a redundant second `clear()` on lists
    /// already cleared in `release()`.
    pub(super) dirty: std::sync::atomic::AtomicBool,
    /// The twins of depth textures the list's commands name
    /// ([`HostList::holds_twin`]), by twin.
    pub(super) twins: Mutex<FastMap<usize, std::sync::Arc<crate::resource::Twin>>>,
    /// The pass that draws a depth plane's twin into the plane was
    /// recorded and left the list with its own heap, graphics root
    /// signature, pipeline, target, viewport, scissor and topology
    /// ([`HostList::pass_state_left`]).
    pub(super) pass_state: std::sync::atomic::AtomicBool,
    /// How often the last use of a texture the list names changed
    /// ([`HostList::uses_key`]), and how often to one that writes it
    /// ([`HostList::texture_writes`]).
    pub(super) uses_changed: std::sync::atomic::AtomicU64,
    pub(super) texture_writes: std::sync::atomic::AtomicU64,
    /// The list that runs just before this one with the fills done on the
    /// card ([`fill_late`]), made when the list first has such fills:
    /// most lists never have one.
    pub(super) prelude: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// For `crate::copyback`: the list that runs behind the submission
    /// this list ends, copying the textures read through readback buffers
    /// that it wrote, made when it is first needed.
    pub(super) behind: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The leases of the allocators the list, its prelude and its list
    /// behind were last recorded from ([`LEASE_LIST`], [`LEASE_PRELUDE`],
    /// [`LEASE_BEHIND`]), held until that recording is done with: the list
    /// is opened again, given back ([`HostList::release`]) or dropped. The
    /// list's is `None` once given back: it holds nothing to run then.
    pub(super) leases: Mutex<[Option<crate::allocators::Lease>; 3]>,
    /// Atomic mirror of `leases[LEASE_LIST].is_some()` so `HostList::released()`
    /// checks lease presence without acquiring `leases` ~230×/frame.
    pub(super) has_list_lease: std::sync::atomic::AtomicBool,
    /// The pipelines the list binds, for reports of slow submissions.
    pub(super) pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// The work its indirect executions may still do (`indirect`): mapped
    /// host words (`mapped`) and optional device-local mirror (`card`),
    /// returned to [`SPARE_BUDGET`] in [`HostList::clear`].
    pub(super) budget: Mutex<Option<BudgetBuffers>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    pub(super) indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// A device-local buffer constant buffer views of the list read, filled by copies on the card ([`HostList::card_constants`]):
    /// the buffer, the bytes used, and whether it is in the constant buffer
    /// state (it decays to the common state when a submission has run).
    pub(super) card_constants: Mutex<Option<(ID3D12Resource, u64, bool)>>,
    /// What those copies read: the host copy (its pointer) and the title
    /// addresses (from, to), for the order between the host queues
    /// ([`Touch`]).
    pub(super) card_reads: Mutex<Vec<(usize, usize, usize)>>,
    /// Whether this list recorded ray-tracing traversal reads (`rt::structure`
    /// or `rt::heap_structures`) or acceleration-structure/positions writes
    /// (`rt::record_jobs` or `rt::copied`), for cross-queue ordering in [`Touch`].
    pub(super) rt_read: std::sync::atomic::AtomicBool,
    pub(super) rt_write: std::sync::atomic::AtomicBool,
    /// What the title's list holds that this host list does not show, as
    /// [`Repeat`] bits; set when a submission takes it ([`HostList::mark`]).
    pub(super) repeat: std::sync::atomic::AtomicU8,
    /// The hudless copy this list recorded (`crate::hudless`), taken at its submission.
    pub(super) hudless: std::sync::atomic::AtomicU64,
    /// With [`fill_late`]: fills of this submission done on the card, in its
    /// prelude: the scratch chunk and the offset in it, the host copy and
    /// the offset in its buffer, the bytes.
    pub(super) card_fills: Mutex<
        Vec<(
            ID3D12Resource,
            u64,
            std::sync::Arc<crate::shadow::Shadow>,
            u64,
            u64,
        )>,
    >,
    /// With [`copy_late`]: the ranges of host copies this submission's
    /// card copies write (copy, address, bytes), declared as shaders'
    /// writes are (`Step::GpuWrite`) so that the flight's landing puts
    /// them into title memory. Set anew at each submission of the list.
    pub(super) card_declared: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>>,
    /// With [`refresh_late`]: the ranges of host copies this submission's
    /// card copies write from another copy (copy, address, bytes, the
    /// other copy), kept closed until the flight lands ([`Closed`]). Set
    /// anew at each submission of the list.
    pub(super) card_closed: Mutex<
        Vec<(
            std::sync::Arc<crate::shadow::Shadow>,
            usize,
            usize,
            std::sync::Arc<crate::shadow::Shadow>,
        )>,
    >,
    /// The list's number ([`fresh_id`]), taken anew at every reset: two
    /// equal ones are the same list with no reset between.
    pub(super) id: std::sync::atomic::AtomicU64,
    /// Moved wherever `Deferred::refreshed` is emptied while the list
    /// records: with [`HostList::id`], [`HostList::refresh_key`].
    pub(super) refresh_epoch: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    pub(super) _alive: Counted,
    /// The title's occlusion queries recorded into it (`crate::query`).
    pub(super) queries: crate::query::OnList,
    /// Its timestamps of the card's clock, for the profiler's zones
    /// (`crate::cardzones`).
    pub(crate) zones: crate::cardzones::OnList,
    /// The texts of the markers `note_op` and `note_program` set, in order
    /// (for device-removed data without marker texts), with the host GPU
    /// range a copy reads.
    pub(super) notes: Mutex<Vec<Note>>,
    /// Open PIX `BeginEvent` depth currently recorded into `list` (for balanced `close`).
    pub(super) pix_depth: std::sync::atomic::AtomicU32,
    /// Bitmask of sparse mutex-guarded collections touched since the last clear,
    /// allowing `clear()`, `run_deferred()`, and submission scans to skip empty locks.
    pub(super) sparse_flags: std::sync::atomic::AtomicU16,
    /// With `LARP_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    pub(super) stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// What `crate::barriers` keeps of the list's draws and barrier calls
    /// (`crate::barriers::Marks`).
    #[cfg(feature = "diagnostics")]
    pub(super) barrier_marks: Mutex<crate::barriers::Marks>,
}

impl HostList {
    /// Sets `bits` in [`Self::sparse_flags`] using a read-first check so
    /// repeated recording calls stay on a shared L1 cache hit instead of
    /// issuing an unconditional locked `fetch_or` RMW.
    #[inline]
    pub(super) fn mark_sparse(&self, bits: u16, order: Ordering) {
        if (self.sparse_flags.load(Ordering::Relaxed) & bits) != bits {
            self.sparse_flags.fetch_or(bits, order);
        }
    }
}

/// An allocator and a closed list of their own (the card copies' lists,
/// [`Host::own_pair`]).
pub(super) type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// The places in [`HostList::leases`].
pub(super) const LEASE_LIST: usize = 0;
pub(super) const LEASE_PRELUDE: usize = 1;
pub(super) const LEASE_BEHIND: usize = 2;

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
pub(crate) const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads.
pub(super) type Note = (String, Option<(u64, u64)>);

/// What a title list submitted holds beside its host list
/// (`crate::list`'s `taking`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    /// The title recorded a wait for earlier work (pipeline sync 0x420)
    /// into it: the title's setup lists, run before a list that reuses a
    /// transient page another queue, or this one earlier in the frame,
    /// released. Its submission goes behind everything submitted before it
    /// on both host queues.
    pub(crate) syncs: bool,
    /// It is submitted again with no reset since its last submission: its
    /// host list is one given back, which is not run, and the wait is
    /// recorded anew.
    pub(crate) again: bool,
    /// And its first submission did work besides its syncs, which is not
    /// run again.
    pub(crate) worked: bool,
}

/// What a list does with a title texture ([`HostList::named`]).
pub(super) struct Named {
    /// Held until the list is reset.
    pub(super) _copy: std::sync::Arc<crate::resource::HostTexture>,
    /// The list's last use of it ([`HostList::uses`]): the legacy state
    /// of a use that writes it, [`TEXTURE_READ`] for any that reads it, 0
    /// with none yet; and the states of the uses since that last changed,
    /// together.
    pub(super) last: u32,
    pub(super) seen: u32,
    /// A command of the list writes it, or a barrier of the title's in the
    /// list takes it to a layout the title writes it in.
    pub(super) write: bool,
    /// A non-barrier command (`HostList::uses`, `DiscardStep::Barriers`, or
    /// `hudless::before_target_draw`) accessed the texture on this list without
    /// carrying a subresource range — treated conservatively as a whole-texture
    /// access for discard-split precision.
    pub(super) touched_whole: bool,
}

impl Named {
    pub(super) fn of(copy: &std::sync::Arc<crate::resource::HostTexture>) -> Named {
        Named {
            _copy: copy.clone(),
            last: 0,
            seen: 0,
            write: false,
            touched_whole: false,
        }
    }
}

/// The host states in which a texture is written (target, unordered
/// access, depth write, stream out, copy and resolve destination, video
/// writes, ray-tracing structure): a list whose uses of a texture have
/// none of them only reads it.
pub(super) const WRITE_STATES: u32 =
    0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

pub(crate) use deferred::{FastMap, FastSet};
mod batch;
mod budget;
mod card;
mod cardwork;
mod chunks;
mod deferred;
mod holds;
mod life;
mod notes;
mod plane;
mod uses;

pub(super) use batch::Batch;
#[cfg(feature = "diagnostics")]
pub(super) use batch::WIDE_REFRESH;
pub(crate) use cardwork::{
    CARD_COMPARE_WIDE, CARD_FETCH, CARD_PASSES, CARD_WORK, CardInflight, CardPlan, CardRange,
    CardWork, INFLIGHT_FETCH_BYTES, INFLIGHT_NONE, INFLIGHT_SLOT, Step, StepFrom,
    card_compare_root_signature, card_fetch_root_signature, inflight_fetch, inflight_gets_slot,
    inflight_piece_from, inflight_slots, root_param_constants, root_param_descriptor,
    root_signature_from_params,
};
use chunks::BudgetBuffers;
pub(super) use chunks::SCRATCH_ON_CARD;
#[cfg(test)]
pub(crate) use chunks::Spare;
pub(crate) use chunks::give_chunks;
pub(super) use chunks::{Counted, Scratch, trim_host_list_spares};
pub(crate) use deferred::{Deferred, KEEP_BYTES, Reuse};
pub(crate) use plane::compile;
