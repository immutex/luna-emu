use super::events::*;
use super::fill::*;
#[cfg(feature = "diagnostics")]
use super::follow::*;
use super::*;

/// The card buffer and what it is of.
pub(super) struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    pub(super) start: usize,
    pub(super) end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    pub(super) shadow: Arc<Shadow>,
}

/// A runtime announcement snapshotted into [`Feed::slab`] (L3-cached host RAM)
/// so [`written`] avoids write-combined staging writes, COM refcount traffic,
/// and out-of-order fragmentation. At submission time ([`drain_and_pack`]),
/// surviving spans are deduplicated, sorted by destination offset, and packed
/// into contiguous blocks (typically ~158/frame instead of ~5,200).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pending {
    pub(super) at: u64,
    pub(super) len: u64,
    pub(super) slab_off: usize,
}

/// A coalesced contiguous destination block formed from one or more sorted,
/// mutually disjoint [`Pending`] spans (`spans[span_start..span_end]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Block {
    pub(super) at: u64,
    pub(super) len: u64,
    pub(super) span_start: usize,
    pub(super) span_end: usize,
}

/// Maximum byte capacity kept in the recycled host-RAM snapshot slab across sends.
pub(super) const SLAB_KEEP_CAP: usize = 16 << 20;

/// Maximum byte gap between two pending spans bridged into one staging block
/// (the gap's bytes are taken from title memory at pack time, only outside
/// [`cards_own`]): one sequential staging copy instead of two.
pub(super) const COALESCE_GAP: u64 = 512;
/// Maximum cached-RAM scratch buffered before announcements fall back to the
/// immediate staging queue (`pending_over_cap`).
pub(super) const SCRATCH_CAP: usize = 4 << 20;
/// Maximum buffered small writes: the count is capped separately from the
/// payload bytes so metadata stays bounded however small the writes are.
pub(super) const MAX_PENDING_WRITES: usize = 8192;
/// Maximum total gap bytes bridged across one flush batch.
pub(super) const MAX_BRIDGED_GAP_BYTES: u64 = 512 << 10;

/// Whether small fed-heap writes snapshot-and-coalesce (`pending`/`slab`)
/// instead of staging immediately: on unless `LARP_HEAP_COALESCE` is
/// `0`/`off`/`false`/`no`.
pub(super) fn coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !luna_core::config::env_var_os("HEAP_COALESCE").is_some_and(|v| {
            matches!(
                v.to_string_lossy().trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        })
    })
}

/// Whether a small write of `next` bytes must go staging-immediate instead of
/// the snapshot: the buffered metadata (write count) or the snapshot scratch
/// (payload bytes) would exceed its cap. Both bounded independently of how
/// small the writes are.
pub(super) fn pending_over_cap(pending: usize, scratch: usize, next: usize) -> bool {
    pending >= MAX_PENDING_WRITES || scratch + next > SCRATCH_CAP
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`fill`], [`drain_and_pack`]).
pub(super) struct Feed {
    pub(super) heap: Option<Heap>,
    /// Direct staging copies (`fill()` initial whole-heap upload).
    pub(super) queued: Vec<Queued>,
    /// Deferred runtime announcements snapshotted in chronological order into `slab`.
    pub(super) pending: Vec<Pending>,
    pub(super) slab: Vec<u8>,
    /// Recycled buffers swapped with `pending`/`slab` on each send (zero steady-state allocs).
    pub(super) spare_pending: Vec<Pending>,
    pub(super) spare_slab: Vec<u8>,
    pub(super) staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    pub(super) cards_own: Vec<(usize, usize)>,
    /// Monotonic generation bumped on every [`cards_own`] update.
    pub(super) cards_own_gen: u64,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    pub(super) regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    pub(super) model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    pub(super) follow: Follow,
}

pub(super) static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    pending: Vec::new(),
    slab: Vec::new(),
    spare_pending: Vec::new(),
    spare_slab: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    cards_own_gen: 0,
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
pub(super) static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| luna_core::config::env_var_os("HEAP_CHECK").is_some_and(|v| v == "1"))
}

pub(super) fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock_or_poison()
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(
            arenas = released.len(),
            "fed graphics heap: released idle upload arenas"
        );
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock; `RANGE[1]`
/// is always stored last (Release) and loaded first (Acquire).
pub(super) static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Non-zero when the fed graphics heap is backed by native
/// `D3D12_HEAP_TYPE_GPU_UPLOAD` and permanently mapped for direct CPU writes
/// (published before `RANGE[1]`).
pub(super) static DIRECT: AtomicUsize = AtomicUsize::new(0);

/// Copy of `Feed::cards_own` readable in parallel by title worker threads on
/// the direct `GPU_UPLOAD` write path without contending on `FEED`.
pub(super) static CARDS_OWN: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Flushes CPU Write-Combining buffers to PCIe/VRAM so direct `GPU_UPLOAD`
/// writes are globally visible before returning to the title (and ahead of any
/// subsequent `ExecuteCommandLists`).
#[inline]
pub(super) fn wc_sfence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `SFENCE` is part of SSE (baseline on all x86-64 CPUs) and only
    // orders stores / drains Write-Combining buffers.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::Release);
}

/// Copies the pieces of `[from, to)` outside `own` directly into `direct`
/// (mapped base for title address `start`) in `CHUNK`-byte steps, returning
/// total bytes copied.
pub(super) fn write_direct_pieces(
    start: usize,
    direct: *mut u8,
    from: usize,
    to: usize,
    own: &[(usize, usize)],
    mut copy_fn: impl FnMut(usize, *mut u8, usize),
) -> usize {
    const CHUNK: usize = 1 << 20;
    let mut kept = 0usize;
    for (a, b) in crate::regions::gaps(from, to, own) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            // SAFETY: callers ensure `start <= from <= at < at + n <= to <= heap_end`
            // and `direct` covers `[0, heap_end - start)`.
            let dst = unsafe { direct.add(at - start) };
            copy_fn(at, dst, n);
            at += n;
        }
        kept += b - a;
    }
    kept
}

/// Whether copies are queued (asked at every submission).
pub(super) static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
pub(super) static COUNTS: [AtomicU64; 2 * EVENTS + 6] =
    [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
pub(super) const REFUSED: usize = 2 * EVENTS;
pub(super) const DROPPED: usize = 2 * EVENTS + 2;
pub(super) const FAULTED: usize = 2 * EVENTS + 4;
pub(super) const HELD_US: usize = 2 * EVENTS + 5;

pub(super) fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
pub(super) static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
pub(super) fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
pub(super) fn take(src: usize, dst: *mut u8, len: usize) {
    if !crate::safecopy::copy_known(src as *const u8, dst, len) {
        count(FAULTED, 1);
        // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
        // by this thread under the feed's lock.
        let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        if !crate::host::read_title(src as *const u8, into) {
            into.fill(0);
        }
    }
    // Parts inside taken buffers are a taken buffer's initial (recycled)
    // bytes, not the heap's: put them to 0 rather than feed them to views
    // of the heap (`regions::zero_foreign_taken`).
    // SAFETY: `dst` is mapped upload memory of `len` bytes.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    crate::regions::zero_foreign_taken(into, src, usize::MAX);
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

/// The most bytes between two copies that are filled to make them one
/// ([`gap_fillable`]).
pub(super) const GAP_MOST: usize = 4096;

/// Whether `[from, to)` meets none of `own` (sorted and apart).
#[inline]
pub(super) fn disjoint(from: usize, to: usize, own: &[(usize, usize)]) -> bool {
    let i = own.partition_point(|&(_, b)| b <= from);
    own.get(i).is_none_or(|&(a, _)| a >= to)
}

/// The pad a copy of `len` bytes ending at title address `to` may add: the
/// cut's bytes past `len` ([`Staging::piece`]), taken from title memory too,
/// when they lie within the fed heap `[.., end)` and outside the ranges the
/// card alone writes `own`. Queued with the copy, they make its upload piece
/// and its destination both end on the piece's bound, so a copy that begins
/// there coalesces with it.
pub(super) fn pad_fillable(
    len: u64,
    to: usize,
    end: usize,
    own: &[(usize, usize)],
) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let pad = (Staging::piece(len) - len) as usize;
    if pad == 0 {
        return None;
    }
    let pad_end = to.checked_add(pad)?;
    (pad_end <= end && disjoint(to, pad_end, own)).then_some(pad)
}

/// The gap `[last, at)` before a copy of `piece_len` bytes at title address
/// `at` of the fed heap `[start, end)`: filled when it is at most
/// [`GAP_MOST`] bytes, inside the heap, outside the ranges the card alone
/// writes `own`, and only where filling it makes one copy of both neighbours:
/// the copy before it from a staging arena `last_arena`, and the copy after it
/// not a buffer of its own ([`Staging::from_arena`]). Its length must also be
/// the whole of its cut ([`Staging::piece`]): a shorter cut's pad would lie
/// over the next copy's destination, and the cut would be wasted.
pub(super) fn gap_fillable(
    last_arena: Option<usize>,
    last: usize,
    at: usize,
    piece_len: u64,
    start: usize,
    end: usize,
    own: &[(usize, usize)],
) -> Option<usize> {
    if at <= last || last_arena.is_none() || !Staging::from_arena(piece_len) {
        return None;
    }
    let gap = at - last;
    (Staging::piece(gap as u64) == gap as u64
        && gap <= GAP_MOST
        && last >= start
        && at <= end
        && disjoint(last, at, own))
    .then_some(gap)
}

/// The gap before a copy, cut only where it can be one copy with both
/// neighbours: [`gap_fillable`]'s, and nothing when upload memory was made for
/// the copy after it (`made`). A cut from made is a new arena, or a buffer of
/// its own, never continuing the copy queued last ([`gap_continues`]); and
/// made spent on a gap that is then given back would be dropped here, under
/// the feed's lock, for nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn gap_to_cut(
    made: bool,
    last_arena: Option<usize>,
    last: usize,
    at: usize,
    piece_len: u64,
    start: usize,
    end: usize,
    own: &[(usize, usize)],
) -> Option<usize> {
    if made {
        return None;
    }
    gap_fillable(last_arena, last, at, piece_len, start, end, own)
}

/// Whether a gap piece of `gap_len` bytes, cut at `gap_offset` of
/// `gap_arena`, is one copy with the piece cut next at `offset` of `arena`:
/// from the same arena buffer, the gap's cut ending where the next begins.
/// The gap's length must be the whole of its cut (on the piece's bound): its
/// pad would lie over the next piece's destination.
pub(super) fn gap_joins(
    gap_arena: Option<usize>,
    gap_offset: u64,
    gap_len: u64,
    arena: Option<usize>,
    offset: u64,
) -> bool {
    gap_arena.is_some() && gap_arena == arena && gap_offset.checked_add(gap_len) == Some(offset)
}

/// Whether a gap piece of `gap_len` bytes, cut at `gap_offset` of
/// `gap_arena`, continues the copy queued last (`last_arena`, `last_offset`,
/// `last_len`): from the same arena buffer, the gap's cut beginning where that
/// copy's ends. A gap that does not is no copy with it (a rollover, or a pad
/// of the last cut left unqueued): filling it would only add a copy.
pub(super) fn gap_continues(
    last_arena: Option<usize>,
    last_offset: u64,
    last_len: u64,
    gap_arena: Option<usize>,
    gap_offset: u64,
) -> bool {
    gap_arena.is_some()
        && gap_arena == last_arena
        && last_offset.checked_add(last_len) == Some(gap_offset)
}

impl Feed {
    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    pub(super) fn push_queued(
        &mut self,
        buffer: ID3D12Resource,
        offset: u64,
        arena: Option<usize>,
        at: u64,
        len: u64,
    ) {
        if let Some(prev) = self.queued.last_mut()
            && prev.buffer == buffer
            && let Some(merged_len) = can_coalesce_span(
                prev.arena,
                prev.offset,
                prev.at,
                prev.len,
                prev.pieces,
                arena,
                offset,
                at,
                len,
            )
        {
            prev.len = merged_len;
            prev.pieces += 1;
            return;
        }
        let was_empty = self.queued.is_empty() && self.pending.is_empty();
        self.queued.push(Queued {
            buffer,
            offset,
            arena,
            at,
            len,
            pieces: 1,
        });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Snapshots title bytes `[from, to)` into the cached host-RAM `slab` and
    /// records a lightweight [`Pending`] span for deferred coalescing at send time.
    pub(super) fn stage_pending(&mut self, start: usize, from: usize, to: usize) {
        let len = to - from;
        let slab_off = self.slab.len();
        self.slab.reserve(len);
        // SAFETY: `reserve(len)` ensures `len` writable bytes at `slab_off`;
        // `take` initializes every byte in `[0..len)` (via `copy_known`, `read_title`, or zero-fill).
        unsafe {
            let dst = self.slab.as_mut_ptr().add(slab_off);
            take(from, dst, len);
            self.slab.set_len(slab_off + len);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            model[from - start..to - start].copy_from_slice(&self.slab[slab_off..slab_off + len]);
        }
        let was_empty = self.pending.is_empty() && self.queued.is_empty();
        self.pending.push(Pending {
            at: (from - start) as u64,
            len: len as u64,
            slab_off,
        });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Title bytes `[from, to)` of the heap `[start, end)` into upload memory,
    /// and their copy queued, in this one section of the feed's lock. The
    /// cut's pad, and the gap before it, are filled where that only coalesces
    /// copies ([`pad_fillable`], [`gap_fillable`], [`gap_joins`]).
    /// `made`: upload memory made for this range's [`Want`] with the lock let
    /// go, taken first; what of it is not used stays there for the caller to
    /// drop with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    pub(super) fn queue(
        &mut self,
        start: usize,
        end: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
    ) -> Result<(), Want> {
        let len = (to - from) as u64;
        // The gap before this copy is cut first, so that its upload and its
        // destination both continue the copy queued before it: kept only if
        // the announced piece's cut then joins it ([`gap_joins`]) and it
        // continues that copy ([`gap_continues`]).
        let mut gap: Option<(usize, Piece)> = None;
        if let Some(last) = self.queued.last() {
            let last_end = start + last.at as usize + last.len as usize;
            if let Some(gap_len) = gap_to_cut(
                made.is_some(),
                last.arena,
                last_end,
                from,
                len,
                start,
                end,
                &self.cards_own,
            ) {
                gap = Some((last_end, self.staging.cut_from(gap_len as u64, made)?));
            }
        }
        let piece = match self.staging.cut_from(len, made) {
            Ok(piece) => piece,
            Err(want) => {
                // The gap's cut was not queued: given back (it is cut again
                // when the announced range is retried).
                if let Some((_, gap)) = gap {
                    self.staging.taken(gap.arena, 0);
                }
                return Err(want);
            }
        };
        let Piece {
            buffer,
            offset,
            data,
            arena,
        } = piece;
        if let Some((last_end, gap)) = gap {
            let continues = self.queued.last().is_some_and(|last| {
                gap_continues(last.arena, last.offset, last.len, gap.arena, gap.offset)
            });
            if continues
                && gap_joins(
                    gap.arena,
                    gap.offset,
                    (from - last_end) as u64,
                    arena,
                    offset,
                )
            {
                self.queue_piece(
                    start, last_end, from, None, gap.buffer, gap.offset, gap.data, gap.arena,
                );
            } else {
                // Not one copy with both neighbours: the cut is given back,
                // nothing of it queued.
                self.staging.taken(gap.arena, 0);
            }
        }
        // The cut's pad, filled with the title's bytes there when it may be
        // (it makes the copy after it coalesce).
        let pad = if arena.is_some() {
            pad_fillable(len, to, end, &self.cards_own)
        } else {
            None
        };
        self.queue_piece(start, from, to, pad, buffer, offset, data, arena);
        Ok(())
    }

    /// Title bytes `[from, to)` taken into `data` (a cut at `offset` of
    /// `arena`, whose copy goes to heap offset `from - start`), and their copy
    /// queued; `pad` bytes after `to` too, from the cut's pad, when given.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn queue_piece(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        pad: Option<usize>,
        buffer: ID3D12Resource,
        offset: u64,
        data: *mut u8,
        arena: Option<usize>,
    ) {
        let len = to - from;
        let queued = (len + pad.unwrap_or(0)) as u64;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..from - start + queued as usize];
            take(from, beside.as_mut_ptr(), len);
            if let Some(pad) = pad {
                take(to, unsafe { beside.as_mut_ptr().add(len) }, pad);
            }
            // SAFETY: `data` is mapped upload memory of the cut's bytes,
            // `queued` at most (`pad` is the cut's pad), apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, queued as usize) };
            self.push_queued(buffer, offset, arena, (from - start) as u64, queued);
            return;
        }
        take(from, data, len);
        if let Some(pad) = pad {
            // SAFETY: the cut holds `Staging::piece(len)` bytes, and `pad` is
            // what lies of it past `len`.
            take(to, unsafe { data.add(len) }, pad);
        }
        self.push_queued(buffer, offset, arena, (from - start) as u64, queued);
    }

    /// Parks spent slab/span storage as the spares the next send swaps
    /// back in (the caller holds the feed lock). Callers prepare (clear and
    /// shrink) before locking and drop any returned buffers after releasing
    /// the lock so realloc/free never runs under the feed mutex.
    pub(super) fn park_spares(
        &mut self,
        pending: Option<Vec<Pending>>,
        slab: Vec<u8>,
    ) -> (Option<Vec<Pending>>, Option<Vec<u8>>) {
        let old_pending = pending.map(|p| {
            if p.capacity() > self.spare_pending.capacity() {
                std::mem::replace(&mut self.spare_pending, p)
            } else {
                p
            }
        });
        let old_slab = if slab.capacity() > self.spare_slab.capacity() {
            Some(std::mem::replace(&mut self.spare_slab, slab))
        } else {
            Some(slab)
        };
        (old_pending, old_slab)
    }

    /// The queued copies, cut to what the card does not write now
    /// (`cards_own` at this moment: a flip since they were queued may have
    /// made ranges of theirs the card's), in order, draining them. Each
    /// copy's staging cuts are taken by submission `number`: the first part
    /// of a cut copy carries them ([`take_queued_pieces`]), a copy dropped
    /// whole takes its own here.
    pub(super) fn trim_queued(&mut self, number: u64) -> Vec<Queued> {
        let queued = std::mem::take(&mut self.queued);
        let start = self.heap.as_ref().map_or(0, |heap| heap.start);
        let mut kept = Vec::with_capacity(queued.len());
        for q in queued {
            let from = start + q.at as usize;
            let to = from + q.len as usize;
            // The common case: nothing the card writes lies over it.
            if disjoint(from, to, &self.cards_own) {
                kept.push(q);
                continue;
            }
            let mut pieces = q.pieces;
            for (a, b) in copy_parts(q.at, q.len, start, &self.cards_own) {
                kept.push(Queued {
                    buffer: q.buffer.clone(),
                    offset: q.offset + (a as u64 - q.at),
                    arena: q.arena,
                    at: a as u64,
                    len: (b - a) as u64,
                    pieces: std::mem::take(&mut pieces),
                });
            }
            // Wholly in the card's own ranges: nothing of its is sent, its
            // cuts taken all the same.
            for _ in 0..pieces {
                self.staging.taken(q.arena, number);
            }
        }
        elide_overwritten_copies(
            kept,
            |q| (q.at, q.len, q.arena, q.pieces),
            |q, new_at, new_len, pieces| Queued {
                buffer: q.buffer.clone(),
                offset: q.offset + (new_at - q.at),
                arena: q.arena,
                at: new_at,
                len: new_len,
                pieces,
            },
            |arena, pieces| {
                for _ in 0..pieces {
                    self.staging.taken(arena, number);
                }
            },
        )
    }
}

/// Inserts `[start, end)` into `covered` (a sorted, disjoint, coalesced list of
/// destination byte intervals), merging any overlapped or directly adjacent
/// intervals so `covered.len()` stays minimal (typically ~100 blocks).
pub(super) fn cover_insert(covered: &mut Vec<(u64, u64)>, start: u64, end: u64, first_idx: usize) {
    let mut lo = start;
    let mut hi = end;
    let mut merge_from = first_idx;
    if merge_from > 0 && covered[merge_from - 1].1 >= lo {
        merge_from -= 1;
        lo = lo.min(covered[merge_from].0);
        hi = hi.max(covered[merge_from].1);
    }
    let mut merge_to = first_idx;
    while merge_to < covered.len() && covered[merge_to].0 <= hi {
        lo = lo.min(covered[merge_to].0);
        hi = hi.max(covered[merge_to].1);
        merge_to += 1;
    }
    if merge_from == merge_to {
        covered.insert(merge_from, (lo, hi));
    } else {
        covered[merge_from] = (lo, hi);
        if merge_to > merge_from + 1 {
            covered.drain(merge_from + 1..merge_to);
        }
    }
}

/// Drops or trims earlier copies in `queued` (ordered oldest-to-newest) whose
/// destination bytes `[at, at + len)` are overwritten by a later copy in the
/// same send. Every surviving copy is mutually disjoint in destination space,
/// writing the exact same final bytes with fewer `CopyBufferRegion` commands,
/// less PCIe bandwidth, and zero intra-batch overlap barriers.
///
/// `on_dropped` receives `(arena, pieces)` for any staging cuts whose entire
/// copy was elided so arena refcounts stay exact.
pub(super) fn elide_overwritten_copies<T>(
    queued: Vec<T>,
    info: impl Fn(&T) -> (u64, u64, Option<usize>, u32),
    mut slice: impl FnMut(&T, u64, u64, u32) -> T,
    mut on_dropped: impl FnMut(Option<usize>, u32),
) -> Vec<T> {
    if queued.len() <= 1 {
        return queued;
    }
    let mut covered: Vec<(u64, u64)> = Vec::with_capacity(queued.len().min(256));
    let mut out: Vec<T> = Vec::with_capacity(queued.len());
    for q in queued.into_iter().rev() {
        let (start, len, arena, mut pieces) = info(&q);
        if len == 0 {
            if pieces != 0 {
                on_dropped(arena, pieces);
            }
            continue;
        }
        let end = start + len;
        let i = covered.partition_point(|&(_, b)| b <= start);
        if covered.get(i).is_none_or(|&(a, _)| a >= end) {
            out.push(q);
            cover_insert(&mut covered, start, end, i);
            continue;
        }
        if covered[i].0 <= start && covered[i].1 >= end {
            if pieces != 0 {
                on_dropped(arena, pieces);
            }
            continue;
        }
        // Partially overlapped: emit only the uncovered sub-spans (in reverse
        // so the final `out.reverse()` restores ascending order) and transfer
        // `pieces` to the first emitted sub-span.
        let mut cursor = start;
        let mut j = i;
        let out_before = out.len();
        while j < covered.len() && covered[j].0 < end {
            let (ca, cb) = covered[j];
            if cursor < ca {
                out.push(slice(&q, cursor, ca - cursor, std::mem::take(&mut pieces)));
            }
            cursor = cursor.max(cb);
            j += 1;
        }
        if cursor < end {
            out.push(slice(&q, cursor, end - cursor, std::mem::take(&mut pieces)));
        }
        if out.len() > out_before + 1 {
            out[out_before..].reverse();
        }
        if pieces != 0 {
            on_dropped(arena, pieces);
        }
        cover_insert(&mut covered, start, end, i);
    }
    out.reverse();
    out
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
pub(super) fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)")
    });
}
