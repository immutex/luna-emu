use super::upcopy::{UPLOADED_PLACED, UPLOADED_UNFILLED};
use super::*;

/// Why a taken buffer's or a buffer object's bytes go up from title
/// memory.
#[derive(Clone, Copy)]
pub(crate) enum Upload {
    /// Its initial data, or a write lock closed before its copy was made
    /// (a buffer object: its first use).
    First,
    /// A write lock closed.
    Written,
    /// A readback object's CPU write, found at a lock's close
    /// (`crate::copyback`, which counts it).
    Readback,
}

/// Byte ranges of an [`OwnedSend`] packed into one staging cut.
pub(crate) enum OwnedSpans {
    /// One contiguous span: destination offset `at`, upload offset `offset`, `len` bytes.
    Single { at: u64, offset: u64, len: u64 },
    /// Multiple disjoint destination spans `(at, offset, len)` sharing one staging cut.
    Parts(Vec<(u64, u64, u64)>),
}

impl OwnedSpans {
    pub(crate) fn copy_count(&self) -> usize {
        match self {
            OwnedSpans::Single { .. } => 1,
            OwnedSpans::Parts(parts) => parts.len(),
        }
    }

    pub(crate) fn total_len(&self) -> u64 {
        match self {
            OwnedSpans::Single { len, .. } => *len,
            OwnedSpans::Parts(parts) => parts.iter().map(|&(_, _, len)| len).sum(),
        }
    }

    pub(crate) fn for_each(&self, mut f: impl FnMut(u64, u64, u64)) {
        match self {
            OwnedSpans::Single { at, offset, len } => f(*at, *offset, *len),
            OwnedSpans::Parts(parts) => {
                for &(at, offset, len) in parts {
                    f(at, offset, len);
                }
            }
        }
    }
}

/// An upload of title memory to a copy in the card's memory, waiting for
/// the next submission ([`owned_sends`]): the caller copies each span of
/// [`OwnedSend::spans`] from `upload` to `copy` ahead of the submission's
/// lists.
pub(crate) struct OwnedSend {
    pub(crate) copy: Arc<Shadow>,
    pub(crate) upload: ID3D12Resource,
    pub(crate) spans: OwnedSpans,
    /// The upload arena it was cut from (`crate::staging::Piece`); none for
    /// a buffer of its own, which the caller retires once it is on the queue.
    arena: Option<usize>,
}

impl OwnedSend {
    /// Whether `upload` is a buffer of its own (retired by the caller).
    pub(crate) fn own_buffer(&self) -> bool {
        self.arena.is_none()
    }
}

/// Minimum buffer-object size worth diffing against a CPU mirror.
pub(super) const BUFOBJ_DIFF_MIN: u64 = 256;
/// Maximum single buffer-object size mirrored for incremental diffing.
pub(super) const BUFOBJ_DIFF_MAX: u64 = 8 << 20;
/// Global RAM budget across all live dynamic buffer-object CPU mirrors.
pub(super) const BUFOBJ_MIRROR_BUDGET: u64 = 64 << 20;
/// Block size (bytes) for vectorized slice comparison and gap coalescing.
pub(super) const BUFOBJ_DIFF_BLOCK: usize = 256;
/// Maximum disjoint dirty spans before collapsing to one covering span.
pub(super) const BUFOBJ_MAX_SPANS: usize = 32;

pub(super) static BUFOBJ_MIRROR_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn try_reserve_mirror_in(counter: &AtomicU64, budget: u64, bytes: u64) -> bool {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            let next = cur.checked_add(bytes)?;
            (next <= budget).then_some(next)
        })
        .is_ok()
}

pub(super) fn try_reserve_bufobj_mirror_bytes(bytes: u64) -> bool {
    try_reserve_mirror_in(&BUFOBJ_MIRROR_BYTES, BUFOBJ_MIRROR_BUDGET, bytes)
}

pub(super) fn release_bufobj_mirror_bytes(bytes: u64) {
    BUFOBJ_MIRROR_BYTES.fetch_sub(bytes, Ordering::Relaxed);
}

pub(super) fn clear_bufobj_mirror(shadow: &Shadow) {
    if let Some(old) = shadow.bufobj_mirror.lock_or_poison().take() {
        release_bufobj_mirror_bytes(old.len() as u64);
    }
}

/// Computes sorted, disjoint, 256-byte-coalesced dirty byte spans `[a, b)`
/// where `prev` and `cur` differ. Returns an empty `out` when `prev == cur`.
/// If more than [`BUFOBJ_MAX_SPANS`] disjoint spans or >= 75% of the buffer
/// changed, collapses to a single covering span `(first.0, last.1)` so copy-queue
/// command overhead stays bounded.
pub(super) fn bufobj_dirty_spans(prev: &[u8], cur: &[u8], out: &mut Vec<(usize, usize)>) {
    debug_assert_eq!(prev.len(), cur.len());
    out.clear();
    if prev == cur {
        return;
    }
    let len = cur.len();
    let mut pos = 0usize;
    while pos < len {
        let end = (pos + BUFOBJ_DIFF_BLOCK).min(len);
        if prev[pos..end] != cur[pos..end] {
            if let Some(last) = out.last_mut()
                && pos <= last.1 + BUFOBJ_DIFF_BLOCK
            {
                last.1 = end;
            } else {
                out.push((pos, end));
            }
        }
        pos = end;
    }
    if out.len() > 1 {
        let dirty_bytes: usize = out.iter().map(|&(a, b)| b - a).sum();
        if out.len() > BUFOBJ_MAX_SPANS || dirty_bytes.saturating_mul(4) >= len.saturating_mul(3) {
            let first = out[0].0;
            let last = out[out.len() - 1].1;
            out.clear();
            out.push((first, last));
        }
    }
}

/// The uploads waiting, and the upload memory they are cut from.
pub(super) struct Sends {
    sends: Vec<OwnedSend>,
    staging: crate::staging::Staging,
}

pub(super) static OWNED_SENDS: Mutex<Sends> = Mutex::new(Sends {
    sends: Vec::new(),
    staging: crate::staging::Staging::new(
        "upload memory of buffer objects and taken buffers",
        crate::bufobj::upload_memory,
    ),
});

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match OWNED_SENDS.try_lock() {
        Ok(mut sends) => sends.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(
            arenas = released.len(),
            "buffer objects: released idle upload arenas"
        );
    }
}

/// Whether [`OWNED_SENDS`] may hold any (asked at every submission).
pub(super) static OWNED_WAITING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Uploads of taken buffers' bytes since the start, by [`Upload`]: count
/// and bytes each, then those that found no upload buffer.
pub(crate) static OWNED_UPLOADS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`OWNED_SENDS`] taken for a copy's first upload ([`Upload::First`]) by
/// [`lookup`], with the piece of upload memory cut for it: under the table's
/// write lock, before the copy is stored in the table and before that lock
/// is let go. The caller stores the copy, lets the table go and queues the
/// upload ([`owned_upload_held`]). Another thread finds the copy only once
/// the table is let go, so its next submission ([`owned_sends`]) waits for
/// this lock and takes the upload, and a close's upload of the copy
/// ([`object_written`], [`taken_written`], [`readback_written`]) queues
/// behind it, with later bytes. A submission asks first whether any upload
/// waits ([`owned_sends_waiting`]): told so here, before the table is let
/// go.
///
/// The piece is cut here, before anything is stored: `Err` where upload
/// memory must be made first. The caller then stores nothing, lets both
/// locks go, makes it ([`crate::staging::Want::make`]) and tries the store
/// again with it (`made`), so that the copy is never in the table while its
/// first upload is not queued and [`OWNED_SENDS`] is free. What of `made`
/// is not used stays in it, for the caller to drop with no lock held.
///
/// The one place the two locks nest, in this order. Nothing done under
/// [`OWNED_SENDS`] takes the table's lock, waits for a thread that holds
/// it, or makes memory on the host: the cut from upload memory made
/// already, the store of the copy with what goes with it (the buffer
/// object's first use, the readback's note of its copy, the staged views'
/// change: locks of their own, under which nothing else is taken), the
/// read of title memory (it does not wait for a change of the mapping,
/// `crate::safecopy::read`), and the counts' and checks' own locks. Its
/// cost: the table's write lock, which every recording thread's
/// find waits for, is held while this waits for an upload under way on
/// another thread (a cut and a read of title memory), at a copy's first use
/// only; this copy's own bytes are read with the table let go.
pub(super) fn first_sends(
    len: u64,
    made: &mut Option<crate::staging::Made>,
) -> Result<(std::sync::MutexGuard<'static, Sends>, crate::staging::Piece), crate::staging::Want> {
    let mut sends = OWNED_SENDS.lock_or_poison();
    let piece = sends.staging.cut_from(len, made)?;
    OWNED_WAITING.store(true, Ordering::Release);
    Ok((sends, piece))
}

/// The bytes of title memory under the copy `shadow` (a taken buffer's, a
/// buffer object's), now, into upload memory that goes to the copy on the
/// card ahead of the next submission's lists ([`owned_sends`];
/// `Host::small_send`). The piece is cut, the bytes read and the upload
/// queued in one section of [`OWNED_SENDS`]: a later upload holds later
/// bytes, whichever threads make them. Upload memory is made with the lock
/// let go (`crate::staging`): the submitting thread waits for this lock.
/// Flushes CPU Write-Combining buffers so direct `GPU_UPLOAD` writes are
/// visible to subsequent GPU submissions.
#[inline]
pub(super) fn wc_sfence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `SFENCE` is baseline SSE on x86-64 and only drains WC store buffers.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::Release);
}

/// Allocates a permanently CPU-mapped `D3D12_HEAP_TYPE_GPU_UPLOAD` UAV buffer
/// for CPU-written copies (`taken` / `bufobj`), preferring the 16 MiB
/// `ownedslab` sub-allocator for buffers <= 1 MiB and falling back to a
/// committed `GPU_UPLOAD` buffer for larger ones.
pub(super) fn direct_uav_copy(size: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    let host = host()?;
    if !host.gpu_upload_supported() || size == 0 {
        return None;
    }
    if let Some((heap, offset, needs_zero, placed)) = crate::ownedslab::place_gpu_upload(size)
        && let Some(buffer) = host
            .uav_buffer_from(&heap, offset, size)
            .filter(|buffer| crate::poolheap::hold(buffer, &heap))
        && let Some(ptr) = crate::host::Host::map_write_only(&buffer)
    {
        crate::ownedslab::attach(&buffer, placed);
        return Some((buffer, ptr, if needs_zero { size } else { 0 }));
    }
    let (buffer, ptr) = host.card_mapped_buffer_as(crate::hostmem::Pool::Copies, size, true)?;
    Some((buffer, ptr, 0))
}

/// Chunks of title memory zeroed whole where they could not be read
/// ([`read_title_piecewise`]), and their bytes: a substitute the caller
/// cannot tell from a genuinely zero page unless it is counted and said.
pub(crate) static UNREADABLE_CHUNKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static UNREADABLE_BYTES: AtomicU64 = AtomicU64::new(0);

fn note_unreadable_zeroed(bytes: u64) {
    let chunks = UNREADABLE_CHUNKS.fetch_add(1, Ordering::Relaxed) + 1;
    let total = UNREADABLE_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
    if chunks == 1 || chunks.is_multiple_of(1024) {
        tracing::warn!(
            chunks,
            bytes = total,
            "taken/buffer-object upload: title memory unreadable there, those bytes go up as zeros \
             (a readable prefix is kept; counted)"
        );
    }
}

/// Copies `[src, src + dst.len())` of title memory into `dst` in 64 KiB
/// chunks: a chunk that cannot be read goes up as zeros (counted,
/// [`note_unreadable_zeroed`]) and the readable rest keeps its bytes —
/// where the whole-range read failed on one page, the old `fill(0)`
/// erased every readable byte with it. False where any chunk failed.
pub(super) fn read_title_piecewise(src: u64, dst: &mut [u8]) -> bool {
    // The common case whole-range, one copy setup instead of per-chunk;
    // the piecewise loop below overwrites every chunk either way, so a
    // partial whole-range attempt leaves identical bytes behind it.
    if crate::safecopy::copy_known(src as *const u8, dst.as_mut_ptr(), dst.len())
        || crate::host::read_title(src as *const u8, dst)
    {
        return true;
    }
    const CHUNK: usize = 1 << 16;
    let mut all = true;
    for (i, chunk) in dst.chunks_mut(CHUNK).enumerate() {
        let at = src + (i * CHUNK) as u64;
        let ok = crate::safecopy::copy_known(at as *const u8, chunk.as_mut_ptr(), chunk.len())
            || crate::host::read_title(at as *const u8, chunk);
        if !ok {
            chunk.fill(0);
            note_unreadable_zeroed(chunk.len() as u64);
            all = false;
        }
    }
    all
}

/// Copies `[src, src + len)` from title memory into write-combined `dst`,
/// zeroing unreadable chunks. Parts inside foreign taken buffers are put to 0
/// after the copy (`regions::zero_foreign_taken`).
pub(super) fn copy_title_to_direct(src: u64, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: `dst` points to `len` writable bytes of mapped `GPU_UPLOAD` memory.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    let _ = read_title_piecewise(src, into);
    crate::regions::zero_foreign_taken(into, src as usize, src as usize);
}

/// Direct `GPU_UPLOAD` write for a non-readback `taken` or `bufobj` shadow:
/// bypasses `OWNED_SENDS`, staging arenas, and the COPY queue completely.
pub(super) fn owned_upload_direct(shadow: &Arc<Shadow>, why: Upload) {
    let len = shadow.len as usize;
    let dst = shadow.direct_data;
    match &shadow.uploaded {
        Some(object) => {
            let sent_why = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
            };
            #[cfg(feature = "diagnostics")]
            {
                let mut beside = vec![0u8; len];
                let _ = read_title_piecewise(shadow.start, &mut beside);
                crate::regions::zero_foreign_taken(
                    &mut beside,
                    shadow.start as usize,
                    shadow.start as usize,
                );
                // SAFETY: `dst` covers `len` writable bytes of mapped `GPU_UPLOAD` memory.
                unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), dst, len) };
                wc_sfence();
                crate::bufobj::sent(object, sent_why, &beside);
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                copy_title_to_direct(shadow.start, dst, len);
                wc_sfence();
                // SAFETY: `sent` ignores the slice in non-diagnostics builds.
                crate::bufobj::sent(object, sent_why, &[]);
            }
        }
        None => {
            copy_title_to_direct(shadow.start, dst, len);
            wc_sfence();
            if !matches!(why, Upload::Readback) {
                let i = why as usize * 2;
                OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                OWNED_UPLOADS[i + 1].fetch_add(shadow.len, Ordering::Relaxed);
            }
        }
    }
}

/// Incremental direct `GPU_UPLOAD` write for a `bufobj` shadow on `Upload::Written`:
/// diffs title memory against `shadow.bufobj_mirror` (under the per-shadow lock only,
/// never contending on `OWNED_SENDS`) and writes only dirty 256-byte spans straight to VRAM.
pub(super) fn owned_upload_direct_bufobj_written(
    shadow: &Arc<Shadow>,
    object: &Arc<crate::bufobj::Object>,
) {
    thread_local! {
        static DIRECT_DIFF: std::cell::RefCell<(Vec<u8>, Vec<(usize, usize)>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    let len = shadow.len as usize;
    let dst = shadow.direct_data;
    DIRECT_DIFF.with(|cell| {
        let (cur, spans) = &mut *cell.borrow_mut();
        cur.resize(len, 0);
        let readable = read_title_piecewise(shadow.start, cur);
        // Zeroed before the diff, so the mirror holds what the card holds
        // (unreadable chunks already read as zeros, counted there).
        crate::regions::zero_foreign_taken(
            &mut cur[..len],
            shadow.start as usize,
            shadow.start as usize,
        );
        let mut mirror = shadow.bufobj_mirror.lock_or_poison();
        let dirty_len: usize;
        if !readable {
            if let Some(old) = mirror.take() {
                release_bufobj_mirror_bytes(old.len() as u64);
            }
            // SAFETY: `dst` covers `len` writable bytes of mapped `GPU_UPLOAD`
            // memory; `cur` holds the readable bytes and zeros where title
            // memory could not be read.
            unsafe { std::ptr::copy_nonoverlapping(cur.as_ptr(), dst, len) };
            wc_sfence();
            dirty_len = len;
        } else if let Some(prev) = mirror.as_deref_mut().filter(|p| p.len() == len) {
            bufobj_dirty_spans(prev, cur, spans);
            if spans.is_empty() {
                dirty_len = 0;
            } else {
                let mut bytes = 0usize;
                for &(a, b) in spans.iter() {
                    let n = b - a;
                    prev[a..b].copy_from_slice(&cur[a..b]);
                    // SAFETY: `a < b <= len`, within mapped `GPU_UPLOAD` buffer `dst`.
                    unsafe { std::ptr::copy_nonoverlapping(cur.as_ptr().add(a), dst.add(a), n) };
                    bytes += n;
                }
                wc_sfence();
                dirty_len = bytes;
            }
        } else {
            // SAFETY: `dst` covers `len` writable bytes of mapped `GPU_UPLOAD` memory.
            unsafe { std::ptr::copy_nonoverlapping(cur.as_ptr(), dst, len) };
            wc_sfence();
            if let Some(old) = mirror.take() {
                release_bufobj_mirror_bytes(old.len() as u64);
            }
            if try_reserve_bufobj_mirror_bytes(len as u64) {
                *mirror = Some(cur.clone());
            }
            dirty_len = len;
        }
        drop(mirror);
        crate::bufobj::sent_partial(object, cur, dirty_len as u64);
        if cur.capacity() > (4 << 20)
            || (cur.capacity() > (1 << 20) && len.saturating_mul(4) < cur.capacity())
        {
            cur.clear();
            cur.shrink_to_fit();
        }
    });
}

pub(super) fn owned_upload(shadow: &Arc<Shadow>, why: Upload) {
    if !shadow.direct_data.is_null() && shadow.readback.is_none() {
        if matches!(why, Upload::Written)
            && let Some(object) = &shadow.uploaded
        {
            if object.in_class() && (BUFOBJ_DIFF_MIN..=BUFOBJ_DIFF_MAX).contains(&shadow.len) {
                owned_upload_direct_bufobj_written(shadow, object);
                return;
            }
            clear_bufobj_mirror(shadow);
        }
        owned_upload_direct(shadow, why);
        return;
    }
    if matches!(why, Upload::Written)
        && let Some(object) = &shadow.uploaded
    {
        if object.in_class() && (BUFOBJ_DIFF_MIN..=BUFOBJ_DIFF_MAX).contains(&shadow.len) {
            owned_upload_bufobj_written(shadow, object);
            return;
        }
        clear_bufobj_mirror(shadow);
    }
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock_or_poison();
        match sends.staging.cut_from(shadow.len, &mut made) {
            Ok(piece) => {
                owned_upload_held(sends, piece, shadow, why);
                // (Made for another length: dropped unlocked.)
                drop(made);
                return;
            }
            Err(want) => {
                drop(sends);
                drop(made.take());
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload(shadow, why);
                        return;
                    }
                }
            }
        }
    }
}

/// Incremental upload for a GPU-read-only `bufobj` shadow on `Upload::Written`.
///
/// The first `Upload::Written` after `Upload::First` uploads the full buffer
/// and lazily caches a CPU mirror under the global [`BUFOBJ_MIRROR_BUDGET`].
/// Subsequent `Upload::Written` calls diff current title memory against the
/// mirror in 256-byte blocks and queue only modified byte spans (skipping the
/// upload completely when zero bytes changed). Both the mirror update and the
/// `OWNED_SENDS` push happen under the same `OWNED_SENDS` lock section, so
/// concurrent uploads remain strictly ordered. Any read or staging failure
/// clears the mirror so the next upload falls back to a full resync.
pub(super) fn owned_upload_bufobj_written(
    shadow: &Arc<Shadow>,
    object: &Arc<crate::bufobj::Object>,
) {
    thread_local! {
        static DIFF_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<(usize, usize)>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    let len = shadow.len as usize;
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock_or_poison();
        let outcome = DIFF_SCRATCH.with(|cell| {
            let (cur, spans) = &mut *cell.borrow_mut();
            cur.resize(len, 0);
            let readable = read_title_piecewise(shadow.start, cur);
            // Unreadable chunks already read as zeros (counted there);
            // foreign taken parts are zeroed either way.
            crate::regions::zero_foreign_taken(
                &mut cur[..len],
                shadow.start as usize,
                shadow.start as usize,
            );
            let mut mirror = shadow.bufobj_mirror.lock_or_poison();
            if !readable {
                // `cur` keeps its readable bytes (zeros only where title
                // memory could not be read); the mirror goes, so the next
                // readable close resyncs whole.
                if let Some(old) = mirror.take() {
                    release_bufobj_mirror_bytes(old.len() as u64);
                }
                spans.clear();
                spans.push((0, len));
            } else if let Some(prev) = mirror.as_deref()
                && prev.len() == len
            {
                bufobj_dirty_spans(prev, cur, spans);
                if spans.is_empty() {
                    crate::bufobj::sent_partial(object, cur, 0);
                    if cur.capacity() > (4 << 20)
                        || (cur.capacity() > (1 << 20) && len.saturating_mul(4) < cur.capacity())
                    {
                        cur.clear();
                        cur.shrink_to_fit();
                    }
                    return Ok(false);
                }
            } else {
                spans.clear();
                spans.push((0, len));
            }
            let dirty_len: usize = spans.iter().map(|&(a, b)| b - a).sum();
            let piece = match sends.staging.cut_from(dirty_len as u64, &mut made) {
                Ok(piece) => piece,
                Err(want) => return Err(want),
            };
            let crate::staging::Piece {
                buffer: upload,
                offset,
                data,
                arena,
            } = piece;
            // SAFETY: `data` points to mapped upload memory of at least `dirty_len` bytes.
            let into = unsafe { std::slice::from_raw_parts_mut(data, dirty_len) };
            let mut cursor = 0usize;
            if readable {
                if let Some(prev) = mirror.as_deref_mut().filter(|p| p.len() == len) {
                    for &(a, b) in spans.iter() {
                        let n = b - a;
                        prev[a..b].copy_from_slice(&cur[a..b]);
                        into[cursor..cursor + n].copy_from_slice(&cur[a..b]);
                        cursor += n;
                    }
                } else {
                    into.copy_from_slice(cur);
                    if let Some(old) = mirror.take() {
                        release_bufobj_mirror_bytes(old.len() as u64);
                    }
                    if try_reserve_bufobj_mirror_bytes(len as u64) {
                        *mirror = Some(cur.clone());
                    }
                }
            } else {
                into.copy_from_slice(cur);
            }
            let owned_spans = if spans.len() == 1 {
                OwnedSpans::Single {
                    at: spans[0].0 as u64,
                    offset,
                    len: dirty_len as u64,
                }
            } else {
                let mut parts = Vec::with_capacity(spans.len());
                let mut off = offset;
                for &(a, b) in spans.iter() {
                    let n = (b - a) as u64;
                    parts.push((a as u64, off, n));
                    off += n;
                }
                OwnedSpans::Parts(parts)
            };
            crate::bufobj::sent_partial(object, cur, dirty_len as u64);
            sends.sends.push(OwnedSend {
                copy: shadow.clone(),
                upload,
                spans: owned_spans,
                arena,
            });
            OWNED_WAITING.store(true, Ordering::Release);
            if cur.capacity() > (4 << 20)
                || (cur.capacity() > (1 << 20) && len.saturating_mul(4) < cur.capacity())
            {
                cur.clear();
                cur.shrink_to_fit();
            }
            Ok(true)
        });
        match outcome {
            Ok(_) => {
                drop(sends);
                drop(made);
                return;
            }
            Err(want) => {
                drop(sends);
                drop(made.take());
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        clear_bufobj_mirror(shadow);
                        no_upload(shadow, Upload::Written);
                        return;
                    }
                }
            }
        }
    }
}

/// Placed copies whose failed first upload was zero-filled on the GPU
/// ([`no_upload`]).
pub(crate) static ZEROED_NO_UPLOAD: AtomicU64 = AtomicU64::new(0);

/// No upload memory could be made for the copy `shadow`'s upload: its bytes
/// did not go up (counted; said once). A placed copy (`Shadow::uploaded_copy`)
/// whose first upload this was holds whatever its piece held — a former
/// buffer's bytes, which shaders would read as this buffer's data — so a
/// GPU zero-fill is queued over it (the owned-slab zero source is 1 MiB,
/// hence the chunks); a later upload queues behind it in the same sends.
/// A failed later upload keeps the bytes already up instead.
pub(super) fn no_upload(shadow: &Arc<Shadow>, why: Upload) {
    if shadow.uploaded.is_some() {
        crate::bufobj::no_upload();
        if matches!(why, Upload::First) && UPLOADED_PLACED.load(Ordering::Relaxed) {
            let mut at = 0u64;
            while at < shadow.len {
                let len = (shadow.len - at).min(1 << 20);
                crate::ownedslab::queue_zero_range(&shadow.buffer, at, len);
                at += len;
            }
            ZEROED_NO_UPLOAD.fetch_add(1, Ordering::Relaxed);
        } else if UPLOADED_PLACED.load(Ordering::Relaxed)
            && !UPLOADED_UNFILLED.swap(true, Ordering::Relaxed)
        {
            tracing::error!(
                start = format_args!("{:#x}", shadow.start),
                len = shadow.len,
                "buffer objects: an uploaded copy got no first upload, no upload memory; if it is placed its bytes \
                 are a former buffer's, not zeros (said once)"
            );
        }
    } else if OWNED_UPLOADS[4].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{:#x}", shadow.start),
            len = shadow.len,
            "taken buffer: its bytes could not go up to its copy, no upload buffer"
        );
    }
}

/// [`owned_upload`] with [`OWNED_SENDS`] held already (`sends`) and the
/// piece of upload memory cut in that same section (`piece`, of
/// `shadow.len` bytes at least).
pub(super) fn owned_upload_held(
    mut sends: std::sync::MutexGuard<'static, Sends>,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
    why: Upload,
) {
    let len = shadow.len;
    let crate::staging::Piece {
        buffer: upload,
        offset,
        data,
        arena,
    } = piece;
    // SAFETY: the upload memory's mapping, `len` bytes at least.
    let into = unsafe { std::slice::from_raw_parts_mut(data, len as usize) };
    match &shadow.uploaded {
        Some(object) => {
            let why = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
            };
            // Diagnostics builds' check hashes what goes up: read beside,
            // not from the upload memory (write-combined).
            #[cfg(feature = "diagnostics")]
            {
                let mut beside = vec![0u8; len as usize];
                let _ = read_title_piecewise(shadow.start, &mut beside);
                crate::regions::zero_foreign_taken(
                    &mut beside,
                    shadow.start as usize,
                    shadow.start as usize,
                );
                into.copy_from_slice(&beside);
                crate::bufobj::sent(object, why, &beside);
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                let _ = read_title_piecewise(shadow.start, into);
                crate::regions::zero_foreign_taken(
                    into,
                    shadow.start as usize,
                    shadow.start as usize,
                );
                crate::bufobj::sent(object, why, into);
            }
        }
        None => {
            // A readback object: what goes up is what the layer left on the
            // card, hashed beside (the upload memory is write-combined).
            if let Some(rb) = &shadow.readback {
                let mut beside = vec![0u8; len as usize];
                let _ = read_title_piecewise(shadow.start, &mut beside);
                crate::regions::zero_foreign_taken(
                    &mut beside,
                    shadow.start as usize,
                    shadow.start as usize,
                );
                into.copy_from_slice(&beside);
                crate::copyback::readbacks::sent_up(rb, &beside);
            } else {
                // Unreadable chunks read as zeros (counted piecewise).
                let _ = read_title_piecewise(shadow.start, into);
                crate::regions::zero_foreign_taken(
                    into,
                    shadow.start as usize,
                    shadow.start as usize,
                );
            }
            if !matches!(why, Upload::Readback) {
                let i = why as usize * 2;
                OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                OWNED_UPLOADS[i + 1].fetch_add(len, Ordering::Relaxed);
            }
        }
    }
    sends.sends.push(OwnedSend {
        copy: shadow.clone(),
        upload,
        spans: OwnedSpans::Single { at: 0, offset, len },
        arena,
    });
    OWNED_WAITING.store(true, Ordering::Release);
}

/// Whether uploads of taken buffers or buffer objects wait for a
/// submission ([`owned_sends`]).
pub(crate) fn owned_sends_waiting() -> bool {
    OWNED_WAITING.load(Ordering::Acquire)
}

/// The uploads waiting, in the order they were made, taken by submission
/// `number`: the caller copies each ahead of the submission's lists and
/// retires the upload buffers of their own once they are on the queue. The
/// arenas they were cut from are used again once that submission has
/// finished.
pub(crate) fn owned_sends(number: u64) -> Vec<OwnedSend> {
    let mut s = OWNED_SENDS.lock_or_poison();
    OWNED_WAITING.store(false, Ordering::Release);
    let sends = std::mem::take(&mut s.sends);
    for send in &sends {
        s.staging.taken(send.arena, number);
    }
    sends
}
