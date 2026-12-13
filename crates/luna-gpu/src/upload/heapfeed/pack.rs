use super::events::*;
use super::feed::*;
use super::fill::*;
use super::reporting::*;
use super::*;

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
pub(super) fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Trims `pending` spans against `cards_own`, elides overwritten earlier bytes
/// so every surviving span is strictly disjoint, sorts them by destination
/// offset `at`, and groups adjacent spans (gap == 0, or gap <= `GAP_MOST`
/// outside `cards_own`, within `max_block` bytes) into contiguous [`Block`]s.
pub(super) fn coalesce_pending_blocks(
    pending: Vec<Pending>,
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_block: u64,
    max_gap: u64,
) -> (Vec<Pending>, Vec<Block>) {
    let mut trimmed = Vec::with_capacity(pending.len());
    for p in pending {
        if p.len == 0 {
            continue;
        }
        let from = heap_start + p.at as usize;
        let to = from + p.len as usize;
        if disjoint(from, to, cards_own) {
            trimmed.push(p);
            continue;
        }
        for (a, b) in copy_parts(p.at, p.len, heap_start, cards_own) {
            let delta = a - p.at as usize;
            trimmed.push(Pending {
                at: a as u64,
                len: (b - a) as u64,
                slab_off: p.slab_off + delta,
            });
        }
    }
    let mut spans = elide_overwritten_copies(
        trimmed,
        |p| (p.at, p.len, None, 0),
        |p, new_at, new_len, _| Pending {
            at: new_at,
            len: new_len,
            slab_off: p.slab_off + (new_at - p.at) as usize,
        },
        |_, _| {},
    );
    spans.sort_unstable_by_key(|p| p.at);
    let blocks = group_sorted_spans(&spans, heap_start, cards_own, max_block, max_gap);
    (spans, blocks)
}

/// Groups strictly disjoint, ascending-sorted [`Pending`] spans into contiguous
/// [`Block`]s, merging strictly touching spans (`gap == 0`) and bridging gaps
/// of at most `max_gap` bytes (outside `cards_own`, so the gap's live title
/// bytes pack fills at send time never overwrite card-owned ranges), up to
/// `max_block` bytes per block and [`MAX_BRIDGED_GAP_BYTES`] bridged in all;
/// narrow gaps (<= 64 B) reserve the top quarter of that budget so pools of
/// small writes are not starved by a few wide bridges.
pub(super) fn group_sorted_spans(
    spans: &[Pending],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_block: u64,
    max_gap: u64,
) -> Vec<Block> {
    let mut blocks: Vec<Block> = Vec::with_capacity(spans.len().min(256));
    let mut bridged_total: u64 = 0;
    let mut bridged_large: u64 = 0;
    let large_budget = MAX_BRIDGED_GAP_BYTES * 3 / 4;
    for (idx, &s) in spans.iter().enumerate() {
        if let Some(cur) = blocks.last_mut() {
            let cur_end = cur.at + cur.len;
            let gap = s.at - cur_end;
            let merged_len = (s.at + s.len) - cur.at;
            let bridge = gap > 0
                && max_gap > 0
                && gap <= max_gap
                && merged_len <= max_block
                && disjoint(
                    heap_start + cur_end as usize,
                    heap_start + s.at as usize,
                    cards_own,
                )
                && bridged_total + gap <= MAX_BRIDGED_GAP_BYTES
                && (gap <= 64 || bridged_large + gap <= large_budget);
            if (gap == 0 && merged_len <= max_block) || bridge {
                if bridge {
                    bridged_total += gap;
                    if gap > 64 {
                        bridged_large += gap;
                    }
                }
                cur.len = merged_len;
                cur.span_end = idx + 1;
                continue;
            }
        }
        blocks.push(Block {
            at: s.at,
            len: s.len,
            span_start: idx,
            span_end: idx + 1,
        });
    }
    blocks
}

/// Drains direct (`fill`) and deferred (`written`) copies, coalesces deferred
/// spans into contiguous staging blocks unlocked, allocates one contiguous
/// staging cut per block, and packs all bytes sequentially into upload memory.
pub(super) fn drain_and_pack(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let (mut direct, pending, slab, buffer, heap_start, mut cards_own, mut own_gen) = {
        let mut feed = feed();
        // Heapless with work queued would lose that work below (the queued
        // and pending spans are drained before the heap is asked for), so
        // it is refused here consuming nothing, QUEUED standing for the
        // next take. Unreachable today: work is announced only behind an
        // installed heap (`fill` installs it first; `written` asks for it
        // and announces nothing without it) — the check keeps a broken
        // invariant from becoming lost copies.
        if feed.heap.is_none() && !(feed.queued.is_empty() && feed.pending.is_empty()) {
            return None;
        }
        QUEUED.store(false, Ordering::Release);
        if feed.queued.is_empty() && feed.pending.is_empty() {
            return None;
        }
        let direct = if feed.queued.is_empty() {
            Vec::new()
        } else {
            let q = feed.trim_queued(number);
            take_queued_pieces(
                &q,
                |q| (q.arena, q.pieces),
                |arena| feed.staging.taken(arena, number),
            );
            q
        };
        let mut pending = std::mem::take(&mut feed.spare_pending);
        pending.clear();
        std::mem::swap(&mut feed.pending, &mut pending);
        let mut slab = std::mem::take(&mut feed.spare_slab);
        slab.clear();
        std::mem::swap(&mut feed.slab, &mut slab);
        // Proven above: nonempty work passed the heapless check, and the
        // empty case returned already — a heap is installed here.
        let Some(heap) = &feed.heap else {
            unreachable!("drain_and_pack: work queued with no heap installed");
        };
        (
            direct,
            pending,
            slab,
            heap.shadow.buffer.clone(),
            heap.start,
            feed.cards_own.clone(),
            feed.cards_own_gen,
        )
    };

    if !pending.is_empty() {
        let max_gap = if coalesce_on() { COALESCE_GAP } else { 0 };
        let (mut spans, mut blocks) = coalesce_pending_blocks(
            pending,
            heap_start,
            &cards_own,
            crate::staging::ARENA_PIECE_MOST,
            max_gap,
        );

        // Allocate one contiguous staging cut per block and immediately mark it
        // taken by `number` under `FEED` so the slice is exclusively ours while
        // we copy bytes unlocked below.
        let mut allocated: Vec<(Block, Piece)> = Vec::with_capacity(blocks.len());
        let mut next_block = 0usize;
        let mut made: Option<Made> = None;
        while next_block < blocks.len() {
            let mut wanted: Option<Want> = None;
            {
                let mut feed = feed();
                if feed.cards_own_gen != own_gen {
                    cards_own.clear();
                    cards_own.extend_from_slice(&feed.cards_own);
                    own_gen = feed.cards_own_gen;
                    if next_block == 0 {
                        let rebuilt = std::mem::take(&mut spans);
                        (spans, blocks) = coalesce_pending_blocks(
                            rebuilt,
                            heap_start,
                            &cards_own,
                            crate::staging::ARENA_PIECE_MOST,
                            max_gap,
                        );
                    } else {
                        let rem_start = blocks[next_block].span_start;
                        let tail = spans.split_off(rem_start);
                        let (tail_spans, mut tail_blocks) = coalesce_pending_blocks(
                            tail,
                            heap_start,
                            &cards_own,
                            crate::staging::ARENA_PIECE_MOST,
                            max_gap,
                        );
                        let base = spans.len();
                        spans.extend(tail_spans);
                        for tb in &mut tail_blocks {
                            tb.span_start += base;
                            tb.span_end += base;
                        }
                        blocks.truncate(next_block);
                        blocks.extend(tail_blocks);
                    }
                }
                while next_block < blocks.len() {
                    let b = blocks[next_block];
                    match feed.staging.cut_from(b.len, &mut made) {
                        Ok(piece) => {
                            feed.staging.taken(piece.arena, number);
                            allocated.push((b, piece));
                            next_block += 1;
                        }
                        Err(want) => {
                            wanted = Some(want);
                            break;
                        }
                    }
                }
            }
            drop(made.take());
            if let Some(want) = wanted {
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload_memory();
                        break;
                    }
                }
            }
        }
        drop(made);

        pack_slice_entries(&allocated, |(b, p)| (*b, p.data), &spans, &slab, heap_start);

        // Upload memory ran out (`make` refused) with blocks unallocated:
        // their spans were already drained from the feed, so put them back
        // ahead of whatever announced since (chronological order preserved:
        // their slab bytes are prepended to the feed's slab and offsets
        // remapped), for the next send to retry.
        if next_block < blocks.len() {
            let rem_start = blocks[next_block].span_start;
            let remaining: Vec<Pending> = spans[rem_start..].to_vec();
            if !remaining.is_empty() {
                let min_off = remaining
                    .iter()
                    .map(|p| p.slab_off)
                    .min()
                    .unwrap_or(slab.len());
                let mut feed = feed();
                let base = feed.slab.len();
                feed.slab.extend_from_slice(&slab[min_off..]);
                let mut requeued: Vec<Pending> = remaining
                    .into_iter()
                    .map(|p| Pending {
                        slab_off: base + (p.slab_off - min_off),
                        ..p
                    })
                    .collect();
                let newer = std::mem::take(&mut feed.pending);
                feed.pending.append(&mut requeued);
                feed.pending.extend(newer);
                QUEUED.store(true, Ordering::Release);
            }
        }

        direct.reserve(allocated.len());
        for (block, piece) in allocated {
            direct.push(Queued {
                buffer: piece.buffer,
                offset: piece.offset,
                arena: piece.arena,
                at: block.at,
                len: block.len,
                pieces: 0,
            });
        }

        // Recycle slab and span storage for zero steady-state allocations.
        let mut recycle_pending = spans;
        recycle_pending.clear();
        let mut recycle_slab = slab;
        recycle_slab.clear();
        if recycle_slab.capacity() > SLAB_KEEP_CAP {
            recycle_slab.shrink_to(SLAB_KEEP_CAP);
        }
        let mut feed = feed();
        if recycle_pending.capacity() > feed.spare_pending.capacity() {
            feed.spare_pending = recycle_pending;
        }
        if recycle_slab.capacity() > feed.spare_slab.capacity() {
            feed.spare_slab = recycle_slab;
        }
    } else if slab.capacity() > 0 {
        let mut recycle_slab = slab;
        recycle_slab.clear();
        if recycle_slab.capacity() > SLAB_KEEP_CAP {
            recycle_slab.shrink_to(SLAB_KEEP_CAP);
        }
        let mut feed = feed();
        if recycle_slab.capacity() > feed.spare_slab.capacity() {
            feed.spare_slab = recycle_slab;
        }
    }

    if direct.is_empty() {
        return None;
    }
    if crate::cardzones::times() {
        lie(&direct);
    }
    Some((direct, buffer))
}

/// Minimum block count and byte volume before fanning Write-Combined staging
/// fills across the `shadow::wide_run` worker pool.
pub(super) const PARALLEL_PACK_MIN_BLOCKS: usize = 8;
pub(super) const PARALLEL_PACK_MIN_BYTES: u64 = 1 << 20;
pub(super) const PARALLEL_PACK_TARGET_CHUNK_BYTES: u64 = 1 << 20;

#[inline]
pub(super) fn pack_one_block(
    block: Block,
    dst_base: *mut u8,
    spans: &[Pending],
    slab: &[u8],
    heap_start: usize,
) {
    let mut cursor = block.at;
    for s in &spans[block.span_start..block.span_end] {
        if s.at > cursor {
            let gap = (s.at - cursor) as usize;
            // SAFETY: `cursor - block.at + gap <= block.len`, inside this staging slice.
            let dst = unsafe { dst_base.add((cursor - block.at) as usize) };
            take(heap_start + cursor as usize, dst, gap);
        }
        let len = s.len as usize;
        // SAFETY: `s.at - block.at + len <= block.len` and `s.slab_off + len <= slab.len`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                slab.as_ptr().add(s.slab_off),
                dst_base.add((s.at - block.at) as usize),
                len,
            );
        }
        cursor = s.at + s.len;
    }
}

/// Copies every pending span into its exclusively owned staging slice,
/// fanning multi-block Write-Combined fills across `shadow::wide_run` when
/// `entries.len() >= 8 && total_bytes >= 1 MiB`.
pub(super) fn pack_slice_entries<T: 'static>(
    entries: &[T],
    extract: fn(&T) -> (Block, *mut u8),
    spans: &[Pending],
    slab: &[u8],
    heap_start: usize,
) {
    let total_bytes: u64 = entries.iter().map(|e| extract(e).0.len).sum();
    if entries.len() < PARALLEL_PACK_MIN_BLOCKS || total_bytes < PARALLEL_PACK_MIN_BYTES {
        for e in entries {
            let (block, dst) = extract(e);
            pack_one_block(block, dst, spans, slab, heap_start);
        }
        return;
    }

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    let mut chunk_bytes = 0u64;
    for (i, e) in entries.iter().enumerate() {
        chunk_bytes += extract(e).0.len;
        if chunk_bytes >= PARALLEL_PACK_TARGET_CHUNK_BYTES && i + 1 < entries.len() {
            ranges.push((start, i + 1));
            start = i + 1;
            chunk_bytes = 0;
        }
    }
    if start < entries.len() {
        ranges.push((start, entries.len()));
    }
    if ranges.len() <= 1 {
        for e in entries {
            let (block, dst) = extract(e);
            pack_one_block(block, dst, spans, slab, heap_start);
        }
        return;
    }

    let entries_ptr = entries.as_ptr() as usize;
    let spans_ptr = spans.as_ptr() as usize;
    let spans_len = spans.len();
    let slab_ptr = slab.as_ptr() as usize;
    let slab_len = slab.len();

    let jobs: Vec<Box<dyn FnOnce() + Send>> = ranges
        .into_iter()
        .map(|(lo, hi)| {
            Box::new(move || {
                // SAFETY: `wide_run` completes every job before returning,
                // while `entries`, `spans`, `slab`, and every exclusively owned
                // destination slice remain alive and disjoint.
                let slice = unsafe {
                    std::slice::from_raw_parts((entries_ptr as *const T).add(lo), hi - lo)
                };
                let slice_spans =
                    unsafe { std::slice::from_raw_parts(spans_ptr as *const Pending, spans_len) };
                let slice_slab =
                    unsafe { std::slice::from_raw_parts(slab_ptr as *const u8, slab_len) };
                for e in slice {
                    let (block, dst) = extract(e);
                    pack_one_block(block, dst, slice_spans, slice_slab, heap_start);
                }
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(jobs);
}

/// Drains queued fed-heap copies for submission `number` so `Host::submit`
/// can batch them with disjoint `small_and_heap_send` copies in one `copy_send_refs` call.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    drain_and_pack(number)
}
