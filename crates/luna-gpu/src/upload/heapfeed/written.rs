use super::events::*;
use super::feed::*;
use super::fill::*;
use super::*;

/// The heap's title range in stripes of `1 << STRIPE_SHIFT` bytes, each
/// taken by the stripe lock its number modulo [`STRIPES`] names
/// (upstream #5696 commit `93e3508f`). The direct path writes each
/// stripe's piece holding only that stripe's lock, where it previously
/// held the `CARDS_OWN` read lock for the whole announcement — two
/// concurrent announcements of the same bytes could interleave their
/// copies (the later one's earlier bytes under the earlier one's later
/// bytes). With the stripe lock, each piece reads its bytes from title
/// memory and writes them with the lock held, so of two announcements
/// of the same bytes the one that writes them last read them last, as
/// under the feed's lock; announcements of other bytes write at once.
const STRIPE_SHIFT: u32 = 16;
const STRIPES: usize = 256;

/// The stripe locks: [`written`]'s direct path takes the lock of each
/// 64 KiB stripe it writes; [`cards_own`] takes them all, in rising
/// order, before it changes the card's own ranges. Lock order is
/// stripes -> `CARDS_OWN` -> the feed's lock.
static STRIPE_LOCKS: [std::sync::Mutex<()>; STRIPES] =
    [const { std::sync::Mutex::new(()) }; STRIPES];

/// `[from, to)` cut at the stripes' bounds, in order: each piece's stripe
/// lock (its index in [`STRIPE_LOCKS`]) and the piece.
fn stripe_spans(from: usize, to: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut at = from;
    std::iter::from_fn(move || {
        if at >= to {
            return None;
        }
        let stripe = at >> STRIPE_SHIFT;
        let till = ((stripe + 1) << STRIPE_SHIFT).min(to);
        let span = (stripe % STRIPES, at, till);
        at = till;
        Some(span)
    })
}

/// Every stripe lock, taken in rising order.
fn lock_stripes() -> Vec<std::sync::MutexGuard<'static, ()>> {
    STRIPE_LOCKS
        .iter()
        .map(|lock| lock.lock().unwrap_or_else(|e| e.into_inner()))
        .collect()
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Load `RANGE[1]` (Acquire) before `RANGE[0]` and `DIRECT` so any non-zero
    // `stop` observes the published heap start and direct-mapped pointer.
    let stop = RANGE[1].load(Ordering::Acquire) as usize;
    if stop != 0 {
        let start = RANGE[0].load(Ordering::Acquire) as usize;
        if address >= stop || end <= start {
            return;
        }
        let direct = DIRECT.load(Ordering::Acquire);
        if direct != 0 {
            let (from, to) = (address.max(start), end.min(stop));
            if from < to {
                let direct = direct as *mut u8;
                // With the check (diagnostics), the model is updated under
                // the feed's lock per piece, as before: the whole
                // announcement under the `CARDS_OWN` read lock. Without
                // it, stripe by stripe ([`STRIPE_LOCKS`]): each stripe's
                // piece is cut from the card's own ranges as they are
                // under that stripe's lock (re-read per stripe, so a
                // concurrent `cards_own` — which takes every stripe
                // first — cannot slip a piece past), read from title
                // memory and written with the lock held.
                #[cfg(feature = "diagnostics")]
                let checked = check_on();
                #[cfg(not(feature = "diagnostics"))]
                let checked = false;
                let mut kept = 0usize;
                if checked {
                    let own = CARDS_OWN.read_or_poison();
                    let pieces: OutsidePieces = crate::regions::gaps(from, to, &own).collect();
                    for (a, b) in pieces {
                        let n = b - a;
                        // SAFETY: `start <= a < b <= stop`, inside the permanently mapped
                        // `GPU_UPLOAD` fed-heap buffer held for the run by `FED`.
                        let dst = unsafe { direct.add(a - start) };
                        take(a, dst, n);
                        kept += n;
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, n as u64);
                        #[cfg(feature = "diagnostics")]
                        {
                            let mut feed = feed();
                            if let Some(model) = feed.model.as_mut() {
                                // SAFETY: `a - start + n <= end - start == model.len()`.
                                take(a, unsafe { model.as_mut_ptr().add(a - start) }, n);
                            }
                            if let Feed {
                                follow,
                                model: Some(model),
                                ..
                            } = &mut *feed
                            {
                                follow.stated(a, b, event, model, start);
                            }
                        }
                    }
                    drop(own);
                } else {
                    for (stripe, at, till) in stripe_spans(from, to) {
                        let _lock = STRIPE_LOCKS[stripe]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let own = CARDS_OWN.read_or_poison();
                        let pieces: OutsidePieces = crate::regions::gaps(at, till, &own).collect();
                        for (a, b) in pieces {
                            let n = b - a;
                            // SAFETY: `start <= a < b <= stop`, inside the permanently
                            // mapped `GPU_UPLOAD` fed-heap buffer held for the run.
                            let dst = unsafe { direct.add(a - start) };
                            take(a, dst, n);
                            kept += n;
                            count(2 * event as usize, 1);
                            count(2 * event as usize + 1, n as u64);
                        }
                        drop(own);
                    }
                }
                if kept > 0 {
                    wc_sfence();
                }
                let passed = to - from;
                if kept < passed {
                    count(REFUSED, 1);
                    count(REFUSED + 1, (passed - kept) as u64);
                }
            }
            return;
        }
    }
    let mut feed = feed();
    let held = std::time::Instant::now();
    let Some(heap) = &feed.heap else {
        drop(feed);
        count(DROPPED, 1);
        count(DROPPED + 1, len as u64);
        return;
    };
    let heap_end = heap.end;
    let (start, from, to) = (heap.start, address.max(heap.start), end.min(heap_end));
    let mut made: Option<Made> = None;
    if from < to {
        let pieces: OutsidePieces = crate::regions::gaps(from, to, &feed.cards_own).collect();
        let mut kept = 0;
        for (a, b) in pieces {
            let n = b - a;
            // Snapshot-and-coalesce while the buffered metadata and scratch
            // stay under their caps; past them (or with coalescing off) the
            // piece stages immediately (`queue`, as `fill` does), so the
            // snapshot never grows without bound between sends.
            let mut queued_now = false;
            if coalesce_on() && !pending_over_cap(feed.pending.len(), feed.slab.len(), n) {
                feed.stage_pending(start, a, b);
                queued_now = true;
            } else {
                loop {
                    match feed.queue(start, heap_end, a, b, &mut made) {
                        Ok(()) => {
                            queued_now = true;
                            break;
                        }
                        Err(want) => {
                            drop(feed);
                            drop(made.take());
                            match want.make() {
                                Some(m) => {
                                    made = Some(m);
                                    feed = super::feed::feed();
                                }
                                None => {
                                    no_upload_memory();
                                    feed = super::feed::feed();
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if queued_now {
                kept += n;
                count(2 * event as usize, 1);
                count(2 * event as usize + 1, n as u64);
                // With the check: the differing runs this covers are stated.
                #[cfg(feature = "diagnostics")]
                if let Feed {
                    follow,
                    model: Some(model),
                    ..
                } = &mut *feed
                {
                    follow.stated(a, b, event, model, start);
                }
            }
        }
        let passed = to - from;
        if kept < passed {
            count(REFUSED, 1);
            count(REFUSED + 1, (passed - kept) as u64);
        }
    }
    drop(feed);
    drop(made);
    count(HELD_US, held.elapsed().as_micros() as u64);
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let end = RANGE[1].load(Ordering::Acquire) as usize;
    if end != 0 {
        let start = RANGE[0].load(Ordering::Acquire) as usize;
        if at < end && at.saturating_add(len) > start {
            written(at, len, Event::Layer);
        }
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    // Every stripe first: no direct announcement is writing while the
    // ranges change ([`STRIPE_LOCKS`]; taken in rising order, before
    // `CARDS_OWN` and the feed's lock, as the writers take them).
    let stripes = lock_stripes();
    {
        let mut shared = CARDS_OWN.write_or_poison();
        shared.clear();
        shared.extend_from_slice(&joined);
    }
    let mut feed = feed();
    feed.cards_own = joined;
    feed.cards_own_gen = feed.cards_own_gen.wrapping_add(1);
    drop(feed);
    drop(stripes);
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len()
            || feed
                .regions
                .iter()
                .zip(named)
                .any(|(a, b)| (a.from, a.to) != (b.from, b.to))
        {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
pub(super) static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
pub(super) fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else {
        return;
    };
    let transient = (
        TRANSIENT[0].load(Ordering::Relaxed) as usize,
        TRANSIENT[1].load(Ordering::Relaxed) as usize,
    );
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in crate::regions::gaps(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n)
                && !crate::host::read_title(at as *const u8, now)
            {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in
                    now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y)
                {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed
                        .regions
                        .iter()
                        .position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| {
            format!(
                "{} {n}",
                feed.regions
                    .get(i)
                    .map_or("elsewhere in the heap", |r| r.name)
            )
        })
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first
            .iter()
            .map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}"))
            .collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
pub(super) static FLIPS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod stripe_tests {
    use super::{STRIPE_SHIFT, STRIPES, stripe_spans};

    #[test]
    fn a_range_is_cut_at_the_stripes_bounds_each_piece_under_its_own_lock() {
        let size = 1usize << STRIPE_SHIFT;
        let from = 5 * size - 10;
        let to = (STRIPES + 7) * size + 3;
        let spans: Vec<_> = stripe_spans(from, to).collect();
        assert_eq!(spans.first().map(|s| s.1), Some(from));
        assert_eq!(spans.last().map(|s| s.2), Some(to));
        for w in spans.windows(2) {
            assert_eq!(w[0].2, w[1].1, "the pieces follow on");
        }
        for &(lock, at, till) in &spans {
            assert!(at < till);
            assert_eq!(
                at >> STRIPE_SHIFT,
                (till - 1) >> STRIPE_SHIFT,
                "one stripe a piece"
            );
            assert_eq!(lock, (at >> STRIPE_SHIFT) % STRIPES);
        }
        assert_eq!(stripe_spans(from, from).count(), 0);
        assert_eq!(
            stripe_spans(size, size + 1).collect::<Vec<_>>(),
            vec![(1, size, size + 1)]
        );
        // The lock index wraps at STRIPES stripes.
        assert_eq!(
            stripe_spans(STRIPES * size, STRIPES * size + 1).next(),
            Some((0, STRIPES * size, STRIPES * size + 1))
        );
    }
}
