//! Free dynamic slots as a bitset: one bit per slot, 64 per word, so
//! the search under the heap lock walks words, not slots. A fragmented
//! heap's search used to scan the whole ring slot by slot on every
//! taker, and rescans were made likelier by the failure cache
//! (`too_long`) being reset on every give-back.

/// The bits of `[lo, hi)` inside the word starting at `base`.
pub(super) fn range_mask(lo: usize, hi: usize, base: usize) -> u64 {
    let lo = (lo - base) as u32;
    let hi = (hi - base) as u32;
    if lo == 0 && hi == 64 {
        u64::MAX
    } else if hi == 64 {
        u64::MAX << lo
    } else {
        ((1u64 << hi) - 1) ^ ((1u64 << lo) - 1)
    }
}

/// Words for `len` slots.
pub(super) fn words_for(len: usize) -> usize {
    len.div_ceil(64)
}

/// The first run of `n` free slots in `[lo, hi)`, walking word by word:
/// a word's free bits are consumed in runs of ones, and a run carries
/// across a word boundary only where the previous word ended free.
fn scan_segment(words: &[u64], lo: usize, hi: usize, n: usize) -> Option<usize> {
    if n == 0 || hi <= lo {
        return None;
    }
    let (mut run, mut start) = (0usize, 0usize);
    for wi in lo / 64..=(hi - 1) / 64 {
        let base = wi * 64;
        let (word_lo, word_hi) = (base.max(lo), (base + 64).min(hi));
        let mut free = !words[wi] & range_mask(word_lo, word_hi, base);
        let mut pos = base;
        while free != 0 {
            let zeros = free.trailing_zeros() as usize;
            if zeros > 0 {
                run = 0;
                free >>= zeros;
                pos += zeros;
            }
            let ones = free.trailing_ones() as usize;
            if run == 0 {
                start = pos;
            }
            run += ones;
            if run >= n {
                return Some(start);
            }
            free >>= ones;
            pos += ones;
        }
        // Taken segment bits left in this word break any carried run.
        if pos < word_hi {
            run = 0;
        }
    }
    None
}

/// The first run of `n` free slots in `words` (bit `i` set = slot `i`
/// taken), searched from `next` round the ring (a run does not wrap
/// past the end): `next..len`, then from the start up to `n - 1` slots
/// past `next`, so a free run that lies across `next` is found too.
/// From `next == 0` the first part is the whole ring and there is
/// nothing before `next` to come back for.
pub(super) fn find_run(words: &[u64], len: usize, next: usize, n: usize) -> Option<usize> {
    if n == 0 || n > len {
        return None;
    }
    let next = next.min(len);
    if let Some(at) = scan_segment(words, next, len, n) {
        return Some(at);
    }
    let back = if next == 0 {
        0
    } else {
        (next + n - 1).min(len)
    };
    scan_segment(words, 0, back, n)
}

/// Whether a run of `n` free slots lies anywhere in `[0, len)`.
pub(super) fn has_free_run(words: &[u64], len: usize, n: usize) -> bool {
    n > 0 && n <= len && scan_segment(words, 0, len, n).is_some()
}

/// Marks the `n` slots from `at` taken.
pub(super) fn mark_taken(words: &mut [u64], at: usize, n: usize) {
    if n == 0 {
        return;
    }
    for wi in at / 64..=(at + n - 1) / 64 {
        let (lo, hi) = ((wi * 64).max(at), (wi * 64 + 64).min(at + n));
        if lo < hi {
            words[wi] |= range_mask(lo, hi, wi * 64);
        }
    }
}
