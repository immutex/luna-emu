use super::freerun::{find_run, words_for};

/// `x` = taken, `.` = free, as `(words, len)`.
fn ring(taken: &str) -> (Vec<u64>, usize) {
    let len = taken.len();
    let mut words = vec![0u64; words_for(len)];
    for (at, b) in taken.bytes().enumerate() {
        if b == b'x' {
            words[at / 64] |= 1u64 << (at % 64);
        }
    }
    (words, len)
}

fn find(taken: &str, next: usize, n: usize) -> Option<usize> {
    let (words, len) = ring(taken);
    find_run(&words, len, next, n)
}

#[test]
fn finds_the_first_run_from_next() {
    let t = "x..x...x";
    assert_eq!(find(t, 0, 2), Some(1));
    assert_eq!(find(t, 3, 2), Some(4));
    assert_eq!(find(t, 3, 3), Some(4));
}

#[test]
fn wraps_to_the_start() {
    assert_eq!(find("..xxxx.x", 4, 2), Some(0));
}

/// The case the search missed: a free run across `next`.
#[test]
fn finds_a_run_across_next() {
    let t = "xx....xx";
    assert_eq!(find(t, 4, 4), Some(2));
    assert_eq!(find(t, 3, 3), Some(3));
}

#[test]
fn a_run_does_not_wrap_past_the_end() {
    let t = "..xxxx..";
    assert_eq!(find(t, 6, 3), None);
    assert_eq!(find(t, 6, 2), Some(6));
}

/// From 0 each slot is looked at once: a failed search on a fragmented
/// ring does not go over its first slots again under the lock.
#[test]
fn from_zero_each_slot_is_looked_at_once() {
    assert_eq!(find(".x.x.x.x", 0, 3), None);
    // From elsewhere the search comes back n - 1 slots past `next`.
    assert_eq!(find(".....", 5, 3), Some(0));
    assert_eq!(find("....x.x", 5, 3), Some(0));
}

#[test]
fn dynamic_slot_refusals_warn_first_and_every_1024th() {
    assert!(super::dynamic::dynamic_refusal_due(1));
    assert!(!super::dynamic::dynamic_refusal_due(2));
    assert!(!super::dynamic::dynamic_refusal_due(1023));
    assert!(super::dynamic::dynamic_refusal_due(1024));
    assert!(!super::dynamic::dynamic_refusal_due(1025));
    assert!(super::dynamic::dynamic_refusal_due(2048));
}

#[test]
fn nothing_free_or_too_long() {
    assert_eq!(find("xxxx", 1, 1), None);
    assert_eq!(find("....", 0, 5), None);
    assert_eq!(find("....", 0, 0), None);
    assert_eq!(find("....", 9, 4), Some(0));
}

/// The slot-by-slot search the bitset search replaced, kept whole as
/// the oracle: the word walk must agree with it on every ring.
fn oracle(taken: &[bool], next: usize, n: usize) -> Option<usize> {
    let len = taken.len();
    if n == 0 || n > len {
        return None;
    }
    let next = next.min(len);
    let back = if next == 0 {
        0
    } else {
        (next + n - 1).min(len)
    };
    let (mut run, mut last) = (0usize, usize::MAX);
    for at in (next..len).chain(0..back) {
        if at != last.wrapping_add(1) {
            run = 0;
        }
        last = at;
        run = if taken[at] { 0 } else { run + 1 };
        if run == n {
            return Some(at + 1 - n);
        }
    }
    None
}

#[test]
fn bitset_search_matches_the_slot_search_on_random_rings() {
    // xorshift64*: deterministic, no rand dependency.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_rand = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    for len in [
        1usize, 2, 3, 5, 8, 16, 63, 64, 65, 100, 127, 128, 129, 200, 511, 1024,
    ] {
        for _ in 0..24 {
            let taken: Vec<bool> = (0..len).map(|_| next_rand() % 3 != 0).collect();
            let mut words = vec![0u64; words_for(len)];
            for (at, t) in taken.iter().enumerate() {
                if *t {
                    words[at / 64] |= 1u64 << (at % 64);
                }
            }
            for next in [0, 1, len / 2, len.saturating_sub(1), len, len + 3] {
                for n in 0..8usize {
                    assert_eq!(
                        find_run(&words, len, next, n),
                        oracle(&taken, next, n),
                        "len={len} next={next} n={n}"
                    );
                }
            }
        }
    }
}
