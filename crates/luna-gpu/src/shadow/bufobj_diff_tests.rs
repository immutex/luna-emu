use super::{BUFOBJ_DIFF_BLOCK, BUFOBJ_MAX_SPANS, bufobj_dirty_spans, try_reserve_mirror_in};
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn mirror_budget_is_enforced_and_released() {
    let used = AtomicU64::new(0);
    let budget = 1024;
    assert!(try_reserve_mirror_in(&used, budget, 600));
    assert_eq!(used.load(Ordering::Relaxed), 600);
    assert!(!try_reserve_mirror_in(&used, budget, 425));
    assert_eq!(used.load(Ordering::Relaxed), 600);
    assert!(try_reserve_mirror_in(&used, budget, 424));
    assert_eq!(used.load(Ordering::Relaxed), 1024);
    assert!(!try_reserve_mirror_in(&used, budget, 1));
    assert!(!try_reserve_mirror_in(&used, budget, u64::MAX));
    used.fetch_sub(600, Ordering::Relaxed);
    assert!(try_reserve_mirror_in(&used, budget, 512));
    assert_eq!(used.load(Ordering::Relaxed), 936);
}

fn apply_spans(dst: &mut [u8], src: &[u8], spans: &[(usize, usize)]) {
    for &(a, b) in spans {
        dst[a..b].copy_from_slice(&src[a..b]);
    }
}

#[test]
fn unchanged_buffer_produces_zero_spans() {
    let buf: Vec<u8> = (0..8192u32).map(|i| (i * 31) as u8).collect();
    let mut spans = Vec::new();
    bufobj_dirty_spans(&buf, &buf, &mut spans);
    assert!(spans.is_empty());
}

#[test]
fn single_tail_modification_uploads_only_that_block() {
    let prev = vec![0xAAu8; 4096];
    let mut cur = prev.clone();
    cur[3000] = 0x55;
    let mut spans = Vec::new();
    bufobj_dirty_spans(&prev, &cur, &mut spans);
    assert_eq!(spans, vec![(2816, 3072)]);
    let mut rebuilt = prev;
    apply_spans(&mut rebuilt, &cur, &spans);
    assert_eq!(rebuilt, cur);
}

#[test]
fn adjacent_and_close_blocks_coalesce_while_distant_stay_separate() {
    let prev = vec![0u8; 8192];
    let mut cur = prev.clone();
    cur[10] = 1; // block 0 [0..256)
    cur[520] = 2; // block 2 [512..768) -> gap is 256 (<= BLOCK) -> merges with block 0
    cur[4096] = 3; // block 16 [4096..4352) -> far away -> separate span
    let mut spans = Vec::new();
    bufobj_dirty_spans(&prev, &cur, &mut spans);
    assert_eq!(spans, vec![(0, 768), (4096, 4352)]);
    let mut rebuilt = prev;
    apply_spans(&mut rebuilt, &cur, &spans);
    assert_eq!(rebuilt, cur);
}

#[test]
fn many_scattered_writes_collapse_to_single_covering_span() {
    let len = (BUFOBJ_MAX_SPANS + 10) * 4 * BUFOBJ_DIFF_BLOCK;
    let prev = vec![0u8; len];
    let mut cur = prev.clone();
    for i in 0..BUFOBJ_MAX_SPANS + 5 {
        cur[512 + i * 4 * BUFOBJ_DIFF_BLOCK] = (i + 1) as u8;
    }
    let mut spans = Vec::new();
    bufobj_dirty_spans(&prev, &cur, &mut spans);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].0, 512);
    let mut rebuilt = prev;
    apply_spans(&mut rebuilt, &cur, &spans);
    assert_eq!(rebuilt, cur);
}

#[test]
fn randomized_diff_reconstructs_exact_bytes() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut spans = Vec::new();
    for case in 0..200 {
        let len = 256 + (next() % 16384) as usize;
        let prev: Vec<u8> = (0..len).map(|_| next() as u8).collect();
        let mut cur = prev.clone();
        let mutations = (next() % 40) as usize;
        for _ in 0..mutations {
            let at = (next() as usize) % len;
            let n = (1 + (next() as usize) % 512).min(len - at);
            for b in &mut cur[at..at + n] {
                *b ^= (next() as u8) | 1;
            }
        }
        bufobj_dirty_spans(&prev, &cur, &mut spans);
        assert!(spans.len() <= BUFOBJ_MAX_SPANS, "case {case}");
        for w in spans.windows(2) {
            assert!(
                w[0].1 < w[1].0,
                "spans must be strictly disjoint and sorted: {spans:?}"
            );
        }
        let mut rebuilt = prev;
        apply_spans(&mut rebuilt, &cur, &spans);
        assert_eq!(rebuilt, cur, "reconstructed bytes mismatch on case {case}");
    }
}
