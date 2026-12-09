use super::bindings::*;
use super::events::*;
use super::feed::*;
use super::fill::*;
use super::follow::*;
use super::pack::*;
use super::reads::*;
use super::reporting::*;
use super::written::*;
use super::*;

#[test]
fn parallel_pack_matches_sequential_across_multi_block_spans() {
    // 16 blocks * 192 KiB = 3 MiB -> crosses both PARALLEL_PACK_MIN_BLOCKS (8)
    // and PARALLEL_PACK_MIN_BYTES (1 MiB) and splits across multiple wide_run jobs.
    let block_len = 192 * 1024usize;
    let num_blocks = 16usize;
    let mut slab = vec![0u8; block_len * num_blocks];
    for (i, b) in slab.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31)) ^ (i >> 8)) as u8;
    }
    let mut spans = Vec::with_capacity(num_blocks * 2);
    let mut blocks = Vec::with_capacity(num_blocks);
    for bi in 0..num_blocks {
        let base_at = (bi * block_len) as u64;
        let base_off = bi * block_len;
        let half = block_len / 2;
        spans.push(Pending {
            at: base_at,
            len: half as u64,
            slab_off: base_off,
        });
        spans.push(Pending {
            at: base_at + half as u64,
            len: (block_len - half) as u64,
            slab_off: base_off + half,
        });
        blocks.push(Block {
            at: base_at,
            len: block_len as u64,
            span_start: bi * 2,
            span_end: bi * 2 + 2,
        });
    }

    let mut par_bufs: Vec<Vec<u8>> = (0..num_blocks).map(|_| vec![0u8; block_len]).collect();
    let targets: Vec<(Block, usize)> = blocks
        .iter()
        .zip(par_bufs.iter_mut())
        .map(|(&b, buf)| (b, buf.as_mut_ptr() as usize))
        .collect();
    pack_slice_entries(&targets, |&(b, p)| (b, p as *mut u8), &spans, &slab, 0);

    for (bi, buf) in par_bufs.iter().enumerate() {
        let expected = &slab[bi * block_len..(bi + 1) * block_len];
        assert_eq!(buf.as_slice(), expected, "block {bi} mismatch");
    }
}
