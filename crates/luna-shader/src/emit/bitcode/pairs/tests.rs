use super::*;

#[test]
fn region_rewrites_ballot_dword1_extract_and_read_at_masks_lane_bit5() {
    let mut m = Module::default();
    let i1t = m.int(1);
    let i32t = m.int(32);
    let u4t = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
    let f_lane = m.dx_func("waveGetLaneIndex", Attr::ReadNone, i32t, &[]);
    let f_ballot = m.dx_func("waveActiveBallot", Attr::NoUnwind, u4t, &[i1t]);
    let f_read_at = m.dx_func("waveReadLaneAt.i32", Attr::NoUnwind, i32t, &[i32t, i32t]);

    let entry = m.new_block();
    let then_b = m.new_block();
    let join_b = m.new_block();

    let k_lane = m.i32(WAVE_LANE_INDEX as u32);
    let k_ballot = m.i32(WAVE_BALLOT as u32);
    let k_read = m.i32(WAVE_READ_AT as u32);
    let k0 = m.i32(0);
    let k32 = m.i32(32);
    let k64 = m.i32(64);

    let lane = m.call(entry, V::Func(f_lane), vec![k_lane]);
    let is_hi = m.cmp(entry, pred::IUGE, lane, k32);
    let ballot = m.call(entry, V::Func(f_ballot), vec![k_ballot, is_hi]);
    let wrapped_lane = m.bin(entry, Bin::Add, lane, k64);
    let _read = m.call(entry, V::Func(f_read_at), vec![k_read, lane, wrapped_lane]);
    let cond = m.cmp(entry, pred::IULT, lane, k32);
    m.terminate(entry, Term::CondBr(cond, then_b, join_b));

    // Inside the per-lane region: extract dword 1 of the 64-lane ballot.
    let hi_word = m.extract(then_b, ballot, 1);
    m.terminate(then_b, Term::Br(join_b));

    let phi = m.phi(join_b, i32t);
    m.set_phi(phi, vec![(k0, entry), (hi_word, then_b)]);
    m.terminate(join_b, Term::Ret);

    m.pair_lanes(None).expect("pair_lanes must succeed");

    // 1) Two distinct WAVE_BALLOT calls exist (first half and second half), and
    //    both region copies of the dword-1 extract read index 0 from the second half.
    let ballots: Vec<u32> = (0..m.insts.len() as u32)
        .filter(|&i| m.dx_code(i) == Some(WAVE_BALLOT))
        .collect();
    assert_eq!(ballots.len(), 2, "expected two 32-lane ballots");
    let second_ballot = ballots[1];
    let mut second_extracts = 0usize;
    for inst in &m.insts {
        if let Op::Extract(V::Inst(agg), idx) = inst.op
            && ballots.contains(&agg)
        {
            assert_eq!(idx, 0, "paired ballot extract must never remain at dword 1");
            if agg == second_ballot {
                second_extracts += 1;
            }
        }
    }
    assert_eq!(
        second_extracts, 2,
        "both lane copies of the conditional region must extract dword 0 of the second ballot"
    );

    // 2) WAVE_READ_AT half selection uses `(lane & 32) == 0`, never `IULT(lane, 32)`.
    let mut saw_bit5_mask = false;
    let mut saw_eq_zero = false;
    for inst in &m.insts {
        if let Op::Bin(Bin::And, _, rhs) = inst.op
            && m.int_value(rhs) == Some(32)
        {
            saw_bit5_mask = true;
        }
        if let Op::Cmp(pred::EQ, V::Inst(lhs), rhs) = inst.op
            && m.int_value(rhs) == Some(0)
            && matches!(m.insts[lhs as usize].op, Op::Bin(Bin::And, _, m32) if m.int_value(m32) == Some(32))
        {
            saw_eq_zero = true;
        }
    }
    assert!(
        saw_bit5_mask && saw_eq_zero,
        "WAVE_READ_AT must select half via (lane & 32) == 0"
    );
}
