use super::*;

#[test]
fn writer_record_bytes_and_finish_match_reference() {
    let payloads: &[(&[u64], &[u8])] = &[
        (&[], b""),
        (&[], b"dxil-ms-dx"),
        (&[0], b"dbg"),
        (&[42, 999], b"dx.op.rawBufferLoad.i32"),
        (
            &[],
            b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
        ),
    ];
    for &(prefix, bytes) in payloads {
        let mut w_new = Writer::with_capacity(16);
        w_new.enter(MODULE_BLOCK, 3);
        w_new.record_bytes(6, prefix, bytes);
        w_new.exit();
        let got = w_new.finish();

        let mut w_ref = Writer::default();
        w_ref.enter(MODULE_BLOCK, 3);
        let mut ops = prefix.to_vec();
        ops.extend(bytes.iter().map(|&b| u64::from(b)));
        w_ref.record(6, &ops);
        w_ref.exit();
        w_ref.align();
        let expected: Vec<u8> = w_ref.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(got, expected);
    }
}

#[test]
fn primitive_type_cache_preserves_insertion_order_and_single_latches() {
    let mut m = Module::default();
    let f = m.float();
    let i32t = m.int(32);
    let i1t = m.int(1);
    let i8t = m.int(8);
    let void = m.void();
    assert_eq!(
        m.types,
        vec![
            TypeDef::Float,
            TypeDef::Int(32),
            TypeDef::Int(1),
            TypeDef::Int(8),
            TypeDef::Void
        ]
    );
    assert_eq!(m.float(), f);
    assert_eq!(m.int(32), i32t);
    assert_eq!(m.int(1), i1t);
    assert_eq!(m.int(8), i8t);
    assert_eq!(m.void(), void);

    // Nested loop with shared latch (triggers split_shared_latches + unify_latches).
    let fty = m.func_ty(void, vec![]);
    m.ptr(fty);
    let _main = m.function("main", fty, None, true);
    let entry = m.new_block();
    let outer = m.new_block();
    let inner = m.new_block();
    let latch = m.new_block();
    let exit = m.new_block();
    let zero = m.i32(0);
    let one = m.i32(1);
    let p_outer = m.phi(outer, i32t);
    let p_inner = m.phi(inner, i32t);
    let next = m.bin(latch, Bin::Add, p_inner, one);
    let c1 = m.cmp(latch, pred::IULT, next, one);
    let c2 = m.cmp(outer, pred::EQ, p_outer, zero);
    m.terminate(entry, Term::Br(outer));
    m.terminate(outer, Term::CondBr(c2, inner, exit));
    m.terminate(inner, Term::Br(latch));
    m.terminate(latch, Term::CondBr(c1, inner, outer));
    m.terminate(exit, Term::Ret);
    m.set_phi(p_outer, vec![(zero, entry), (next, latch)]);
    m.set_phi(p_inner, vec![(p_outer, outer), (next, latch)]);

    m.single_latches();
    let bytes = m.write();
    assert!(bytes.starts_with(b"BC\xC0\xDE"));
}

#[test]
fn mod4_mask_tracks_even_and_zero_mod4_expressions() {
    use std::collections::HashSet;
    let mut m = Module::default();
    let i32t = m.int(32);
    let b = m.new_block();
    let unk = m.phi(b, i32t);
    let shift = m.phi(b, i32t);
    let zero_mod4: HashSet<V> = [shift].into_iter().collect();

    let k1 = m.i32(1);
    let k2 = m.i32(2);
    let k3 = m.i32(3);
    let k4 = m.i32(4);

    assert_eq!(m.mod4_mask(k3, &zero_mod4), 1 << 3);
    assert_eq!(m.mod4_mask(shift, &zero_mod4), 0b0001);
    assert_eq!(m.mod4_mask(unk, &zero_mod4), 0b1111);

    // `(unk << 1) + 4 + shift` is always even (0 or 2 mod 4, never 3 mod 4).
    let sh1 = m.bin(b, Bin::Shl, unk, k1);
    assert_eq!(m.mod4_mask(sh1, &zero_mod4), 0b0101);
    let plus4 = m.bin(b, Bin::Add, sh1, k4);
    let biased = m.bin(b, Bin::Add, plus4, shift);
    assert_eq!(m.mod4_mask(biased, &zero_mod4), 0b0101);
    assert_eq!(m.mod4_mask(biased, &zero_mod4) & (1 << 3), 0);

    // `select(cond, plus4, biased)` stays even.
    let cond = m.cmp(b, pred::IULT, biased, shift);
    let sel = m.select(b, cond, plus4, biased);
    assert_eq!(m.mod4_mask(sel, &zero_mod4), 0b0101);

    // `(unk << 1) | 1` can be 1 or 3 mod 4 (must keep straddle load).
    let odd = m.bin(b, Bin::Or, sh1, k1);
    assert_eq!(m.mod4_mask(odd, &zero_mod4), 0b1010);
    assert_ne!(m.mod4_mask(odd, &zero_mod4) & (1 << 3), 0);

    // `unk << (1 & 31)` (unfolded shift-mask before opt.rs) still proves even.
    let k31 = m.i32(31);
    let masked1 = m.bin(b, Bin::And, k1, k31);
    let sh1_masked = m.bin(b, Bin::Shl, unk, masked1);
    assert_eq!(m.mod4_mask(sh1_masked, &zero_mod4), 0b0101);

    // `unk << 2` and `unk * 2`
    let sh2 = m.bin(b, Bin::Shl, unk, k2);
    assert_eq!(m.mod4_mask(sh2, &zero_mod4), 0b0001);
    let mul2 = m.bin(b, Bin::Mul, unk, k2);
    assert_eq!(m.mod4_mask(mul2, &zero_mod4), 0b0101);
}
