use super::*;

#[cfg(test)]
#[allow(clippy::module_inception)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (p, a, b) = canonical_cmp(*p, *a, *b);
                RefKey::Cmp(p, a, b)
            }
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [
            V::Const(0),
            V::Const(1),
            V::Const(2),
            V::Const(3),
            V::Const(4),
            V::Const(5),
        ];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst {
                        ty: i32t,
                        op: Op::Bin(Bin::Add, x, y),
                    });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst {
                        ty: f32t,
                        op: Op::Bin(Bin::Add, x, y),
                    });
                    // Non-commutative int Sub
                    insts.push(Inst {
                        ty: i32t,
                        op: Op::Bin(Bin::Sub, x, y),
                    });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst {
                    ty: f32t,
                    op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]),
                });
                let a = vals[(k % 6) as usize];
                let b = vals[((k + 1) % 6) as usize];
                let (pred, x, y) = match k % 4 {
                    0 => (pred::EQ, b, a),
                    1 => (pred::IUGT, b, a),
                    2 => (pred::OGT, b, a),
                    _ => (pred::IULT, a, b),
                };
                insts.push(Inst {
                    ty: i1t,
                    op: Op::Cmp(pred, x, y),
                });
                insts.push(Inst {
                    ty: i32t,
                    op: Op::Select(
                        vals[0],
                        vals[(k % 6) as usize],
                        vals[((k + 2) % 6) as usize],
                    ),
                });
                insts.push(Inst {
                    ty: i32t,
                    op: Op::Extract(vals[(k % 6) as usize], k % 4),
                });
                insts.push(Inst {
                    ty: i32t,
                    op: Op::Call(
                        k % 3,
                        vec![
                            vals[0],
                            vals[(k % 6) as usize],
                            vals[((k + 3) % 6) as usize],
                        ],
                    ),
                });
                insts.push(Inst {
                    ty: i32t,
                    op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]),
                });
                insts.push(Inst {
                    ty: i32t,
                    op: Op::Load(vals[(k % 6) as usize]),
                });
            }
            insts.push(Inst {
                ty: i32t,
                op: Op::Phi(vec![(vals[0], 0)]),
            });
            insts.push(Inst {
                ty: i32t,
                op: Op::Store(vals[0], vals[1]),
            });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    pub(super) fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function(
            "dx.op.createHandleFromBinding",
            f_bind_ty,
            Some(Attr::ReadNone),
            false,
        );

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function(
            "dx.op.annotateHandle",
            f_ann_ty,
            Some(Attr::ReadNone),
            false,
        );

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function(
            "dx.op.rawBufferLoad.i32",
            f_load_ty,
            Some(Attr::ReadOnly),
            false,
        );

        let f_store_ty = m.func_ty(
            void,
            vec![
                i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t,
            ],
        );
        m.ptr(f_store_ty);
        let f_store = m.function(
            "dx.op.rawBufferStore.i32",
            f_store_ty,
            Some(Attr::NoUnwind),
            false,
        );

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function(
            "dx.op.waveReadLaneFirst.i32",
            f_wave_ty,
            Some(Attr::ReadOnly),
            false,
        );

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(
                b_entry,
                f_load,
                vec![op_load, h_srv, off, undef, mask15, four],
            );
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(
            b_loop,
            f_load,
            vec![op_load, h_srv, c0, undef, mask15, four],
        );
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![
                op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four,
            ],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    fn split_i64_pair_eq_and_non_pair_guards() {
        let run = |passes: u32, case: u8| -> (usize, usize, bool) {
            let mut m = Module::default();
            let (void, i32t, i64t) = (m.void(), m.int(32), m.int(64));
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let src = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let sink_ty = m.func_ty(void, vec![i32t]);
            m.ptr(sink_ty);
            let sink = m.function(
                "dx.op.storeOutput.i32",
                sink_ty,
                Some(Attr::NoUnwind),
                false,
            );
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let sh32 = m.k(i64t, 64, 32);
            let lo1 = m.call(b, src, vec![k0]);
            let hi1 = m.call(b, src, vec![k1]);
            let lo2 = m.call(b, src, vec![k2]);
            let hi2 = m.call(b, src, vec![k3]);

            let pack = |m: &mut Module, lo: V, hi: V, op: Bin, flip: bool| -> V {
                let zhi = m.cast(b, Cast::ZExt, hi, i64t);
                let shi = m.bin(b, Bin::Shl, zhi, sh32);
                let zlo = m.cast(b, Cast::ZExt, lo, i64t);
                if flip {
                    m.bin(b, op, shi, zlo)
                } else {
                    m.bin(b, op, zlo, shi)
                }
            };

            let cmp = match case {
                // Positive 0: waterfall `icmp eq i64 (or (zext lo1) (shl (zext hi1) 32)), (or ...)`
                0 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, true);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Positive 1: `icmp ne i64 (add ...)`, 64-bit constant
                1 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Add, false);
                    let k64 = m.k(i64t, 64, 0x1234_5678_9abc_def0u64);
                    m.cmp(b, pred::NE, p1, k64)
                }
                // Positive 2: `icmp eq i64 (zext lo1), (zext lo2)` (matching high=0 -> 1 i32 cmp)
                2 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, z1, z2)
                }
                // Positive 3: `icmp ne i64 (shl (zext hi1) 32), (shl (zext hi2) 32)` (matching low=0 -> 1 i32 cmp)
                3 => {
                    let z1 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let s1 = m.bin(b, Bin::Shl, z1, sh32);
                    let z2 = m.cast(b, Cast::ZExt, hi2, i64t);
                    let s2 = m.bin(b, Bin::Shl, z2, sh32);
                    m.cmp(b, pred::NE, s1, s2)
                }
                // Positive 4: half-constant packs `(shl (zext hi1) 32) | k_lo` vs `(zext lo2) + k_hi`
                4 => {
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh32);
                    let klo = m.k(i64t, 64, 0x0000_0000_0000_0042u64);
                    let p1 = m.bin(b, Bin::Or, shi, klo);
                    let zlo = m.cast(b, Cast::ZExt, lo2, i64t);
                    let khi = m.k(i64t, 64, 0xabcd_0000_0000_0000u64);
                    let p2 = m.bin(b, Bin::Add, zlo, khi);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Negative 5: relational `icmp ult i64` -> MUST keep i64
                5 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::IULT, p1, p2)
                }
                // Negative 6: true 64-bit `mul i64` -> MUST keep i64
                6 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let prod = m.bin(b, Bin::Mul, z1, z2);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, prod, p2)
                }
                // Negative 7: overlapping-bit `add (zext lo1), k_with_low_bits` can carry into bit 32 -> MUST keep i64
                7 => {
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let k_overlap = m.k(i64t, 64, 0x0000_0001_0000_0001u64);
                    let sum = m.bin(b, Bin::Add, zlo, k_overlap);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, sum, p2)
                }
                // Negative 8: sign-extended `sext i32 -> i64` (high 32 bits depend on sign bit) -> MUST keep i64
                8 => {
                    let s1 = m.cast(b, Cast::SExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, s1, z2)
                }
                // Negative 9: non-32 shift `(shl (zext hi1) 31)` -> MUST keep i64
                _ => {
                    let sh31 = m.k(i64t, 64, 31);
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh31);
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let p1 = m.bin(b, Bin::Or, zlo, shi);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, p1, p2)
                }
            };
            let out = m.select(b, cmp, k1, k0);
            m.call(b, sink, vec![out]);
            m.terminate(b, Term::Ret);
            m.optimise(passes);

            let i64_insts = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    let inst = &m.insts[id as usize];
                    m.int_bits(inst.ty) == Some(64)
                        || matches!(inst.op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(64))
                })
                .count();
            let i32_cmps = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(32))
                })
                .count();
            (i64_insts, i32_cmps, m.usage().int64)
        };

        assert_eq!(
            run(FOLD | DEAD, 0),
            (0, 2, false),
            "packed i64 eq must split into 2 i32 cmps + 0 i64 ops"
        );
        assert_eq!(
            run(FOLD | DEAD, 1),
            (0, 2, false),
            "packed i64 ne const must split into 2 i32 cmps + 0 i64 ops"
        );
        assert_eq!(
            run(FOLD | DEAD, 2),
            (0, 1, false),
            "zext-only i64 eq must collapse to 1 i32 cmp + 0 i64 ops"
        );
        assert_eq!(
            run(FOLD | DEAD, 3),
            (0, 1, false),
            "shl32-only i64 ne must collapse to 1 i32 cmp + 0 i64 ops"
        );
        assert_eq!(
            run(FOLD | DEAD, 4),
            (0, 2, false),
            "half-constant packed eq must split into 2 i32 cmps + 0 i64 ops"
        );
        assert!(
            run(FOLD | DEAD, 5).0 > 0,
            "relational icmp ult i64 must stay i64"
        );
        assert!(
            run(FOLD | DEAD, 6).0 > 0,
            "true i64 mul comparison must stay i64"
        );
        assert!(run(FOLD | DEAD, 7).0 > 0, "carry-capable add must stay i64");
        assert!(run(FOLD | DEAD, 8).0 > 0, "sext i32 -> i64 must stay i64");
        assert!(run(FOLD | DEAD, 9).0 > 0, "non-32 shift must stay i64");
        assert!(
            run(DEAD, 0).0 > 0,
            "optimise without FOLD must leave i64 eq untouched"
        );
    }

    #[test]
    fn predicated_select_elision_guards_hold() {
        use crate::emit::shader::Shader;

        // Build a shader with predicate `c` (and optional sub-condition `c2 = c & p`)
        // and return the surviving `Op::Select` count after `optimise(passes)`.
        let run_case = |passes: u32, case: u8| -> usize {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let h_in = s.root_srv_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let m15 = s.m.i8(15);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let x = s.m.extract(b, r, 0);
            let y = s.m.extract(b, r, 1);
            let old1 = s.m.extract(b, r, 2);
            let old2 = s.m.extract(b, r, 3);
            let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
            let yi = s.m.cast(b, Cast::Bitcast, y, i32t);
            let old1i = s.m.cast(b, Cast::Bitcast, old1, i32t);
            let c = s.m.cmp(b, pred::NE, xi, k0);
            let p = s.m.cmp(b, pred::NE, yi, k1);
            let c2 = s.m.bin(b, Bin::And, c, p);
            let u = s.root_uav_handle(0);

            if case == 4 {
                // Negative 4: Phi consuming `s1` across blocks must not elide `s1`.
                let s1 = s.m.select(b, c, x, old1);
                let b_then = s.m.new_block();
                let b_else = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b, Term::CondBr(p, b_then, b_else));
                s.m.terminate(b_then, Term::Br(b_join));
                s.m.terminate(b_else, Term::Br(b_join));
                let ph = s.m.phi(b_join, f32t);
                s.m.set_phi(ph, vec![(s1, b_then), (y, b_else)]);
                let out = s.m.select(b_join, c, ph, old2);
                let _ = s.op(
                    b_join,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[u, k0, iu, out, fu, fu, fu, m1, k4],
                );
                s.m.terminate(b_join, Term::Ret);
                s.m.optimise(passes);
                return s
                    .m
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.body)
                    .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                    .count();
            }

            let out = match case {
                // Positive 0: 3-step chain `s1 -> fadd -> s2 -> fmad -> s3`:
                // `s1` and `s2` are dead when `c == false`; only final `s3` survives.
                0 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    let s2 = s.m.select(b, c, sum, old2);
                    let mad = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[s2, s1, x]);
                    s.m.select(b, c, mad, old1)
                }
                // Positive 1: Sub-condition `c2 = c & p` absorbs `s1 = select(c, ...)`.
                1 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, x);
                    s.m.select(b, c2, sum, old2)
                }
                // Negative 2: Boolean `and(c, fcmp(s1, y))` is NOT a poison barrier in LLVM IR
                // (`and(false, poison) == poison`), so `s1 = select(c, ...)` must be preserved.
                2 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let cmp = s.m.cmp(b, pred::OGT, s1, y);
                    let masked_cmp = s.m.bin(b, Bin::And, c, cmp);
                    s.m.select(b, masked_cmp, x, old2)
                }
                // Negative 3: Quad derivative `DerivCoarseX` (opcode 83) reads neighbor lanes -> keep `s1`.
                3 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ddx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[s1]);
                    s.m.select(b, c, ddx, old2)
                }
                // Negative 5: `WaveReadLaneFirst` (opcode 118) reads cross-lane -> keep `s1`.
                5 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let w1 = s.op(b, "waveReadLaneFirst.i32", Attr::ReadNone, i32t, 118, &[s1]);
                    let wf = s.m.cast(b, Cast::Bitcast, w1, f32t);
                    s.m.select(b, c, wf, old2)
                }
                // Negative 6: Memory load using `s1` as offset -> keep `s1`.
                6 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let ld = s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        s.t.res_ret,
                        139,
                        &[h_in, s1, iu, m1, k4],
                    );
                    let lv = s.m.extract(b, ld, 0);
                    s.m.select(b, c, lv, old2)
                }
                // Negative 7: `s1` used in false arm of unrelated select `select(p, sum, s1)` -> keep `s1`.
                7 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    s.m.select(b, p, sum, s1)
                }
                // Negative 8: Integer `UDiv` (div-by-0 hazard) -> keep `s1`.
                8 => {
                    let nz = s.m.bin(b, Bin::Or, old1i, k2);
                    let s1 = s.m.select(b, c, xi, nz);
                    let q = s.m.bin(b, Bin::UDiv, yi, s1);
                    let qf = s.m.cast(b, Cast::Bitcast, q, f32t);
                    s.m.select(b, c, qf, old2)
                }
                // Negative 9: Non-constant shift amount (shift >= width poison hazard) -> keep `s1`.
                9 => {
                    let s1 = s.m.select(b, c, xi, k1);
                    let sh = s.m.bin(b, Bin::Shl, yi, s1);
                    let sf = s.m.cast(b, Cast::Bitcast, sh, f32t);
                    s.m.select(b, c, sf, old2)
                }
                // Negative 10: Float-to-int cast `FpToSi` (out-of-range poison hazard) -> keep `s1`.
                _ => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ci = s.m.cast(b, Cast::FpToSi, s1, i32t);
                    let cf = s.m.cast(b, Cast::Bitcast, ci, f32t);
                    s.m.select(b, c, cf, old2)
                }
            };
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            s.m.optimise(passes);
            s.m.blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };

        assert_eq!(
            run_case(FOLD | DEAD, 0),
            1,
            "3-step chain must drop 2 inner masked selects"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 1),
            1,
            "conjunction sub-condition c2 = c & p must drop inner select"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 2),
            1,
            "poison-free fmul under boolean and(c, cmp(s1)) safely unwraps via guarded_facts"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 3),
            2,
            "DerivCoarseX (quad cross-lane) must preserve inner select"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 4),
            1,
            "Phi across blocks with strictly dominating guard safely unwraps via guarded_facts"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 5),
            2,
            "WaveReadLaneFirst must preserve inner select"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 6),
            2,
            "rawBufferLoad address must preserve inner select"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 7),
            2,
            "false-arm escape must preserve inner select"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 8),
            2,
            "integer UDiv must preserve inner select"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 9),
            2,
            "dynamic shift must preserve inner select"
        );
        assert_eq!(
            run_case(FOLD | DEAD, 10),
            2,
            "FpToSi must preserve inner select"
        );
        assert_eq!(
            run_case(DEAD, 0),
            3,
            "optimise without FOLD must leave masked selects untouched"
        );
    }

    #[test]
    fn native_f16_pack_unpack_and_usage() {
        let mut m = Module::default();
        let i8t = m.int(8);
        let i16t = m.int(16);
        let i32t = m.int(32);
        let f16t = m.half();
        let void = m.void();
        let ptr_i8 = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_load_ty = m.func_ty(r_ty, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function(
            "dx.op.rawBufferLoad.i32",
            f_load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let f_store_ty = m.func_ty(
            void,
            vec![i32t, h_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
        );
        m.ptr(f_store_ty);
        let f_store = m.function(
            "dx.op.rawBufferStore.i32",
            f_store_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = m.new_block();
        let undef_h = m.undef(h_ty);
        let undef32 = m.undef(i32t);
        let c0 = m.i32(0);
        let c16 = m.i32(16);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let h_one = m.f16(0x3C00);
        let h_two = m.f16(0x4000);
        let k_i16 = m.int_const(i16t, 0x3C00);
        let loaded = m.call(b, f_load, vec![op_load, undef_h, c0, undef32, mask15, four]);
        let raw0 = m.extract(b, loaded, 0);
        let raw1 = m.extract(b, loaded, 1);

        // Pack two 16-bit half values into a 32-bit dword and unpack both halves back.
        let lo16 = m.cast(b, Cast::Trunc, raw0, i16t);
        let hi16 = m.cast(b, Cast::Trunc, raw1, i16t);
        let lo_h = m.cast(b, Cast::Bitcast, lo16, f16t);
        let hi_h = m.cast(b, Cast::Bitcast, hi16, f16t);
        let lo_h_add = m.bin(b, Bin::Add, lo_h, h_one); // + 1.0h
        let hi_h_add = m.bin(b, Bin::Add, hi_h, h_two); // + 2.0h
        let lo_bits = m.cast(b, Cast::Bitcast, lo_h_add, i16t);
        let hi_bits = m.cast(b, Cast::Bitcast, hi_h_add, i16t);
        let lo_z = m.cast(b, Cast::ZExt, lo_bits, i32t);
        let hi_z = m.cast(b, Cast::ZExt, hi_bits, i32t);
        let hi_sh = m.bin(b, Bin::Shl, hi_z, c16);
        let packed = m.bin(b, Bin::Or, lo_z, hi_sh);

        // Unpacking the low and high halves should collapse directly to lo_bits / hi_bits.
        let unpacked_lo = m.cast(b, Cast::Trunc, packed, i16t);
        let unpacked_hi_32 = m.bin(b, Bin::LShr, packed, c16);
        let unpacked_hi = m.cast(b, Cast::Trunc, unpacked_hi_32, i16t);

        let out_lo = m.cast(b, Cast::ZExt, unpacked_lo, i32t);
        let out_hi = m.cast(b, Cast::ZExt, unpacked_hi, i32t);
        // Also fold constant bitcast i16 <-> half.
        let k_half = m.cast(b, Cast::Bitcast, k_i16, f16t);
        let k_back = m.cast(b, Cast::Bitcast, k_half, i16t);
        let k_out = m.cast(b, Cast::ZExt, k_back, i32t);
        m.call(
            b,
            f_store,
            vec![
                op_store, undef_h, c0, undef32, out_lo, out_hi, k_out, c0, mask15, four,
            ],
        );
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        let u = m.usage();
        assert!(u.native_low_precision);

        // The intermediate Shl/Or/LShr pack-unpack round-trip must be completely eliminated.
        let ops: Vec<&Op> = m.blocks[b]
            .body
            .iter()
            .map(|&idx| &m.insts[idx as usize].op)
            .collect();
        assert!(
            !ops.iter()
                .any(|op| matches!(op, Op::Bin(Bin::Shl | Bin::Or | Bin::LShr, _, _))),
            "pack/unpack not eliminated: {ops:?}"
        );
        // Constant i16 -> half -> i16 must fold to constant 0x3C00.
        let store_args = ops
            .iter()
            .find_map(|op| match op {
                Op::Call(f, args) if f_store == V::Func(*f) => Some(args),
                _ => None,
            })
            .expect("store present");
        assert_eq!(m.int_k(store_args[6]), Some((32, 0x3C00)));
    }

    #[test]
    fn write_half_preserve_chains_and_legacy_f32_to_f16_masks_collapse() {
        let mut m = Module {
            native_low_precision: true,
            ..Default::default()
        };
        let i8t = m.int(8);
        let i16t = m.int(16);
        let i32t = m.int(32);
        let f16t = m.half();
        let f32t = m.float();
        let void = m.void();
        let ptr_i8 = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_load_ty = m.func_ty(r_ty, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function(
            "dx.op.rawBufferLoad.i32",
            f_load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let f_store_ty = m.func_ty(
            void,
            vec![i32t, h_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
        );
        m.ptr(f_store_ty);
        let f_store = m.function(
            "dx.op.rawBufferStore.i32",
            f_store_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let f_leg_ty = m.func_ty(i32t, vec![i32t, f32t]);
        m.ptr(f_leg_ty);
        let f_legacy = m.function(
            "dx.op.legacyF32ToF16",
            f_leg_ty,
            Some(Attr::ReadNone),
            false,
        );
        let b = m.new_block();

        let undef_h = m.undef(h_ty);
        let undef32 = m.undef(i32t);
        let c0 = m.i32(0);
        let c16 = m.i32(16);
        let mask_lo = m.i32(0xFFFF);
        let mask_hi = m.i32(0xFFFF_0000);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_legacy = m.i32(130);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let h_one = m.f16(0x3C00);

        let loaded = m.call(b, f_load, vec![op_load, undef_h, c0, undef32, mask15, four]);
        let old = m.extract(b, loaded, 0);
        let raw_lo = m.extract(b, loaded, 1);
        let raw_hi = m.extract(b, loaded, 2);
        let raw_f = m.extract(b, loaded, 3);

        // Low-half write_half pattern: (old & 0xFFFF_0000) | (zext(h) & 0xFFFF), then read low half back.
        let lo_tr = m.cast(b, Cast::Trunc, raw_lo, i16t);
        let h0 = m.cast(b, Cast::Bitcast, lo_tr, f16t);
        let h0_add = m.bin(b, Bin::Add, h0, h_one);
        let h0_bits = m.cast(b, Cast::Bitcast, h0_add, i16t);
        let h0_z = m.cast(b, Cast::ZExt, h0_bits, i32t);
        let lo_masked = m.bin(b, Bin::And, h0_z, mask_lo);
        let keep_hi = m.bin(b, Bin::And, old, mask_hi);
        let packed_lo = m.bin(b, Bin::Or, keep_hi, lo_masked);
        let masked_lo = m.bin(b, Bin::And, packed_lo, mask_lo);
        let trunc_lo = m.cast(b, Cast::Trunc, masked_lo, i16t);
        let read_lo = m.cast(b, Cast::Bitcast, trunc_lo, f16t);
        let lo2 = m.bin(b, Bin::Add, read_lo, h_one);
        let lo2_bits = m.cast(b, Cast::Bitcast, lo2, i16t);
        let out_lo = m.cast(b, Cast::ZExt, lo2_bits, i32t);

        // High-half write_half pattern: (old & 0xFFFF) | ((zext(h) & 0xFFFF) << 16), then read high half back.
        let hi_tr = m.cast(b, Cast::Trunc, raw_hi, i16t);
        let h1 = m.cast(b, Cast::Bitcast, hi_tr, f16t);
        let h1_add = m.bin(b, Bin::Add, h1, h_one);
        let h1_bits = m.cast(b, Cast::Bitcast, h1_add, i16t);
        let h1_z = m.cast(b, Cast::ZExt, h1_bits, i32t);
        let hi_masked = m.bin(b, Bin::And, h1_z, mask_lo);
        let hi_sh = m.bin(b, Bin::Shl, hi_masked, c16);
        let keep_lo = m.bin(b, Bin::And, old, mask_lo);
        let packed_hi = m.bin(b, Bin::Or, keep_lo, hi_sh);
        let shr_hi = m.bin(b, Bin::LShr, packed_hi, c16);
        let trunc_hi = m.cast(b, Cast::Trunc, shr_hi, i16t);
        let read_hi = m.cast(b, Cast::Bitcast, trunc_hi, f16t);
        let hi2 = m.bin(b, Bin::Add, read_hi, h_one);
        let hi2_bits = m.cast(b, Cast::Bitcast, hi2, i16t);
        let out_hi = m.cast(b, Cast::ZExt, hi2_bits, i32t);

        // legacyF32ToF16 masked with 0xFFFF should drop the redundant And.
        let f_in = m.cast(b, Cast::Bitcast, raw_f, f32t);
        let leg = m.call(b, f_legacy, vec![op_legacy, f_in]);
        let leg_masked = m.bin(b, Bin::And, leg, mask_lo);

        m.call(
            b,
            f_store,
            vec![
                op_store, undef_h, c0, undef32, out_lo, out_hi, leg_masked, c0, mask15, four,
            ],
        );
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        let ops: Vec<&Op> = m.blocks[b]
            .body
            .iter()
            .map(|&idx| &m.insts[idx as usize].op)
            .collect();
        assert!(
            !ops.iter()
                .any(|op| matches!(op, Op::Bin(Bin::And | Bin::Or | Bin::Shl | Bin::LShr, _, _))),
            "write_half preserve chains or legacyF32ToF16 mask not eliminated: {ops:?}"
        );
    }

    /// The dominator tree `optimise` keeps across `merge` rounds (until `prune` makes a branch
    /// go one way) writes the module a tree made anew for every round writes (upstream #5017,
    /// mirroring this fork's `optimise` loop, extra passes included).
    #[test]
    fn a_tree_kept_across_rounds_writes_what_a_fresh_tree_writes() {
        for seed in 0..60u64 {
            let mut kept = tests::build_random_module(seed);
            kept.optimise(ALL);
            let mut fresh = tests::build_random_module(seed);
            let effects = fresh.effects();
            let facts = fresh.func_facts();
            let mut dead_clean = false;
            for _ in 0..4 {
                let mut changed = fresh.merge(ALL, &effects, &facts, &mut None);
                changed |= fresh.split_i64_pair_eq();
                changed |= fresh.retype_float_phis();
                changed |= fresh.simplify_guarded_uses(&effects);
                let pruned = fresh.prune();
                changed |= pruned;
                if changed {
                    dead_clean = false;
                }
                let reached = if !dead_clean {
                    dead_clean = true;
                    Some(fresh.drop_dead_insts(&effects))
                } else {
                    None
                };
                let simplified = fresh.simplify_cfg(reached);
                if simplified {
                    dead_clean = false;
                }
                changed |= simplified;
                if !changed {
                    break;
                }
            }
            if fresh.coalesce_raw_loads(&effects, &facts) {
                dead_clean = false;
                fresh.merge(ALL, &effects, &facts, &mut None);
            }
            if !dead_clean {
                fresh.drop_dead_insts(&effects);
            }
            fresh.drop_unused_functions();
            fresh.drop_unused_tables();
            kept.single_latches();
            fresh.single_latches();
            assert_eq!(kept.write(), fresh.write(), "seed {seed}");
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = tests::build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = tests::build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(
                    b,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    s.t.res_ret,
                    139,
                    &[h_srv, off, undef, mask, four],
                );
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four],
            );
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    struct RawHarness {
        m: Module,
        b: usize,
        i32t: Ty,
        handle: V,
        raw_load_fn: V,
        bin_i32_fn: V,
        sink_fn: V,
        write_fn: V,
        undef_i32: V,
    }

    fn mk_raw_harness() -> RawHarness {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);

        let mk_h_ty = m.func_ty(handle_ty, vec![]);
        let mk_h_fn = m.function("mk_handle", mk_h_ty, Some(Attr::ReadNone), false);
        let handle = m.call(b, mk_h_fn, vec![]);

        let raw_load_ty = m.func_ty(res_ret_ty, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let raw_load_fn = m.function(
            "dx.op.rawBufferLoad.f32",
            raw_load_ty,
            Some(Attr::ReadOnly),
            false,
        );

        let bin_i32_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_i32_fn = m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);

        let sink_ty = m.func_ty(void, vec![f32t]);
        let sink_fn = m.function("sink", sink_ty, None, false);

        let write_ty = m.func_ty(void, vec![]);
        let write_fn = m.function("barrier_or_store", write_ty, None, false);

        let undef_i32 = m.undef(i32t);

        RawHarness {
            m,
            b,
            i32t,
            handle,
            raw_load_fn,
            bin_i32_fn,
            sink_fn,
            write_fn,
            undef_i32,
        }
    }

    impl RawHarness {
        fn raw_load(&mut self, addr: V) -> (V, V) {
            let op = self.m.i32(139);
            let mask = self.m.i8(1);
            let align = self.m.i32(4);
            let call = self.m.call(
                self.b,
                self.raw_load_fn,
                vec![op, self.handle, addr, self.undef_i32, mask, align],
            );
            let val = self.m.extract(self.b, call, 0);
            (call, val)
        }

        fn umin(&mut self, a: V, b: V) -> V {
            let op = self.m.i32(40);
            self.m.call(self.b, self.bin_i32_fn, vec![op, a, b])
        }

        fn sink(&mut self, v: V) {
            self.m.call(self.b, self.sink_fn, vec![v]);
        }

        fn unknown_i32(&mut self, name: &str) -> V {
            let ft = self.m.func_ty(self.i32t, vec![]);
            let f = self.m.function(name, ft, Some(Attr::ReadOnly), false);
            self.m.call(self.b, f, vec![])
        }

        fn count_raw_loads(&self) -> Vec<u8> {
            self.m.blocks[self.b]
                .body
                .iter()
                .filter_map(|&i| {
                    let Op::Call(f, ref args) = self.m.insts[i as usize].op else {
                        return None;
                    };
                    (self.m.funcs[f as usize].name == "dx.op.rawBufferLoad.f32")
                        .then(|| self.m.int_k(args[4]).unwrap().1 as u8)
                })
                .collect()
        }
    }

    #[test]
    fn coalesce_merges_out_of_order_bounded_loads_into_load4() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask);
        let clamp = h.m.i32(0x7FFF_FFC0);
        let mut vals = Vec::new();
        for off in [8u32, 0, 12, 4] {
            let k = h.m.i32(off);
            let addr = h.m.bin(h.b, Bin::Add, base, k);
            let clamped = h.umin(addr, clamp);
            let (_, v) = h.raw_load(clamped);
            vals.push(v);
        }
        for v in vals {
            h.sink(v);
        }

        assert_eq!(h.count_raw_loads(), vec![1, 1, 1, 1]);
        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![15]);
    }

    #[test]
    fn coalesce_skips_unbounded_dynamic_base_that_can_wrap() {
        let mut h = mk_raw_harness();
        let base = h.unknown_i32("base");
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn coalesce_skips_shifted_run_when_later_offset_can_overflow() {
        let mut h = mk_raw_harness();
        let shift = h.m.i32(0xFFFF_FFFE);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let off_v = h.m.i32(off);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn coalesce_merges_bounded_shifted_run() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let raw_shift = h.unknown_i32("shift");
        let m16 = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, m16);
        let shift = h.m.bin(h.b, Bin::And, raw_shift, m16);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let k = h.m.i32(off);
            let off_v = h.m.bin(h.b, Bin::Add, base, k);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![3]);
    }

    #[test]
    fn coalesce_does_not_cross_write_barrier() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask);
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let (_, v0) = h.raw_load(a0);
        h.m.call(h.b, h.write_fn, vec![]);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn umin_folds_when_upper_bound_proves_clamp_redundant() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let mask = h.m.i32(0xFFFF);
        let masked = h.m.bin(h.b, Bin::And, x, mask);
        let sh = h.m.i32(4);
        let shifted = h.m.bin(h.b, Bin::Shl, masked, sh);
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(shifted, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 0);
    }

    #[test]
    fn umin_preserved_when_value_can_exceed_bound() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(x, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 1);
    }
}

#[cfg(test)]
mod legacy_mul_fold_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_legacy_mul(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, b_val, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn emit_legacy_mul_fmin(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let f32t = s.t.f32;
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let fa = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[a]);
        let fb = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[b_val]);
        let mn = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[fa, fb]);
        let z = s.m.cmp(b, pred::OEQ, mn, zero);
        s.m.select(b, z, zero, m)
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn sink_f32(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    fn load_two_u32s(s: &mut Shader, b: usize) -> (V, V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(3);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[h, zero, undef, mask, four],
        );
        (s.m.extract(b, r, 0), s.m.extract(b, r, 1))
    }

    #[test]
    fn bit_exact_oracle_under_ftz0_and_ftz1() {
        let flush = |bits: u32, ftz: bool| -> u32 {
            if ftz && (bits & 0x7f80_0000) == 0 && (bits & 0x007f_ffff) != 0 {
                bits & 0x8000_0000
            } else {
                bits
            }
        };
        let eval_mul = |a_bits: u32, b_bits: u32, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            flush((a * b).to_bits(), ftz)
        };
        let eval_mleg = |a_bits: u32, b_bits: u32, single: bool, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            let zero = if single {
                a == 0.0
            } else {
                a == 0.0 || b == 0.0
            };
            if zero {
                0u32
            } else {
                eval_mul(a_bits, b_bits, ftz)
            }
        };
        let sample_bits: &[u32] = &[
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x007f_ffff, // +max subnormal
            0x807f_ffff, // -max subnormal
            0x0080_0000, // +MIN_POSITIVE
            0x8080_0000, // -MIN_POSITIVE
            0x3f00_0000, // +0.5
            0xbf00_0000, // -0.5
            0x3f80_0000, // +1.0
            0xbf80_0000, // -1.0
            0x4000_0000, // +2.0
            0x7f7f_ffff, // +MAX
            0xff7f_ffff, // -MAX
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // qNaN
            0x7f80_0001, // sNaN
        ];
        let is_nonneg_finite = |bits: u32| (bits >> 31) == 0 && (bits & 0x7f80_0000) < 0x7f80_0000;
        let is_pos_normal = |bits: u32| (0x0080_0000..0x7f80_0000).contains(&bits);
        let is_nonneg_or_nan = |bits: u32| {
            let f = f32::from_bits(bits);
            f.is_nan() || (bits >> 31) == 0
        };

        for ftz in [false, true] {
            for &a in sample_bits {
                // Rule 0: squaring (`a == b`), both single and two-factor guard.
                for single in [false, true] {
                    assert_eq!(
                        eval_mleg(a, a, single, ftz),
                        eval_mul(a, a, ftz),
                        "square a={a:#010x} single={single} ftz={ftz}"
                    );
                }
                for &b in sample_bits {
                    // Rule 1: both finite and nonneg_zero.
                    if is_nonneg_finite(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "both_nonneg_finite a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 2: one strictly positive normal constant, other nonneg_zero (may be +Inf/NaN).
                    if is_pos_normal(a) && is_nonneg_or_nan(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "pos_const_nonneg a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 3: single-factor guard on `a` (nonneg_zero, may be +Inf/NaN) and `b` finite nonneg_zero.
                    if is_nonneg_or_nan(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, true, ftz),
                            eval_mul(a, b, ftz),
                            "single_guard a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn folds_all_bit_exact_positive_cases() {
        let run_case = |kind: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let two = s.m.f32(2.0f32.to_bits());

            let out = match kind {
                // 0: saturate(x) * saturate(y)
                0 => emit_legacy_mul(&mut s, b, sat_x, sat_y),
                // 1: (1.0 - saturate(x)) * saturate(y)
                1 => {
                    let inv = s.m.bin(b, Bin::Sub, one, sat_x);
                    emit_legacy_mul(&mut s, b, inv, sat_y)
                }
                // 2: FAbs(x) * 0.5 (single-factor guard after const-fold of 0.5 == 0.0)
                2 => emit_legacy_mul(&mut s, b, abs_x, half),
                // 3: UiToFp(u32) * 2.0
                3 => {
                    let u = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, u, two)
                }
                // 4: Sqrt(FAbs(x)) * 0.5
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[abs_x]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Exp(saturate(x)) * saturate(y)
                5 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sat_x]);
                    emit_legacy_mul(&mut s, b, ex, sat_y)
                }
                // 6: FMax(x, 0.001) * 0.5
                6 => {
                    let eps = s.m.f32(0.001f32.to_bits());
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, eps]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 7: (x * x) * 2.0
                7 => {
                    let sq = s.m.bin(b, Bin::Mul, xf, xf);
                    emit_legacy_mul(&mut s, b, sq, two)
                }
                // 8: (saturate(x) / 255.0) * saturate(y)
                8 => {
                    let k255 = s.m.f32(255.0f32.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, sat_x, k255);
                    emit_legacy_mul(&mut s, b, q, sat_y)
                }
                // 9: squaring `mleg(xf, xf)` (e.g. equal factors after CSE)
                9 => emit_legacy_mul(&mut s, b, xf, xf),
                // 10: Rsqrt(FAbs(x)) * 0.5 (unbounded nonneg_zero with positive normal const)
                _ => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[abs_x]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for kind in 0..=10u8 {
            assert_eq!(
                run_case(kind),
                0,
                "positive case {kind} must fold away select"
            );
        }
    }

    #[test]
    fn refuses_all_unsafe_neg_zero_subnormal_inf_nan_traps() {
        let run_trap = |trap: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let neg_half = s.m.f32((-0.5f32).to_bits());
            let zero = s.m.f32(0);

            let out = match trap {
                // 0: FMax(x, +0.0) can preserve -0.0 under IEEE-754-2008 maxNum
                0 => {
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, zero]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 1: SiToFp can be negative -> (-1.0) * (+0.0) = -0.0
                1 => {
                    let si = s.m.cast(b, Cast::SiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, si, sat_x)
                }
                // 2: negative constant factor (-0.5) * (+0.0) = -0.0
                2 => emit_legacy_mul(&mut s, b, sat_x, neg_half),
                // 3: dynamic value capped by a positive subnormal can be +0.0/subnormal -> (+0.0) * (+Inf) = NaN
                3 => {
                    let sub = s.m.f32(0x0000_0001);
                    let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
                    let small = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[sat_y, sub]);
                    emit_legacy_mul(&mut s, b, abs_x, small)
                }
                // 4: Sqrt(unknown) can return -0.0 for x = -0.0
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[xf]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Rsqrt(unknown) can return -Inf for x = -0.0
                5 => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[xf]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
                // 6: Exp(unknown) can be +Inf -> (+Inf) * (+0.0) = NaN
                6 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[xf]);
                    emit_legacy_mul(&mut s, b, ex, sat_x)
                }
                // 7: FDiv by tiny normal constant (1e-35) can overflow UiToFp to +Inf
                7 => {
                    let ui = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    let tiny = s.m.f32(1e-35f32.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, ui, tiny);
                    emit_legacy_mul(&mut s, b, q, sat_x)
                }
                // 8: FDiv sat_x / f32::MIN_POSITIVE hits bound 0 - (-126) = 126 (must stay unbounded)
                8 => {
                    let min_pos = s.m.f32(f32::MIN_POSITIVE.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, sat_x, min_pos);
                    emit_legacy_mul(&mut s, b, q, sat_x)
                }
                // 9: FAbs(x) * saturate(y): FAbs(x) can be +Inf, and +Inf * +0.0 = NaN
                9 => emit_legacy_mul(&mut s, b, abs_x, sat_x),
                // 10: arbitrary unknown floats
                10 => emit_legacy_mul(&mut s, b, xf, yf),
                // 11: Round(unknown) can return -0.0 for x = -0.1
                11 => {
                    let rn = s.op(b, "unary.f32", Attr::ReadNone, f32t, 26, &[xf]);
                    emit_legacy_mul(&mut s, b, rn, half)
                }
                // 12: Frc(unknown) can be NaN for x = ±Inf
                _ => {
                    let fr = s.op(b, "unary.f32", Attr::ReadNone, f32t, 22, &[xf]);
                    emit_legacy_mul(&mut s, b, fr, sat_x)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for trap in 0..=12u8 {
            assert_eq!(run_trap(trap), 1, "unsafe trap {trap} MUST NOT fold");
        }

        // Direct two-factor check: positive subnormal constant is NOT treated as
        // `is_pos_normal_f32_const`, so `mleg(FAbs(x), +min_subnormal)` must not fold.
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, _) = load_two_u32s(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
        let sub = s.m.f32(0x0000_0001);
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, abs_x, sub);
        let az = s.m.cmp(b, pred::OEQ, abs_x, zero);
        let bz = s.m.cmp(b, pred::OEQ, sub, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        assert_eq!(s.m.fold_legacy_mul_select(z, zero, m), None);

        // `FMin(FAbs(a), FAbs(b)) == 0.0` guard must NOT fold even for non-negative
        // finite factors (DXIL allows FMin to flush subnormals such as 0x0000_0001
        // while fmul(0x0000_0001, f32::MAX) may stay non-zero).
        let mut s_fmin = Shader::new(false);
        let bf = s_fmin.entry;
        let f32t = s_fmin.t.f32;
        let (xi, yi) = load_two_u32s(&mut s_fmin, bf);
        let xf = s_fmin.m.cast(bf, Cast::Bitcast, xi, f32t);
        let yf = s_fmin.m.cast(bf, Cast::Bitcast, yi, f32t);
        let sat_x = s_fmin.op(bf, "saturate.f32", Attr::ReadNone, f32t, 7, &[xf]);
        let sat_y = s_fmin.op(bf, "saturate.f32", Attr::ReadNone, f32t, 7, &[yf]);
        let out_fmin = emit_legacy_mul_fmin(&mut s_fmin, bf, sat_x, sat_y);
        sink_f32(&mut s_fmin, bf, out_fmin);
        let min_sub = s_fmin.m.f32(0x0000_0001);
        let fmax = s_fmin.m.f32(f32::MAX.to_bits());
        let out_sub = emit_legacy_mul_fmin(&mut s_fmin, bf, min_sub, fmax);
        sink_f32(&mut s_fmin, bf, out_sub);
        s_fmin.m.terminate(bf, Term::Ret);
        s_fmin.m.optimise(FOLD | DEAD);
        assert_eq!(
            count_selects(&s_fmin.m),
            2,
            "FMin(FAbs(a), FAbs(b)) == 0 guard must keep select (including 0x0000_0001 * f32::MAX)"
        );
    }
}

#[cfg(test)]
mod fold_tests {
    use super::*;
    use crate::emit::lower;

    /// `main` with one block, a read of an input (`bufferLoad` of the
    /// input's number) and a store.
    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    impl Kit {
        /// Input `n`.
        fn input(&mut self, n: u32) -> V {
            let n = self.m.i32(n);
            self.m.call(self.b, self.reads, vec![n, n])
        }

        fn store(&mut self, v: V) {
            let ty = self.m.type_of(v);
            let v = match self.m.int_bits(ty) {
                Some(32) => v,
                Some(_) => {
                    let i32t = self.m.int(32);
                    self.m.cast(self.b, Cast::ZExt, v, i32t)
                }
                None => panic!("an integer"),
            };
            let z = self.m.i32(0);
            self.m.call(self.b, self.writes, vec![z, v]);
        }

        /// `dx.op.<name>` of `opcode` and `args`.
        fn op(&mut self, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            let mut params = vec![i32t];
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self
                .m
                .function(&format!("dx.op.{name}"), fty, Some(Attr::ReadNone), false);
            let mut call = vec![self.m.i32(opcode)];
            call.extend_from_slice(args);
            self.m.call(self.b, f, call)
        }
    }

    /// Runs `m` on `inputs`: the values it stores, in order.
    fn run(m: &Module, inputs: &[u32]) -> Vec<u64> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut stored = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(_) => m.int_k(v).expect("an integer constant").1,
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..1000 {
            let blk = &m.blocks[b];
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty).unwrap_or(0);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let shift = || {
                            assert!(y < u64::from(bits), "a shift by the width or more");
                            y
                        };
                        let r = match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x / y,
                            Bin::URem => x % y,
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            Bin::Shl => x << shift(),
                            Bin::LShr => x >> shift(),
                            Bin::AShr => (signed(bits, x) >> shift()) as u64,
                            Bin::SDiv => panic!("no signed division here"),
                        };
                        r & mask(bits)
                    }
                    Op::Cmp(p, x, y) => {
                        let w = m.int_bits(m.type_of(*x)).expect("integers");
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let (sx, sy) = (signed(w, x), signed(w, y));
                        u64::from(match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IUGT => x > y,
                            pred::IUGE => x >= y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::SGT => sx > sy,
                            pred::SGE => sx >= sy,
                            pred::SLT => sx < sy,
                            _ => sx <= sy,
                        })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from = m.int_bits(m.type_of(*x)).expect("integers");
                        let x = eval(&vals, *x);
                        match op {
                            Cast::SExt => signed(from, x) as u64 & mask(bits),
                            _ => x & mask(bits),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let x = |n: usize| a[n] as u32;
                        u64::from(match (m.funcs[*f as usize].name.as_str(), x(0)) {
                            ("dx.op.bufferLoad.i32", n) => inputs[n as usize],
                            ("dx.op.bufferStore.i32", _) => {
                                stored.push(a[1]);
                                0
                            }
                            ("dx.op.unaryBits.i32", 31) => x(1).count_ones(),
                            ("dx.op.unaryBits.i32", 32) if x(1) == 0 => u32::MAX,
                            ("dx.op.unaryBits.i32", 32) => x(1).trailing_zeros(),
                            ("dx.op.unary.i32", 30) => x(1).reverse_bits(),
                            ("dx.op.binary.i32", 37) => (x(1) as i32).max(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 38) => (x(1) as i32).min(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 39) => x(1).max(x(2)),
                            ("dx.op.binary.i32", 40) => x(1).min(x(2)),
                            (name, code) => panic!("a call the tests do not make: {name} {code}"),
                        })
                    }
                    op => panic!("an instruction the tests do not make: {op:?}"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => return stored,
                Term::Br(t) => t,
                Term::CondBr(c, t, _) if eval(&vals, c) != 0 => t,
                Term::CondBr(_, _, f) => f,
            };
        }
        panic!("still running")
    }

    /// Inputs for four reads: the edges of 32-bit arithmetic against each
    /// other, and some others.
    fn inputs() -> Vec<[u32; 4]> {
        const EDGES: [u32; 16] = [
            0,
            1,
            2,
            7,
            31,
            32,
            33,
            63,
            64,
            255,
            4096,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xffff_fffe,
            0xffff_ffff,
        ];
        let mut all = Vec::new();
        for a in EDGES {
            for b in EDGES {
                all.push([a, b, a ^ b.rotate_left(7), b.wrapping_sub(a)]);
            }
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..256 {
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng as u32
            };
            all.push([next(), next() >> (next() & 31), next(), next() & 63]);
        }
        all
    }

    /// Makes a program with `build` twice and cleans one up with
    /// `passes`: both store the same for every input. The clean one, with
    /// what `build` returned.
    fn same<T>(passes: u32, build: impl Fn(&mut Kit) -> T) -> (Module, T) {
        let mut plain = kit();
        build(&mut plain);
        plain.m.terminate(plain.b, Term::Ret);
        let mut k = kit();
        let made = build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(passes);
        for inputs in inputs() {
            assert_eq!(
                run(&plain.m, &inputs),
                run(&k.m, &inputs),
                "inputs {inputs:#x?}"
            );
        }
        k.m.write();
        (k.m, made)
    }

    /// The instructions of the blocks reached.
    fn ops(m: &Module) -> Vec<&Op> {
        let reached = m.reached();
        let blocks = m.blocks.iter().enumerate().filter(|(b, _)| reached[*b]);
        blocks
            .flat_map(|(_, blk)| blk.phis.iter().chain(&blk.body))
            .map(|&i| &m.insts[i as usize].op)
            .collect()
    }

    /// The values stored, in order (as the program's operands).
    fn stored(m: &Module) -> Vec<V> {
        ops(m)
            .into_iter()
            .filter_map(|op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name.contains("Store") => Some(args[1]),
                _ => None,
            })
            .collect()
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
        ops(m).into_iter().filter(|op| f(op)).count()
    }

    fn calls(m: &Module, name: &str) -> usize {
        count(
            m,
            |op| matches!(op, Op::Call(f, _) if m.funcs[*f as usize].name == name),
        )
    }

    #[test]
    fn constants_added_in_a_row_are_one_sum() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (big, five, seven, three, minus3) = (
                k.m.i32(17336),
                k.m.i32(5),
                k.m.i32(7),
                k.m.i32(3),
                k.m.i32(-3i32 as u32),
            );
            let a = k.m.bin(k.b, Bin::Add, x, big);
            let a = k.m.bin(k.b, Bin::Sub, a, big);
            k.store(a);
            let b = k.m.bin(k.b, Bin::Sub, x, five);
            let b = k.m.bin(k.b, Bin::Add, seven, b);
            k.store(b);
            let c = k.m.bin(k.b, Bin::Add, three, x);
            let c = k.m.bin(k.b, Bin::Add, c, minus3);
            k.store(c);
            // `k - x` is not `x + k`.
            let d = k.m.bin(k.b, Bin::Sub, five, x);
            let d = k.m.bin(k.b, Bin::Add, d, seven);
            k.store(d);
            x
        });
        let s = stored(&m);
        assert_eq!((s[0], s[2]), (x, x));
        let two = m.consts.iter().position(|c| c.1 == Const::Int(2));
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::Add, a, V::Const(k))
            if a == x && Some(k as usize) == two)
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::Add, ..)));
    }

    #[test]
    fn a_value_less_itself_is_zero() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let a = k.m.bin(k.b, Bin::Sub, x, x);
            let b = k.m.bin(k.b, Bin::Xor, x, x);
            k.store(a);
            k.store(b);
            let y = k.input(1);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let yes = k.m.bool(true);
            let nc = k.m.bin(k.b, Bin::Xor, c, yes);
            let both = k.m.bin(k.b, Bin::And, c, nc);
            let either = k.m.bin(k.b, Bin::Or, nc, c);
            k.store(both);
            k.store(either);
        });
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(..) | Op::Cmp(..))), 0);
    }

    #[test]
    fn unsigned_division_by_a_power_of_two_shifts() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            for (op, d) in [
                (Bin::UDiv, 8),
                (Bin::UDiv, 0x8000_0000),
                (Bin::UDiv, 6),
                (Bin::URem, 32),
                (Bin::URem, 1),
                (Bin::URem, 0x8000_0000),
                (Bin::URem, 12),
            ] {
                let d = k.m.i32(d);
                let r = k.m.bin(k.b, op, x, d);
                k.store(r);
            }
        });
        let div = |op: &&Op, n: Bin| matches!(op, Op::Bin(b, ..) if *b == n);
        let ops = ops(&m);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::UDiv)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::URem)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::LShr)).count(), 2);
    }

    #[test]
    fn shifts_there_and_back_that_drop_nothing() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let (k8, k12, k16, ff, ffff, wider) = (
                k.m.i32(8),
                k.m.i32(12),
                k.m.i32(16),
                k.m.i32(0xff),
                k.m.i32(0xffff),
                k.m.i32(0x1ffff),
            );
            // ((x << 16) >> 16) & 0xffff: x & 0xffff.
            let up = k.m.bin(k.b, Bin::Shl, x, k16);
            let back = k.m.bin(k.b, Bin::LShr, up, k16);
            let a = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(a);
            // A mask with a bit the shifts clear stays.
            let b = k.m.bin(k.b, Bin::And, wider, back);
            k.store(b);
            // ((x & 0xff) << 8) >> 12: (x & 0xff) >> 4.
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let up = k.m.bin(k.b, Bin::Shl, low, k8);
            let c = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(c);
            let up = k.m.bin(k.b, Bin::Shl, low, k12);
            let d = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(d);
            // x unbounded: (x << 8) >> 12 stays.
            let up = k.m.bin(k.b, Bin::Shl, x, k8);
            let e = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::And, ..)))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[4].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::Shl, ..)))
        );
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::Shl, ..))), 2);
    }

    #[test]
    fn masks_and_compares_of_bounded_values() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (k15, k16, k17, k28, ff, fff, one) = (
                k.m.i32(15),
                k.m.i32(16),
                k.m.i32(17),
                k.m.i32(28),
                k.m.i32(0xff),
                k.m.i32(0xfff),
                k.m.i32(1),
            );
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let a = k.m.bin(k.b, Bin::And, fff, low);
            k.store(a);
            let top = k.m.bin(k.b, Bin::LShr, x, k28);
            let b = k.m.bin(k.b, Bin::And, top, k15);
            k.store(b);
            let bit = k.m.cmp(k.b, pred::IULT, x, y);
            let wide = k.m.cast(k.b, Cast::ZExt, bit, i32t);
            let c = k.m.bin(k.b, Bin::And, wide, one);
            k.store(c);
            // A sum of two bounded values, a select of them, UMin.
            let sum = k.m.bin(k.b, Bin::Add, top, wide);
            for p in [
                pred::IULT,
                pred::IULE,
                pred::NE,
                pred::IUGE,
                pred::IUGT,
                pred::EQ,
                pred::SLT,
            ] {
                let c = k.m.cmp(k.b, p, sum, k17);
                k.store(c);
            }
            let sel = k.m.select(k.b, bit, top, low);
            let k256 = k.m.i32(256);
            let d = k.m.cmp(k.b, pred::IULT, sel, k256);
            k.store(d);
            let min = k.op("binary.i32", i32t, 40, &[y, k15]);
            let e = k.m.cmp(k.b, pred::IULT, min, k16);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(
            m.insts[s[0].inst()].op,
            Op::Bin(Bin::And, _, V::Const(_))
        ));
        assert!(matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::LShr, ..)));
        assert!(matches!(m.insts[s[2].inst()].op, Op::Cast(Cast::ZExt, _)));
        // Seven compares with 17: all but the signed one are constants.
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 2);
    }

    #[test]
    fn the_low_bits_of_a_sum_with_an_aligned_term() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (minus32, k31, k32, k5, k64) = (
                k.m.i32(-32i32 as u32),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(5),
                k.m.i32(64),
            );
            let aligned = k.m.bin(k.b, Bin::And, x, minus32);
            let lane = k.m.bin(k.b, Bin::And, y, k31);
            let sum = k.m.bin(k.b, Bin::Add, aligned, lane);
            let a = k.m.bin(k.b, Bin::URem, sum, k32);
            k.store(a);
            let up = k.m.bin(k.b, Bin::Shl, x, k5);
            let sum = k.m.bin(k.b, Bin::Add, y, up);
            let b = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(b);
            let times = k.m.bin(k.b, Bin::Mul, k64, x);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let c = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(c);
            // Aligned to 16 only: stays.
            let k16 = k.m.i32(16);
            let times = k.m.bin(k.b, Bin::Mul, x, k16);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let d = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(d);
            lane
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        for v in &s[..3] {
            let Op::Bin(Bin::And, a, _) = m.insts[v.inst()].op else {
                panic!("a mask")
            };
            assert!(matches!(m.insts[a.inst()].op, Op::Call(..)), "of the read");
        }
        assert!(
            matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, V::Inst(a), _)
            if matches!(m.insts[a as usize].op, Op::Bin(Bin::Add, ..)))
        );
    }

    #[test]
    fn compares_with_zero_of_counts_minima_and_selects() {
        let (m, (x, c)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, k4096, ones, five, two, one) = (
                k.m.i32(0),
                k.m.i32(4096),
                k.m.i32(u32::MAX),
                k.m.i32(5),
                k.m.i32(2),
                k.m.i32(1),
            );
            let min = k.op("binary.i32", i32t, 40, &[k4096, x]);
            let a = k.m.cmp(k.b, pred::NE, min, z);
            k.store(a);
            // UMin with zero is zero: not x's test.
            let min0 = k.op("binary.i32", i32t, 40, &[x, z]);
            let a0 = k.m.cmp(k.b, pred::EQ, z, min0);
            k.store(a0);
            let n = k.op("unaryBits.i32", i32t, 31, &[x]);
            let b = k.m.cmp(k.b, pred::EQ, n, z);
            k.store(b);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let sel = k.m.select(k.b, c, ones, z);
            for (p, kv) in [
                (pred::EQ, ones),
                (pred::NE, ones),
                (pred::EQ, z),
                (pred::NE, z),
                (pred::EQ, five),
                (pred::NE, five),
            ] {
                let t = k.m.cmp(k.b, p, sel, kv);
                k.store(t);
            }
            let sel = k.m.select(k.b, c, one, two);
            let t = k.m.cmp(k.b, pred::EQ, two, sel);
            k.store(t);
            (x, c)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Cmp(pred::NE, a, _) if a == x));
        assert!(matches!(m.insts[wide(s[2]).inst()].op, Op::Cmp(pred::EQ, a, _) if a == x));
        let not_c = |v: V| matches!(m.insts[v.inst()].op, Op::Bin(Bin::Xor, a, _) if a == c);
        assert_eq!(wide(s[3]), c);
        assert!(not_c(wide(s[4])));
        assert!(not_c(wide(s[5])));
        assert_eq!(wide(s[6]), c);
        assert_eq!(
            (m.int_k(s[7]), m.int_k(s[8])),
            (Some((32, 0)), Some((32, 1)))
        );
        assert!(not_c(wide(s[9])));
        assert_eq!(count(&m, |op| matches!(op, Op::Select(..))), 0);
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 0);
    }

    #[test]
    fn selects_of_bits_and_on_opposites() {
        let (m, (c, d)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (yes, no) = (k.m.bool(true), k.m.bool(false));
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let d = k.m.cmp(k.b, pred::SLT, x, y);
            let a = k.m.select(k.b, c, no, yes);
            k.store(a);
            let b = k.m.select(k.b, c, yes, d);
            k.store(b);
            let e = k.m.select(k.b, c, d, no);
            k.store(e);
            let not_c = k.m.bin(k.b, Bin::Xor, yes, c);
            let f = k.m.select(k.b, not_c, x, y);
            k.store(f);
            (c, d)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Bin(Bin::Xor, a, _) if a == c));
        assert!(
            matches!(m.insts[wide(s[1]).inst()].op, Op::Bin(Bin::Or, a, b) if (a, b) == (c, d))
        );
        assert!(
            matches!(m.insts[wide(s[2]).inst()].op, Op::Bin(Bin::And, a, b) if (a, b) == (c, d))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Select(a, ..) if a == c));
    }

    #[test]
    fn integer_intrinsics_of_constants() {
        let (m, _) = same(ALL, |k| {
            let i32t = k.m.int(32);
            let (z, one, minus1, f0) = (k.m.i32(0), k.m.i32(1), k.m.i32(u32::MAX), k.m.i32(0xf0));
            for (name, code, args) in [
                ("unaryBits.i32", 31, vec![f0]),
                ("unaryBits.i32", 31, vec![minus1]),
                ("unaryBits.i32", 32, vec![z]),
                ("unaryBits.i32", 32, vec![f0]),
                ("unary.i32", 30, vec![one]),
                ("binary.i32", 37, vec![minus1, one]),
                ("binary.i32", 38, vec![minus1, one]),
                ("binary.i32", 39, vec![minus1, one]),
                ("binary.i32", 40, vec![minus1, one]),
            ] {
                let r = k.op(name, i32t, code, &args);
                k.store(r);
            }
        });
        let s: Vec<_> = stored(&m)
            .into_iter()
            .map(|v| m.int_k(v).expect("a constant").1)
            .collect();
        assert_eq!(
            s,
            [
                4,
                32,
                0xffff_ffff,
                4,
                0x8000_0000,
                1,
                0xffff_ffff,
                0xffff_ffff,
                1
            ]
        );
    }

    #[test]
    fn counts_of_masks_and_of_split_selects() {
        let (m, (x, sh)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, one, k31, k32, ones) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(u32::MAX),
            );
            // `v_mbcnt` of all lanes: the bits below `x`, all from 32 on.
            let sh = k.m.bin(k.b, Bin::And, x, k31);
            let bit = k.m.bin(k.b, Bin::Shl, one, sh);
            let below = k.m.bin(k.b, Bin::Sub, bit, one);
            let a = k.op("unaryBits.i32", i32t, 31, &[below]);
            k.store(a);
            let full = k.m.cmp(k.b, pred::IUGE, x, k32);
            let mask = k.m.select(k.b, full, ones, below);
            let b = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b);
            let low = k.m.cmp(k.b, pred::IULT, x, k32);
            let mask = k.m.select(k.b, low, below, ones);
            let b2 = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b2);
            // The count of the high half: what x passes 32 by.
            let less = k.m.bin(k.b, Bin::Sub, x, k32);
            let over = k.m.select(k.b, low, z, less);
            let c = k.m.bin(k.b, Bin::Add, b, over);
            k.store(c);
            let min = k.op("binary.i32", i32t, 40, &[x, k32]);
            let c2 = k.m.bin(k.b, Bin::Add, over, min);
            k.store(c2);
            // Counts of the two sides of a select.
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let s0 = k.m.select(k.b, c, z, y);
            let s1 = k.m.select(k.b, c, y, z);
            let (n0, n1) = (
                k.op("unaryBits.i32", i32t, 31, &[s0]),
                k.op("unaryBits.i32", i32t, 31, &[s1]),
            );
            let d = k.m.bin(k.b, Bin::Add, n0, n1);
            k.store(d);
            (x, sh)
        });
        let s = stored(&m);
        assert_eq!(s[0], sh);
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Select(_, k, v) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Select(_, v, k) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert_eq!((s[3], s[4]), (x, x));
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 1);
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_and_the_ballot() {
        for (lanes, known) in [(Some(32), 4), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_HOST_WAVE.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let four = k.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            let k32 = k.m.i32(32);
            let low = k.m.cmp(k.b, pred::IULT, lane, k32);
            k.store(low);
            let yes = k.m.bool(true);
            let ballot = k.op("waveActiveBallot", four, 116, &[yes]);
            for n in 0..4 {
                let w = k.m.extract(k.b, ballot, n);
                k.store(w);
            }
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            lower::TEST_HOST_WAVE.set(before);
            let s = stored(&k.m);
            let constants = s.iter().filter(|&&v| k.m.int_k(v).is_some()).count();
            assert_eq!(constants, known, "{lanes:?} lanes");
            k.m.write();
        }
    }

    /// `build`'s program cleaned up with every pass (not run: what it
    /// does is not defined for every input).
    fn cleaned(build: impl Fn(&mut Kit)) -> Module {
        let mut k = kit();
        build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(ALL);
        k.m.write();
        k.m
    }

    #[test]
    fn division_by_zero_is_left_as_it_is() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (z, eight) = (k.m.i32(0), k.m.i32(8));
            for op in [Bin::UDiv, Bin::URem] {
                for a in [x, eight] {
                    let r = k.m.bin(k.b, op, a, z);
                    k.store(r);
                }
            }
        });
        let div = |n: Bin| count(&m, |op| matches!(op, Op::Bin(b, ..) if *b == n));
        assert_eq!((div(Bin::UDiv), div(Bin::URem)), (2, 2));
        assert_eq!(div(Bin::LShr) + div(Bin::And), 0);
    }

    #[test]
    fn shifts_by_the_width_or_more_are_left_as_they_are() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (one, k32, k33, ffff) = (k.m.i32(1), k.m.i32(32), k.m.i32(33), k.m.i32(0xffff));
            // Of constants: not folded.
            let a = k.m.bin(k.b, Bin::Shl, one, k32);
            k.store(a);
            let b = k.m.bin(k.b, Bin::LShr, ffff, k33);
            k.store(b);
            // No bound from a shift by 32: the mask and the compare stay.
            let top = k.m.bin(k.b, Bin::LShr, x, k32);
            let c = k.m.bin(k.b, Bin::And, top, one);
            k.store(c);
            let d = k.m.cmp(k.b, pred::IULT, top, one);
            k.store(d);
            // Not a shift pair that drops nothing.
            let up = k.m.bin(k.b, Bin::Shl, x, k32);
            let back = k.m.bin(k.b, Bin::LShr, up, k32);
            let e = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(e);
        });
        let by_32_or_more = |n: Bin| {
            count(&m, |op| {
                matches!(op, Op::Bin(b, _, s) if *b == n
                && m.int_k(*s).is_some_and(|(_, s)| s >= 32))
            })
        };
        assert_eq!((by_32_or_more(Bin::Shl), by_32_or_more(Bin::LShr)), (2, 3));
        assert!(stored(&m).iter().all(|&v| m.int_k(v).is_none()));
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::And, ..))), 2);
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 1);
    }

    #[test]
    fn masks_of_no_bits_and_of_every_bit() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (z, all, ff) = (k.m.i32(0), k.m.i32(u32::MAX), k.m.i32(0xff));
            let low = k.m.bin(k.b, Bin::And, x, ff);
            for v in [x, low] {
                for (op, mask) in [(Bin::And, z), (Bin::And, all), (Bin::Or, z), (Bin::Or, all)] {
                    let r = k.m.bin(k.b, op, v, mask);
                    k.store(r);
                    let r = k.m.bin(k.b, op, mask, v);
                    k.store(r);
                }
            }
            x
        });
        let s = stored(&m);
        for (n, &v) in s.iter().enumerate() {
            let k = match n % 8 {
                0 | 1 => Some(0),
                6 | 7 => Some(u64::from(u32::MAX)),
                _ => None,
            };
            assert_eq!(m.int_k(v).map(|k| k.1), k, "store {n}");
        }
        // Of every bit, and with no bits, the value itself.
        assert!(s[2..6].iter().all(|&v| v == x));
        assert!(s[10..14].iter().all(|&v| v == s[10]));
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_at_31() {
        // On a host of 32 lanes, compares of the lane with 32 are constants;
        // with 31, the lane's own top value, they are not.
        for (lanes, known) in [(Some(32), 3), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_HOST_WAVE.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            for (p, n) in [
                (pred::IULT, 32),
                (pred::IUGE, 32),
                (pred::EQ, 32),
                (pred::IULT, 31),
                (pred::IUGE, 31),
                (pred::EQ, 31),
                (pred::IULE, 31),
            ] {
                let n = k.m.i32(n);
                let c = k.m.cmp(k.b, p, lane, n);
                k.store(c);
            }
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            lower::TEST_HOST_WAVE.set(before);
            let s = stored(&k.m);
            let constants: Vec<_> = s.iter().map(|&v| k.m.int_k(v).map(|k| k.1)).collect();
            let expect: &[Option<u64>] = if known > 0 {
                &[Some(1), Some(0), Some(0), None, None, None, None]
            } else {
                &[None; 7]
            };
            assert_eq!(constants, expect, "{lanes:?} lanes");
            k.m.write();
        }
    }

    impl V {
        fn inst(self) -> usize {
            match self {
                V::Inst(i) => i as usize,
                _ => panic!("an instruction: {self:?}"),
            }
        }
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
        } = diamond();
        // Entry branches on `x <u y`.
        // In `then`: `y >u x` is true, `y <=u x` is false.
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        // In `other`: `y <=u x` is true, `y >u x` is false.
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    fn select_operands(m: &Module, v: V) -> Option<(V, V, V)> {
        let V::Inst(i) = v else { return None };
        match m.insts.get(i as usize)?.op {
            Op::Select(c, t, f) => Some((c, t, f)),
            _ => None,
        }
    }

    #[test]
    fn guarded_demand_unwraps_chains_conjunctions_and_bitcast_selects() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let old1 = m.call(b, reads, vec![z, k4]);
        let old2 = m.call(b, reads, vec![z, k5]);
        let x1 = m.call(b, reads, vec![z, k6]);
        let x2 = m.call(b, reads, vec![z, k7]);

        let c0 = m.cmp(b, pred::NE, r0, z);
        let c1 = m.cmp(b, pred::NE, r1, z);
        let c2 = m.cmp(b, pred::NE, r2, z);
        let vcc = m.cmp(b, pred::IUGT, x1, x2);
        let g1 = m.bin(b, Bin::And, c0, c1);
        let g2_tail = m.bin(b, Bin::And, c1, c2);
        let g2 = m.bin(b, Bin::And, c0, g2_tail);

        let f1 = m.cast(b, Cast::Bitcast, x1, f32t);
        let f2 = m.cast(b, Cast::Bitcast, x2, f32t);
        let f1_i = m.cast(b, Cast::Bitcast, f1, i32t);
        let s1 = m.select(b, g1, f1_i, old1);

        let s1_f = m.cast(b, Cast::Bitcast, s1, f32t);
        let sum = m.bin(b, Bin::Add, s1_f, f2);
        let sum_i = m.cast(b, Cast::Bitcast, sum, i32t);
        let prod = m.bin(b, Bin::Mul, sum, f2);
        let prod_i = m.cast(b, Cast::Bitcast, prod, i32t);
        let out_branch = m.select(b, vcc, prod_i, sum_i);
        let out = m.select(b, g2, out_branch, old2);

        m.call(b, writes, vec![out, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .copied()
            .collect();
        assert_eq!(
            selects.len(),
            2,
            "expected 2 selects, got {}",
            selects.len()
        );
        m.write();
    }

    #[test]
    fn canonical_reuse_dedups_flipped_int_and_float_compares() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);

        let ci1 = m.cmp(b, pred::IULT, x, y);
        let ci2 = m.cmp(b, pred::IUGT, y, x);
        let eq1 = m.cmp(b, pred::EQ, x, y);
        let eq2 = m.cmp(b, pred::EQ, y, x);
        let cf1 = m.cmp(b, pred::OLT, fx, fy);
        let cf2 = m.cmp(b, pred::OGT, fy, fx);
        let uf1 = m.cmp(b, pred::ULT, fx, fy);
        let uf2 = m.cmp(b, pred::UGT, fy, fx);

        let s_int = m.select(b, ci2, x, y);
        let s_eq = m.select(b, eq2, x, y);
        let s_ord = m.select(b, cf2, x, y);
        let s_unord = m.select(b, uf2, x, y);
        m.call(b, writes, vec![s_int, s_eq]);
        m.call(b, writes, vec![s_ord, s_unord]);
        m.terminate(b, Term::Ret);

        m.optimise(REUSE | DEAD);
        let body = &m.blocks[b].body;
        assert_eq!(
            body.iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
                .count(),
            4
        );
        let cmp_conds: Vec<V> = body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Select(c, _, _) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(cmp_conds, vec![ci1, eq1, cf1, uf1]);
        m.write();
    }

    fn eval_float_cmp(p: u8, x_bits: u32, y_bits: u32) -> bool {
        let a = f32::from_bits(x_bits);
        let b = f32::from_bits(y_bits);
        if a.is_nan() || b.is_nan() {
            (p & 8) != 0
        } else {
            (p & 1 != 0 && a == b) || (p & 2 != 0 && a > b) || (p & 4 != 0 && a < b)
        }
    }

    fn eval_int_cmp(p: u8, x: u32, y: u32) -> bool {
        match p {
            pred::EQ => x == y,
            pred::NE => x != y,
            pred::IUGT => x > y,
            pred::IUGE => x >= y,
            pred::IULT => x < y,
            pred::IULE => x <= y,
            pred::SGT => (x as i32) > (y as i32),
            pred::SGE => (x as i32) >= (y as i32),
            pred::SLT => (x as i32) < (y as i32),
            pred::SLE => (x as i32) <= (y as i32),
            _ => panic!("unexpected integer predicate {p}"),
        }
    }

    #[test]
    fn canonical_cmp_preserves_semantics_exhaustively() {
        let float_vals: [u32; 10] = [
            0x7fc0_0001, // +qNaN
            0xffc0_0001, // -qNaN
            0xff80_0000, // -inf
            (-1.0f32).to_bits(),
            0x8000_0000, // -0.0
            0x0000_0000, // +0.0
            0x8000_0001, // -denorm
            0x0000_0001, // +denorm
            1.0f32.to_bits(),
            0x7f80_0000, // +inf
        ];
        for p in 1..=14u8 {
            for (vx, vy) in [(V::Inst(0), V::Inst(1)), (V::Inst(1), V::Inst(0))] {
                let (cp, cx, cy) = canonical_cmp(p, vx, vy);
                let (cp2, cx2, cy2) = canonical_cmp(cp, cx, cy);
                assert_eq!(
                    (cp, cx, cy),
                    (cp2, cx2, cy2),
                    "idempotence failed for fcmp {p}"
                );
                for &x in &float_vals {
                    for &y in &float_vals {
                        let (rx, ry) = if vx == V::Inst(0) { (x, y) } else { (y, x) };
                        let (cx_bits, cy_bits) = if cx == vx { (rx, ry) } else { (ry, rx) };
                        assert_eq!(
                            eval_float_cmp(p, rx, ry),
                            eval_float_cmp(cp, cx_bits, cy_bits),
                            "fcmp {p} -> {cp} mismatch on ({x:#x}, {y:#x})"
                        );
                    }
                }
            }
        }
        let int_vals: [u32; 5] = [0, 1, i32::MAX as u32, i32::MIN as u32, u32::MAX];
        for p in pred::EQ..=pred::SLE {
            for (vx, vy) in [(V::Inst(0), V::Inst(1)), (V::Inst(1), V::Inst(0))] {
                let (cp, cx, cy) = canonical_cmp(p, vx, vy);
                let (cp2, cx2, cy2) = canonical_cmp(cp, cx, cy);
                assert_eq!(
                    (cp, cx, cy),
                    (cp2, cx2, cy2),
                    "idempotence failed for icmp {p}"
                );
                for &x in &int_vals {
                    for &y in &int_vals {
                        let (rx, ry) = if vx == V::Inst(0) { (x, y) } else { (y, x) };
                        let (cx_bits, cy_bits) = if cx == vx { (rx, ry) } else { (ry, rx) };
                        assert_eq!(
                            eval_int_cmp(p, rx, ry),
                            eval_int_cmp(cp, cx_bits, cy_bits),
                            "icmp {p} -> {cp} mismatch on ({x:#x}, {y:#x})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn opposite_is_exact_negation() {
        let float_vals: [u32; 8] = [
            0x7fc0_0001,
            0xffc0_0000,
            0xff80_0000,
            0x8000_0000,
            0x0000_0000,
            0x8000_0001,
            1.0f32.to_bits(),
            0x7f80_0000,
        ];
        for p in 1..=14u8 {
            let opp = opposite(p);
            for &x in &float_vals {
                for &y in &float_vals {
                    assert_eq!(
                        eval_float_cmp(opp, x, y),
                        !eval_float_cmp(p, x, y),
                        "opposite({p})={opp} failed on ({x:#x}, {y:#x})"
                    );
                }
            }
        }
        let int_vals: [u32; 5] = [0, 1, i32::MAX as u32, i32::MIN as u32, u32::MAX];
        for p in pred::EQ..=pred::SLE {
            let opp = opposite(p);
            for &x in &int_vals {
                for &y in &int_vals {
                    assert_eq!(
                        eval_int_cmp(opp, x, y),
                        !eval_int_cmp(p, x, y),
                        "opposite({p})={opp} failed on ({x:#x}, {y:#x})"
                    );
                }
            }
        }
    }

    #[test]
    fn inst_key_hash_eq_contract_all_cmp_preds() {
        let Kit {
            mut m, b, reads, ..
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let a = m.call(b, reads, vec![one, one]);
        let c = m.call(b, reads, vec![two, two]);
        let preds: Vec<u8> = (1..=14).chain(pred::EQ..=pred::SLE).collect();
        let mut ids = Vec::new();
        for &p in &preds {
            for (x, y) in [(a, c), (c, a), (a, a)] {
                let V::Inst(id) = m.cmp(b, p, x, y) else {
                    unreachable!()
                };
                ids.push(id);
            }
        }
        let hashes: Vec<u64> = ids
            .iter()
            .map(|&id| inst_key_hash(&m.insts, &m.types, id).expect("cmp keyable"))
            .collect();
        for (i_idx, &id1) in ids.iter().enumerate() {
            for (j_idx, &id2) in ids.iter().enumerate() {
                if inst_key_eq(&m.insts, &m.types, id1, id2) {
                    assert_eq!(
                        hashes[i_idx], hashes[j_idx],
                        "hash mismatch for equal cmp instructions {id1} and {id2}"
                    );
                }
            }
        }
    }

    /// The `Bin` mirror of the cmp contract above: `canonical_bin_operands`
    /// orders integer commutative operands in both `inst_key_hash` and
    /// `inst_key_eq`, so a swapped integer `add`/`mul`/`and`/`or`/`xor` keys
    /// and compares equal, while a swapped float `add` (operand-chosen NaN)
    /// and a swapped integer `sub` do not compare equal.
    #[test]
    fn inst_key_hash_eq_contract_bin_operands() {
        let Kit {
            mut m, b, reads, ..
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let a = m.call(b, reads, vec![one, one]);
        let c = m.call(b, reads, vec![two, two]);
        let f32t = m.float();
        let (fx, fy) = (
            m.cast(b, Cast::Bitcast, a, f32t),
            m.cast(b, Cast::Bitcast, c, f32t),
        );
        let mut ids = Vec::new();
        let mut swapped_int_eq = Vec::new();
        for op in [Bin::Add, Bin::Mul, Bin::And, Bin::Or, Bin::Xor, Bin::Sub] {
            let x = m.bin(b, op, a, c);
            let y = m.bin(b, op, c, a);
            let (V::Inst(x), V::Inst(y)) = (x, y) else {
                unreachable!()
            };
            swapped_int_eq.push((op, x, y));
            ids.push(x);
            ids.push(y);
        }
        let xf = m.bin(b, Bin::Add, fx, fy);
        let yf = m.bin(b, Bin::Add, fy, fx);
        let (V::Inst(xf), V::Inst(yf)) = (xf, yf) else {
            unreachable!()
        };
        ids.push(xf);
        ids.push(yf);
        for (op, x, y) in &swapped_int_eq {
            let eq = inst_key_eq(&m.insts, &m.types, *x, *y);
            assert_eq!(
                eq,
                *op != Bin::Sub,
                "{op:?} swapped integer operands: eq={eq}"
            );
            if eq {
                assert_eq!(
                    inst_key_hash(&m.insts, &m.types, *x),
                    inst_key_hash(&m.insts, &m.types, *y),
                    "{op:?} swapped integer operands hash differently"
                );
            }
        }
        assert!(
            !inst_key_eq(&m.insts, &m.types, xf, yf),
            "swapped float add"
        );
        let hashes: Vec<u64> = ids
            .iter()
            .map(|&id| inst_key_hash(&m.insts, &m.types, id).expect("bin keyable"))
            .collect();
        for (i_idx, &id1) in ids.iter().enumerate() {
            for (j_idx, &id2) in ids.iter().enumerate() {
                if inst_key_eq(&m.insts, &m.types, id1, id2) {
                    assert_eq!(
                        hashes[i_idx], hashes[j_idx],
                        "hash mismatch for equal bin instructions {id1} and {id2}"
                    );
                }
            }
        }
    }

    #[test]
    fn facts_float_else_arm_keeps_ordered_ge() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);
        let cond = m.cmp(b, pred::OLT, fx, fy);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(cond, then, other));
        m.terminate(join, Term::Ret);

        // `then`: `fx <o fy` holds -> `fy >o fx` is true, `fx >=u fy` is false.
        let t_ogt = m.cmp(then, pred::OGT, fy, fx);
        let t_uge = m.cmp(then, pred::UGE, fx, fy);
        let s_t1 = m.select(then, t_ogt, x, y);
        let s_t2 = m.select(then, t_uge, x, y);
        m.call(then, writes, vec![s_t1, s_t2]);
        m.terminate(then, Term::Br(join));

        // `other`: `!(fx <o fy)` does NOT imply `fx >=o fy` (both false on NaN!),
        // so `OGE(fx, fy)` MUST remain; `UGE(fx, fy)` and `ULE(fy, fx)` fold true,
        // `OGT(fy, fx)` folds false.
        let o_oge = m.cmp(other, pred::OGE, fx, fy);
        let o_uge = m.cmp(other, pred::UGE, fx, fy);
        let o_ule = m.cmp(other, pred::ULE, fy, fx);
        let o_ogt = m.cmp(other, pred::OGT, fy, fx);
        let s_keep = m.select(other, o_oge, x, y);
        let s_uge = m.select(other, o_uge, x, y);
        let s_ule = m.select(other, o_ule, x, y);
        let s_ogt = m.select(other, o_ogt, x, y);
        m.call(other, writes, vec![s_keep, s_uge]);
        m.call(other, writes, vec![s_ule, s_ogt]);
        m.terminate(other, Term::Br(join));

        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[s_keep, x], [x, y]]);
        let V::Inst(oge_id) = o_oge else {
            unreachable!()
        };
        assert!(m.blocks[other].body.contains(&oge_id));
        m.write();
    }

    #[test]
    fn facts_symmetric_eq_ord_flipped() {
        // Integer `EQ` / `NE` and float `OEQ` / `UNE` plus `ORD` / `UNO`.
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);

        let ceq = m.cmp(b, pred::EQ, x, y);
        let (t1, e1, mid) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(ceq, t1, e1));
        let t_eq = m.cmp(t1, pred::EQ, y, x);
        let t_ne = m.cmp(t1, pred::NE, y, x);
        let s1 = m.select(t1, t_eq, x, y);
        let s2 = m.select(t1, t_ne, x, y);
        m.call(t1, writes, vec![s1, s2]);
        m.terminate(t1, Term::Br(mid));
        let e_ne = m.cmp(e1, pred::NE, y, x);
        let e_eq = m.cmp(e1, pred::EQ, y, x);
        let s3 = m.select(e1, e_ne, x, y);
        let s4 = m.select(e1, e_eq, x, y);
        m.call(e1, writes, vec![s3, s4]);
        m.terminate(e1, Term::Br(mid));

        let foeq = m.cmp(mid, pred::OEQ, fx, fy);
        let (t2, e2, mid2) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(mid, Term::CondBr(foeq, t2, e2));
        let ft_eq = m.cmp(t2, pred::OEQ, fy, fx);
        let ft_une = m.cmp(t2, pred::UNE, fy, fx);
        let fs1 = m.select(t2, ft_eq, x, y);
        let fs2 = m.select(t2, ft_une, x, y);
        m.call(t2, writes, vec![fs1, fs2]);
        m.terminate(t2, Term::Br(mid2));
        let fe_une = m.cmp(e2, pred::UNE, fy, fx);
        let fe_oeq = m.cmp(e2, pred::OEQ, fy, fx);
        let fs3 = m.select(e2, fe_une, x, y);
        let fs4 = m.select(e2, fe_oeq, x, y);
        m.call(e2, writes, vec![fs3, fs4]);
        m.terminate(e2, Term::Br(mid2));

        let cord = m.cmp(mid2, pred::ORD, fx, fy);
        let (t3, e3, exit) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(mid2, Term::CondBr(cord, t3, e3));
        let t_ord = m.cmp(t3, pred::ORD, fy, fx);
        let t_uno = m.cmp(t3, pred::UNO, fy, fx);
        let os1 = m.select(t3, t_ord, x, y);
        let os2 = m.select(t3, t_uno, x, y);
        m.call(t3, writes, vec![os1, os2]);
        m.terminate(t3, Term::Br(exit));
        let e_uno = m.cmp(e3, pred::UNO, fy, fx);
        let e_ord = m.cmp(e3, pred::ORD, fy, fx);
        let os3 = m.select(e3, e_uno, x, y);
        let os4 = m.select(e3, e_ord, x, y);
        m.call(e3, writes, vec![os3, os4]);
        m.terminate(e3, Term::Br(exit));
        m.terminate(exit, Term::Ret);

        m.optimise(FOLD | FACTS | DEAD);
        for blk in [t1, e1, t2, e2, t3, e3] {
            assert_eq!(
                stores(&m, blk),
                [[x, y]],
                "block {blk} failed symmetric facts"
            );
        }
        m.write();
    }

    #[test]
    fn facts_signed_unsigned_not_conflated() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
        } = diamond();
        let sgt = m.cmp(then, pred::SGT, y, x);
        let s = m.select(then, sgt, x, y);
        m.call(then, writes, vec![s, x]);
        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(
            stores(&m, then),
            [[s, x]],
            "unsigned branch must not fold signed SGT"
        );
        let _ = other;
        m.write();
    }

    #[test]
    fn facts_through_and_or_xor_flipped() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);
        let tr = m.bool(true);

        let ci = m.cmp(b, pred::IULT, x, y);
        let cf = m.cmp(b, pred::OLT, fx, fy);
        let conj = m.bin(b, Bin::And, ci, cf);
        let (then_and, next1, join1) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(conj, then_and, next1));
        let ci_flip = m.cmp(then_and, pred::IUGT, y, x);
        let cf_flip = m.cmp(then_and, pred::OGT, fy, fx);
        let ci_neg = m.cmp(then_and, pred::IULE, y, x);
        let cf_neg = m.cmp(then_and, pred::ULE, fy, fx);
        let sa1 = m.select(then_and, ci_flip, x, y);
        let sa2 = m.select(then_and, cf_flip, x, y);
        let sa3 = m.select(then_and, ci_neg, x, y);
        let sa4 = m.select(then_and, cf_neg, x, y);
        m.call(then_and, writes, vec![sa1, sa2]);
        m.call(then_and, writes, vec![sa3, sa4]);
        m.terminate(then_and, Term::Br(join1));

        let disj = m.bin(next1, Bin::Or, ci, cf);
        let (then_or, else_or) = (m.new_block(), m.new_block());
        m.terminate(next1, Term::CondBr(disj, then_or, else_or));
        m.terminate(then_or, Term::Br(join1));
        let ci_le = m.cmp(else_or, pred::IULE, y, x);
        let cf_ule = m.cmp(else_or, pred::ULE, fy, fx);
        let ci_pos = m.cmp(else_or, pred::IUGT, y, x);
        let cf_pos = m.cmp(else_or, pred::OGT, fy, fx);
        let so1 = m.select(else_or, ci_le, x, y);
        let so2 = m.select(else_or, cf_ule, x, y);
        let so3 = m.select(else_or, ci_pos, x, y);
        let so4 = m.select(else_or, cf_pos, x, y);
        m.call(else_or, writes, vec![so1, so2]);
        m.call(else_or, writes, vec![so3, so4]);
        m.terminate(else_or, Term::Br(join1));

        let inv = m.bin(join1, Bin::Xor, ci, tr);
        let (t_xor, e_xor, exit) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(join1, Term::CondBr(inv, t_xor, e_xor));
        let x_le = m.cmp(t_xor, pred::IULE, y, x);
        let x_gt = m.cmp(t_xor, pred::IUGT, y, x);
        let stx1 = m.select(t_xor, x_le, x, y);
        let stx2 = m.select(t_xor, x_gt, x, y);
        m.call(t_xor, writes, vec![stx1, stx2]);
        m.terminate(t_xor, Term::Br(exit));
        let e_gt = m.cmp(e_xor, pred::IUGT, y, x);
        let e_le = m.cmp(e_xor, pred::IULE, y, x);
        let sex1 = m.select(e_xor, e_gt, x, y);
        let sex2 = m.select(e_xor, e_le, x, y);
        m.call(e_xor, writes, vec![sex1, sex2]);
        m.terminate(e_xor, Term::Br(exit));
        m.terminate(exit, Term::Ret);

        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then_and), [[x, x], [y, y]]);
        assert_eq!(stores(&m, else_or), [[x, x], [y, y]]);
        assert_eq!(stores(&m, t_xor), [[x, y]]);
        assert_eq!(stores(&m, e_xor), [[x, y]]);
        m.write();
    }

    #[test]
    fn facts_learn_resolves_replaced_operands() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let x_dup = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x_dup, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let t_cmp = m.cmp(then, pred::IUGT, y, x);
        let s_then = m.select(then, t_cmp, x, y);
        m.call(then, writes, vec![s_then, x]);
        m.terminate(then, Term::Br(join));
        let o_cmp = m.cmp(other, pred::IULE, y, x);
        let s_other = m.select(other, o_cmp, x, y);
        m.call(other, writes, vec![s_other, x]);
        m.terminate(other, Term::Br(join));
        m.terminate(join, Term::Ret);

        m.optimise(FOLD | LOADS | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, x]]);
        assert_eq!(stores(&m, other), [[x, x]]);
        m.write();
    }

    #[test]
    fn reuse_rejects_wrong_flips() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);

        let c_ogt = m.cmp(b, pred::OGT, fx, fy);
        let c_ult = m.cmp(b, pred::ULT, fy, fx);
        let c_olt = m.cmp(b, pred::OLT, fx, fy);
        let c_iugt = m.cmp(b, pred::IUGT, x, y);
        let c_sgt = m.cmp(b, pred::SGT, x, y);
        let s1 = m.select(b, c_ogt, x, y);
        let s2 = m.select(b, c_ult, x, y);
        let s3 = m.select(b, c_olt, x, y);
        let s4 = m.select(b, c_iugt, x, y);
        let s5 = m.select(b, c_sgt, x, y);
        m.call(b, writes, vec![s1, s2]);
        m.call(b, writes, vec![s3, s4]);
        m.call(b, writes, vec![s5, x]);
        m.terminate(b, Term::Ret);

        m.optimise(REUSE | DEAD);
        let cmp_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
            .count();
        assert_eq!(cmp_count, 5, "distinct compare variants must not merge");
        m.write();
    }

    #[test]
    fn reuse_symmetric_const_operand_order() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let one = m.i32(1);
        let k42 = m.i32(42);
        let fk42 = m.f32(42.0f32.to_bits());
        let x = m.call(b, reads, vec![one, one]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);

        let e1 = m.cmp(b, pred::EQ, k42, x);
        let e2 = m.cmp(b, pred::EQ, x, k42);
        let fe1 = m.cmp(b, pred::OEQ, fk42, fx);
        let fe2 = m.cmp(b, pred::OEQ, fx, fk42);
        let s1 = m.select(b, e1, x, one);
        let s2 = m.select(b, e2, x, one);
        let s3 = m.select(b, fe1, x, one);
        let s4 = m.select(b, fe2, x, one);
        m.call(b, writes, vec![s1, s2]);
        m.call(b, writes, vec![s3, s4]);
        m.terminate(b, Term::Ret);

        m.optimise(REUSE | DEAD);
        let cmp_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
            .count();
        assert_eq!(
            cmp_count, 2,
            "symmetric const/inst EQ and OEQ pairs must merge"
        );
        m.write();
    }

    #[test]
    fn fold_float_self_cmp_untouched() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let a = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fa = m.cast(b, Cast::Bitcast, a, f32t);

        let i_self = m.cmp(b, pred::EQ, a, a);
        let f_oeq = m.cmp(b, pred::OEQ, fa, fa);
        let f_olt = m.cmp(b, pred::OLT, fa, fa);
        let s_i = m.select(b, i_self, a, y);
        let s_oeq = m.select(b, f_oeq, a, y);
        let s_olt = m.select(b, f_olt, a, y);
        m.call(b, writes, vec![s_i, s_oeq]);
        m.call(b, writes, vec![s_olt, y]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert_eq!(stores(&m, b), [[a, s_oeq], [s_olt, y]]);
        m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(
            load_count, 2,
            "cross-block duplicate LDS load after store must reuse"
        );
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(
            !reached[j] && !reached[o],
            "j must coalesce into entry after prune"
        );
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(
            stores(&k.m, alt),
            [[v1, k2]],
            "store operand must resolve to v1"
        );
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(
            inc,
            &[(v1, k.b), (k0, alt)],
            "successor phi must rewrite operand and block"
        );
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        // `z` is a single-predecessor empty trampoline to `t` and threads to `k.b -> t`.
        assert_eq!(inc, &[(x, b), (y, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(
            reached[k.b] && reached[b],
            "loop entry k.b and self-loop b remain distinct"
        );
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(
            reached[e] && reached[t],
            "empty edge block e must stay for t's phi"
        );
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(
            live_empty.len(),
            1,
            "cycle collapses to a single self-loop block"
        );
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            let reached = k.m.reached();
            assert!(reached[k.b], "entry block must remain reachable");
            assert!(
                !reached[u1] && !reached[u2],
                "unreachable cycle must stay unreachable"
            );
            assert!(
                !reached[b],
                "passes={passes:#x}: unreachable pred must not block merging b into entry"
            );
            let phis: usize =
                k.m.blocks
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| reached[i])
                    .map(|(_, blk)| blk.phis.len())
                    .sum();
            assert_eq!(
                phis, 0,
                "passes={passes:#x}: single-predecessor phi must be folded away"
            );
            let writes = k
                .m
                .blocks
                .iter()
                .enumerate()
                .filter(|&(i, _)| reached[i])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| {
                    matches!(&k.m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == k.writes)
                })
                .count();
            assert_eq!(writes, 1, "reachable write call must survive");
            assert!(!k.m.write().is_empty());
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(
            reached[exit_edge],
            "dedicated loop exit edge must be preserved"
        );
        assert!(
            matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge)
        );
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![
                (k0, br_nan),
                (k0, br_denorm),
                (k0, br_nzero),
                (next_idx, head),
            ],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else {
            unreachable!()
        };
        assert_eq!(
            k.m.insts[idx_id as usize].ty, i32t,
            "integer induction phi stays i32"
        );
        assert_eq!(
            k.m.insts[f_phi_id as usize].ty, f32t,
            "float loop phi must retype to f32"
        );
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(
            has_bits(0x7fc0_0001),
            "qNaN payload bit pattern must be preserved"
        );
        assert!(
            has_bits(0x0000_0001),
            "denormal bit pattern must be preserved"
        );
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(
            inc.iter().any(|&(v, _)| v == f_next),
            "backedge must take f_next directly"
        );

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(
            e,
            "cbufferLoadLegacy.f32",
            Attr::ReadOnly,
            cbuf_ret,
            59,
            &[ud, sk0],
        );
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = k_mask(&mut s.m);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[
                uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4,
            ],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else {
            unreachable!()
        };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let dxil = s.finish();
        crate::emit::validator::validate_or_ci_fail(&dxil, "retype_float_phis");
    }

    fn k_mask(m: &mut Module) -> V {
        m.i8(1)
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else {
            unreachable!()
        };
        let V::Inst(inf_id) = inf_phi else {
            unreachable!()
        };
        assert_eq!(
            k.m.insts[snan_id as usize].ty, i32t,
            "sNaN incoming phi must remain i32"
        );
        assert_eq!(
            k.m.insts[inf_id as usize].ty, f32t,
            "Inf incoming phi may retype to f32"
        );
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(
            ty_of(p_nsnan),
            i32t,
            "negative sNaN 0xff80_0001 must stay i32"
        );
        assert_eq!(
            ty_of(p_msnan),
            i32t,
            "max-payload sNaN 0x7fbf_ffff must stay i32"
        );
        assert_eq!(
            ty_of(p_ok),
            f32t,
            "0xffc0_0001 / 0xff80_0000 must retype to f32"
        );
        assert_eq!(
            ty_of(p_nd),
            f32t,
            "0x8000_0001 / 0xffc0_0001 must retype to f32"
        );

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn optimise_single_pass_flags_produce_output() {
        let base = tests::build_random_module(7).write();
        assert!(!base.is_empty());
        for flag in [FIRST, 0] {
            let mut m = tests::build_random_module(7);
            m.optimise(flag);
            assert_eq!(
                m.write(),
                base,
                "flag {flag:#x} alone must be a byte-identical no-op"
            );
        }
        for (name, flag, want_len, want_hash) in [
            (
                "DEAD",
                DEAD,
                1588usize,
                "8d31fcbdb248329e2a5c6facbdf51e8dc21f12bb9bc5ebf9865a45b65ebb4f91",
            ),
            (
                "FOLD",
                FOLD,
                2048usize,
                "7fd6ff4cfdd9e5aea0cfb5dcdb5d521ffc2a8509baac176a059ebb1b64e0e7d2",
            ),
        ] {
            let mut m = tests::build_random_module(7);
            m.optimise(flag);
            let bytes = m.write();
            let hash = blake3::hash(&bytes).to_hex();
            assert_eq!(bytes.len(), want_len, "flag {name} byte length drifted");
            assert_eq!(
                hash.as_str(),
                want_hash,
                "flag {name} golden digest drifted"
            );
        }
    }

    #[test]
    fn guard_facts_keep_true_arm_guard_after_false_arm_use() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let a = m.call(b, reads, vec![z, k3]);
        let oa = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let y = m.call(b, reads, vec![z, k6]);
        let g0 = m.cmp(b, pred::NE, r0, z);
        let g1 = m.cmp(b, pred::NE, r1, z);
        let inner = m.select(b, g0, a, oa);
        let x = m.bin(b, Bin::Add, inner, k7);
        let s0 = m.select(b, g0, x, old);
        let s1 = m.select(b, g1, y, s0);
        m.call(b, writes, vec![s0, z]);
        m.call(b, writes, vec![s1, k1]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        m.write();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 2,
            "monotone demand must unwrap inner select, leaving 2"
        );
        assert!(select_operands(&m, inner).is_some());
    }

    #[test]
    fn guarded_demand_negative_controls_preserve_traps_lanes_reads_derivatives_and_narrowed_false_arm()
     {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let wave_sum = m.function(
            "dx.op.waveActiveAllOp.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let unary_fty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(unary_fty);
        let unary_f32 = m.function("dx.op.unary.f32", unary_fty, Some(Attr::ReadNone), false);

        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let d = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g1 = m.cmp(b, pred::NE, r0, z);
        let c2 = m.cmp(b, pred::NE, r1, z);
        let g2 = m.bin(b, Bin::And, g1, c2);

        // 1. Trapping integer UDiv: must NOT unwrap guarded divisor.
        let safe_div = m.select(b, g1, d, k1);
        let q = m.bin(b, Bin::UDiv, r1, safe_div);
        let out_div = m.select(b, g1, q, old);

        // 2. Cross-lane wave op: must NOT unwrap operand under `g1`.
        let lane_in = m.select(b, g1, d, z);
        let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
        let out_wave = m.select(b, g1, wsum, old);

        // 3. Memory read (`Effect::Reads`): must NOT unwrap address/index under `g1`.
        let safe_idx = m.select(b, g1, d, k2);
        let loaded = m.call(b, reads, vec![safe_idx, k1]);
        let out_load = m.select(b, g1, loaded, old);

        // 4. False arm of narrowed guard `g2 = g1 & c2`: `g2 == false` does NOT
        //    imply `g1 == false`.
        let outer_g1 = m.select(b, g1, d, old);
        let out_narrow_f = m.select(b, g2, r1, outer_g1);

        // 5. Screen derivatives (`dx.op.unary.f32` opcodes 83..=86): read neighbor
        //    quad lanes and must NOT unwrap guarded operands, whereas pure per-lane
        //    `FAbs` (opcode 6) MUST unwrap.
        let zero_f = m.f32(0.0f32.to_bits());
        let d_f = m.cast(b, Cast::Bitcast, d, f32t);
        let mut deriv_sum = zero_f;
        let mut deriv_calls = Vec::new();
        for (idx, op_deriv) in [83u32, 84, 85, 86].into_iter().enumerate() {
            let op_k = m.i32(op_deriv);
            let old_slot = m.i32(10 + idx as u32);
            let old_read = m.call(b, reads, vec![z, old_slot]);
            let old_f = m.cast(b, Cast::Bitcast, old_read, f32t);
            let guarded_f = m.select(b, g1, d_f, old_f);
            let dv = m.call(b, unary_f32, vec![op_k, guarded_f]);
            deriv_calls.push(dv);
            deriv_sum = m.bin(b, Bin::Add, deriv_sum, dv);
        }
        let deriv_i = m.cast(b, Cast::Bitcast, deriv_sum, i32t);
        let out_deriv = m.select(b, g1, deriv_i, old);

        let fabs_k = m.i32(6);
        let k14 = m.i32(14);
        let fabs_old_i = m.call(b, reads, vec![z, k14]);
        let fabs_old = m.cast(b, Cast::Bitcast, fabs_old_i, f32t);
        let fabs_in = m.select(b, g1, d_f, fabs_old);
        let fabs_v = m.call(b, unary_f32, vec![fabs_k, fabs_in]);
        let fabs_i = m.cast(b, Cast::Bitcast, fabs_v, i32t);
        let out_fabs = m.select(b, g1, fabs_i, old);

        let s1 = m.bin(b, Bin::Add, out_div, out_wave);
        let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
        let s3 = m.bin(b, Bin::Add, out_deriv, out_fabs);
        let s12 = m.bin(b, Bin::Add, s1, s2);
        let total = m.bin(b, Bin::Add, s12, s3);
        m.call(b, writes, vec![total, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 14,
            "8 baseline + 4 derivative-guarded selects + out_deriv + out_fabs (14) must remain while fabs_in unwraps"
        );
        for dv in deriv_calls {
            let V::Inst(call_id) = dv else { unreachable!() };
            let Op::Call(_, args) = &m.insts[call_id as usize].op else {
                panic!()
            };
            assert!(
                select_operands(&m, args[1]).is_some(),
                "derivative call {dv:?} must keep its guarded Select operand"
            );
        }
        let V::Inst(fabs_call_id) = fabs_v else {
            unreachable!()
        };
        let Op::Call(_, fabs_args) = &m.insts[fabs_call_id as usize].op else {
            panic!()
        };
        assert_eq!(
            fabs_args[1], d_f,
            "pure per-lane unary opcode 6 (FAbs) must unwrap to d_f"
        );
        m.write();
    }

    #[test]
    fn guarded_demand_crossing_max_set_stays_sound_and_conservative() {
        for true_arm in [true, false] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let z = m.i32(0);
            let preds: Vec<V> = (1..=10)
                .map(|k| {
                    let kk = m.i32(k);
                    let r = m.call(b, reads, vec![z, kk]);
                    m.cmp(b, pred::NE, r, z)
                })
                .collect();
            let (k20, k21, k22, k23) = (m.i32(20), m.i32(21), m.i32(22), m.i32(23));
            let a_hi = m.call(b, reads, vec![z, k20]);
            let b_hi = m.call(b, reads, vec![z, k21]);
            let c_hi = m.call(b, reads, vec![z, k22]);
            let d_hi = m.call(b, reads, vec![z, k23]);
            let olds: Vec<V> = (30..40)
                .map(|k| {
                    let kk = m.i32(k);
                    m.call(b, reads, vec![z, kk])
                })
                .collect();

            // `preds[0]` fits within `MAX_SET = 8`; `preds[9]` overflows it and must
            // be conservatively dropped rather than folded unsoundly.
            let inner_kept = if true_arm {
                m.select(b, preds[0], a_hi, b_hi)
            } else {
                m.select(b, preds[0], b_hi, a_hi)
            };
            let inner_overflow = if true_arm {
                m.select(b, preds[9], c_hi, d_hi)
            } else {
                m.select(b, preds[9], d_hi, c_hi)
            };
            let leaf = m.bin(b, Bin::Add, inner_kept, inner_overflow);

            let mut cur = leaf;
            for i in (0..10).rev() {
                cur = if true_arm {
                    m.select(b, preds[i], cur, olds[i])
                } else {
                    m.select(b, preds[i], olds[i], cur)
                };
            }
            m.call(b, writes, vec![cur, z]);
            m.terminate(b, Term::Ret);

            m.optimise(FOLD | REUSE | DEAD);
            let selects: Vec<V> = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();
            assert_eq!(
                selects.len(),
                11,
                "true_arm={true_arm}: 10 outer selects + saturated inner_overflow must remain"
            );
            assert!(
                !selects.contains(&inner_kept),
                "true_arm={true_arm}: predicate within MAX_SET=8 must still unwrap"
            );
            assert!(
                selects.contains(&inner_overflow),
                "true_arm={true_arm}: predicate past MAX_SET=8 must stay conservatively guarded"
            );
            let V::Inst(leaf_id) = leaf else {
                panic!("leaf must be inst")
            };
            assert!(
                matches!(
                    m.insts[leaf_id as usize].op,
                    Op::Bin(Bin::Add, x, y) if x == a_hi && y == inner_overflow
                ),
                "true_arm={true_arm}: unwrapped arm must keep a_hi and preserve inner_overflow"
            );
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = tests::build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave =
                k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(
            wave_calls(&k.m),
            1,
            "wave ops must reuse once b -> b1 coalesces"
        );
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(
            wave_calls(&k.m),
            2,
            "wave op in join must not reuse pre-branch wave op"
        );
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for &(v, _) in inc {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(
                inc[0], inc[1],
                "duplicate pred entries must stay identical V"
            );
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(
            !k2.m.retype_float_phis(),
            "second retype call must return false"
        );
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else {
            unreachable!()
        };
        k.m.optimise(FOLD | DEAD);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else {
            unreachable!()
        };
        assert_eq!(k2.m.simplify(bc_id, &mut changed), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }

    #[test]
    fn guarded_demand_multiblock_phi_overflow_stays_sound() {
        struct Probes {
            phi1: V,
            unwrapped: [V; 8],
            overflow_kept: [V; 8],
            required_kept: [V; 6],
            over_t8_else: V,
        }

        fn eval_module(m: &Module, slots: &FxHashMap<u32, u32>) -> Vec<(u32, u32)> {
            let mut vals = vec![0u32; m.insts.len()];
            let mut outputs = Vec::new();
            let val_of = |vals: &[u32], v: V| -> u32 {
                match v {
                    V::Const(c) => match m.consts[c as usize].1 {
                        Const::Int(k) => k as u32,
                        _ => panic!("unexpected non-int constant"),
                    },
                    V::Inst(i) => vals[i as usize],
                    _ => panic!("unexpected value kind"),
                }
            };
            let (mut prev, mut cur) = (usize::MAX, 0usize);
            for _ in 0..64 {
                let mut phi_updates = Vec::with_capacity(m.blocks[cur].phis.len());
                for &p in &m.blocks[cur].phis {
                    let Op::Phi(ref inc) = m.insts[p as usize].op else {
                        panic!("expected phi");
                    };
                    let &(v, _) = inc
                        .iter()
                        .find(|&&(_, from)| from == prev)
                        .expect("missing incoming phi edge");
                    phi_updates.push((p, val_of(&vals, v)));
                }
                for (p, v) in phi_updates {
                    vals[p as usize] = v;
                }
                for &i in &m.blocks[cur].body {
                    vals[i as usize] = match &m.insts[i as usize].op {
                        Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                            "dx.op.bufferLoad.i32" => {
                                let slot = val_of(&vals, args[1]);
                                slots.get(&slot).copied().unwrap_or(0)
                            }
                            "dx.op.bufferStore.i32" => {
                                outputs.push((val_of(&vals, args[0]), val_of(&vals, args[1])));
                                0
                            }
                            other => panic!("unexpected call {other}"),
                        },
                        Op::Cmp(p, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            match *p {
                                pred::EQ => u32::from(va == vb),
                                pred::NE => u32::from(va != vb),
                                _ => panic!("unexpected cmp {p}"),
                            }
                        }
                        Op::Bin(op, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            let raw = match op {
                                Bin::Add => va.wrapping_add(vb),
                                Bin::Xor => va ^ vb,
                                Bin::And => va & vb,
                                Bin::Or => va | vb,
                                _ => panic!("unexpected bin {op:?}"),
                            };
                            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1))
                            {
                                raw & 1
                            } else {
                                raw
                            }
                        }
                        Op::Select(c, t, f) => {
                            if (val_of(&vals, *c) & 1) != 0 {
                                val_of(&vals, *t)
                            } else {
                                val_of(&vals, *f)
                            }
                        }
                        other => panic!("unexpected op {other:?}"),
                    };
                }
                match m.blocks[cur].term.expect("missing block terminator") {
                    Term::Ret => return outputs,
                    Term::Br(dst) => {
                        prev = cur;
                        cur = dst;
                    }
                    Term::CondBr(c, t, f) => {
                        let dst = if (val_of(&vals, c) & 1) != 0 { t } else { f };
                        prev = cur;
                        cur = dst;
                    }
                }
            }
            panic!("evaluation exceeded step bound");
        }

        let build = || -> (Module, Probes) {
            let Kit {
                mut m,
                b: entry,
                reads,
                writes,
            } = kit();
            let i32t = m.int(32);
            let z = m.i32(0);
            let k1 = m.i32(1);

            let load_slot = |m: &mut Module, blk: usize, slot: u32| -> V {
                let s = m.i32(slot);
                m.call(blk, reads, vec![z, s])
            };
            let load_pred = |m: &mut Module, blk: usize, slot: u32| -> V {
                let v = load_slot(m, blk, slot);
                m.cmp(blk, pred::NE, v, z)
            };

            let br0 = load_pred(&mut m, entry, 1);
            let br1 = load_pred(&mut m, entry, 2);
            let br2 = load_pred(&mut m, entry, 3);
            let t: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 10 + i)).collect();
            let f: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 30 + i)).collect();
            let t_only_then = load_pred(&mut m, entry, 50);
            let t_only_else = load_pred(&mut m, entry, 51);
            let f_only_then = load_pred(&mut m, entry, 52);
            let f_only_else = load_pred(&mut m, entry, 53);
            let t_req = load_pred(&mut m, entry, 54);
            let f_req = load_pred(&mut m, entry, 55);

            let arms: Vec<(V, V)> = (0..22)
                .map(|i| {
                    let a = load_slot(&mut m, entry, 60 + 2 * i);
                    let b = load_slot(&mut m, entry, 61 + 2 * i);
                    (a, b)
                })
                .collect();
            let tag_b2_then = load_slot(&mut m, entry, 110);
            let tag_b2_else = load_slot(&mut m, entry, 111);
            let tag_b3_then = load_slot(&mut m, entry, 112);
            let tag_b3_else = load_slot(&mut m, entry, 113);
            let base_fb = load_slot(&mut m, entry, 114);
            let mut fb_seq = 0u32;
            let mut next_fb = |m: &mut Module| -> V {
                fb_seq += 1;
                let c = m.i32(fb_seq);
                m.bin(entry, Bin::Add, base_fb, c)
            };

            let b1_then = m.new_block();
            let b1_else = m.new_block();
            let join1 = m.new_block();
            let b2_then = m.new_block();
            let b2_else = m.new_block();
            let join2 = m.new_block();
            let b3_then = m.new_block();
            let b3_else = m.new_block();
            let exit = m.new_block();
            m.terminate(entry, Term::CondBr(br0, b1_then, b1_else));

            // Diamond 1 (`b1_then` / `b1_else` -> `join1`):
            // `t[0..=6]` and `f[0..=6]` fit within `MAX_SET = 8` on every path through
            // `phi3 -> phi2 -> phi1` and unwrap. `t[7..=10]` and `f[7..=10]` overflow
            // `MAX_SET = 8` (directly in `b3` or via DFS Visit-1 saturation before `phi2`
            // shrinks from 8 to 7) and stay conservatively guarded.
            let kept_t0_then = m.select(b1_then, t[0], arms[0].0, arms[0].1);
            let kept_t4_then = m.select(b1_then, t[4], arms[20].0, arms[20].1);
            let kept_f0_then = m.select(b1_then, f[0], arms[2].1, arms[2].0);
            let kept_f4_then = m.select(b1_then, f[4], arms[21].1, arms[21].0);
            let over_t7_then = m.select(b1_then, t[7], arms[4].0, arms[4].1);
            let over_t9_then = m.select(b1_then, t[9], arms[1].0, arms[1].1);
            let over_t10_then = m.select(b1_then, t[10], arms[5].0, arms[5].1);
            let over_f7_then = m.select(b1_then, f[7], arms[6].1, arms[6].0);
            let over_f9_then = m.select(b1_then, f[9], arms[3].1, arms[3].0);
            let over_f10_then = m.select(b1_then, f[10], arms[7].1, arms[7].0);
            let req_path_t = m.select(b1_then, t_only_then, arms[8].0, arms[8].1);
            let req_path_f = m.select(b1_then, f_only_then, arms[9].1, arms[9].0);
            let v1_then = [
                kept_t0_then,
                kept_t4_then,
                kept_f0_then,
                kept_f4_then,
                over_t7_then,
                over_t9_then,
                over_t10_then,
                over_f7_then,
                over_f9_then,
                over_f10_then,
                req_path_t,
                req_path_f,
            ]
            .into_iter()
            .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
            .unwrap();

            // `phi_shared` merges a saturated 8-guard consumer (`b3_then`) with a narrow
            // 3-guard consumer (`exit`), so `t[5]` / `f[5]` must stay guarded.
            let sh_kept_t0 = m.select(b1_then, t[0], arms[16].0, arms[16].1);
            let sh_kept_f0 = m.select(b1_then, f[0], arms[17].1, arms[17].0);
            let sh_req_t5 = m.select(b1_then, t[5], arms[18].0, arms[18].1);
            let sh_req_f5 = m.select(b1_then, f[5], arms[19].1, arms[19].0);
            let sh_then = [sh_kept_t0, sh_kept_f0, sh_req_t5, sh_req_f5]
                .into_iter()
                .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
                .unwrap();
            m.terminate(b1_then, Term::Br(join1));

            // Direct select chain on `b1_else` incoming edge exercises PHI-operand rewriting.
            let req_unheld_t = m.select(b1_else, t_req, arms[10].0, arms[10].1);
            let req_unheld_f = m.select(b1_else, f_req, arms[11].1, arms[11].0);
            let core_else = m.bin(b1_else, Bin::Add, req_unheld_t, req_unheld_f);
            let over_f8_else = m.select(b1_else, f[8], arms[12].1, core_else);
            let over_t8_else = m.select(b1_else, t[8], over_f8_else, arms[13].1);
            let kept_f6_else = m.select(b1_else, f[6], arms[14].1, over_t8_else);
            let kept_t6_else = m.select(b1_else, t[6], kept_f6_else, arms[15].1);
            let sh_else = m.bin(b1_else, Bin::Xor, arms[0].0, arms[19].0);
            m.terminate(b1_else, Term::Br(join1));

            let phi1 = m.phi(join1, i32t);
            m.set_phi(phi1, vec![(v1_then, b1_then), (kept_t6_else, b1_else)]);
            let phi_shared = m.phi(join1, i32t);
            m.set_phi(phi_shared, vec![(sh_then, b1_then), (sh_else, b1_else)]);
            m.terminate(join1, Term::CondBr(br1, b2_then, b2_else));

            let mut wrap_guards =
                |m: &mut Module, blk: usize, inner: V, t_gs: &[V], f_gs: &[V]| -> V {
                    let mut cur = inner;
                    for &fg in f_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, fg, fb, cur);
                    }
                    for &tg in t_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, tg, cur, fb);
                    }
                    cur
                };

            // Diamond 2 (`b2_then` / `b2_else` -> `join2`): refills slot 8 with `t[9]` / `f[9]`
            // and overflows again on `t[10]` / `f[10]`.
            let s2_then_in = m.bin(b2_then, Bin::Add, phi1, tag_b2_then);
            let s2_then = wrap_guards(&mut m, b2_then, s2_then_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_then, Term::Br(join2));

            let s2_else_in = m.bin(b2_else, Bin::Xor, phi1, tag_b2_else);
            let s2_else = wrap_guards(&mut m, b2_else, s2_else_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_else, Term::Br(join2));

            let phi2 = m.phi(join2, i32t);
            m.set_phi(phi2, vec![(s2_then, b2_then), (s2_else, b2_else)]);
            m.terminate(join2, Term::CondBr(br2, b3_then, b3_else));

            // Diamond 3 (`b3_then` / `b3_else` -> `exit`): each arm saturates `MAX_SET = 8`
            // with 4 exit guards + 4 arm guards, dropping `t[7..=8]` and `f[7..=8]`, before
            // `phi2` intersects away `t_only_*` / `f_only_*` down to 7 shared guards.
            let b3_then_sum = m.bin(b3_then, Bin::Add, phi2, phi_shared);
            let b3_then_in = m.bin(b3_then, Bin::Add, b3_then_sum, tag_b3_then);
            let s3_then = wrap_guards(
                &mut m,
                b3_then,
                b3_then_in,
                &[t[4], t[5], t[6], t_only_then, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_then, f[7], f[8]],
            );
            m.terminate(b3_then, Term::Br(exit));

            let b3_else_in = m.bin(b3_else, Bin::Xor, phi2, tag_b3_else);
            let s3_else = wrap_guards(
                &mut m,
                b3_else,
                b3_else_in,
                &[t[4], t[5], t[6], t_only_else, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_else, f[7], f[8]],
            );
            m.terminate(b3_else, Term::Br(exit));

            let phi3 = m.phi(exit, i32t);
            m.set_phi(phi3, vec![(s3_then, b3_then), (s3_else, b3_else)]);
            let out_main = wrap_guards(&mut m, exit, phi3, &t[0..4], &f[0..4]);
            m.call(exit, writes, vec![out_main, z]);

            let narrow_hop = m.bin(exit, Bin::Add, phi_shared, tag_b2_then);
            let out_narrow = wrap_guards(&mut m, exit, narrow_hop, &t[0..3], &f[0..3]);
            m.call(exit, writes, vec![out_narrow, k1]);
            m.terminate(exit, Term::Ret);

            let probes = Probes {
                phi1,
                unwrapped: [
                    kept_t0_then,
                    kept_t4_then,
                    kept_f0_then,
                    kept_f4_then,
                    kept_t6_else,
                    kept_f6_else,
                    sh_kept_t0,
                    sh_kept_f0,
                ],
                overflow_kept: [
                    over_t7_then,
                    over_t9_then,
                    over_t10_then,
                    over_f7_then,
                    over_f9_then,
                    over_f10_then,
                    over_t8_else,
                    over_f8_else,
                ],
                required_kept: [
                    req_path_t,
                    req_path_f,
                    req_unheld_t,
                    req_unheld_f,
                    sh_req_t5,
                    sh_req_f5,
                ],
                over_t8_else,
            };
            (m, probes)
        };

        let (m_ref, _) = build();
        m_ref.write();

        for passes in [FOLD | REUSE | DEAD, ALL] {
            let (mut m_opt, probes) = build();
            m_opt.optimise(passes);
            m_opt.write();

            assert_eq!(
                m_opt.reached().iter().filter(|&&r| r).count(),
                10,
                "passes={passes}: all 10 multi-diamond blocks must remain reachable"
            );
            let live_selects: Vec<V> = m_opt
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&i| matches!(m_opt.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();

            for v in probes.unwrapped {
                assert!(
                    !live_selects.contains(&v),
                    "passes={passes}: within-cap select {v:?} must unwrap across PHIs"
                );
            }
            for v in probes.overflow_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: overflow select {v:?} past MAX_SET=8 must stay guarded"
                );
            }
            for v in probes.required_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: semantically required select {v:?} must never be removed"
                );
            }
            let V::Inst(phi1_id) = probes.phi1 else {
                panic!("phi1 must be inst");
            };
            let Op::Phi(ref phi1_inc) = m_opt.insts[phi1_id as usize].op else {
                panic!("phi1 must remain a phi");
            };
            assert!(
                phi1_inc.iter().any(|&(v, _)| v == probes.over_t8_else),
                "passes={passes}: phi1 else-edge must unwrap within-cap guards and stop at overflow select"
            );

            let base_env = |br_mask: u32| -> FxHashMap<u32, u32> {
                let mut env = FxHashMap::default();
                for bit in 0..3u32 {
                    env.insert(1 + bit, (br_mask >> bit) & 1);
                }
                for i in 0..11u32 {
                    env.insert(10 + i, 1);
                    env.insert(30 + i, 0);
                }
                env.insert(50, 1);
                env.insert(51, 1);
                env.insert(52, 0);
                env.insert(53, 0);
                env.insert(54, 1);
                env.insert(55, 0);
                for slot in 60..=114u32 {
                    env.insert(slot, slot.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A);
                }
                env
            };

            // Verify every required select is observable and preserved across flips.
            for (br_mask, slot, flipped, out_idx) in [
                (0b011u32, 50u32, 0u32, 0usize),
                (0b011, 52, 1, 0),
                (0b010, 54, 0, 0),
                (0b010, 55, 1, 0),
                (0b111, 15, 0, 1),
                (0b111, 35, 1, 1),
            ] {
                let env_base = base_env(br_mask);
                let mut env_flip = env_base.clone();
                env_flip.insert(slot, flipped);
                let ref_base = eval_module(&m_ref, &env_base);
                let ref_flip = eval_module(&m_ref, &env_flip);
                assert_ne!(
                    ref_base[out_idx], ref_flip[out_idx],
                    "slot {slot} must be semantically observable in output {out_idx}"
                );
                assert_eq!(eval_module(&m_opt, &env_base), ref_base);
                assert_eq!(eval_module(&m_opt, &env_flip), ref_flip);
            }

            // All 8 CFG branch paths and single-predicate perturbations across all 28 predicates.
            let all_pred_slots: Vec<u32> = (10..21).chain(30..41).chain(50..=55).collect();
            for br_mask in 0..8u32 {
                let env = base_env(br_mask);
                assert_eq!(eval_module(&m_opt, &env), eval_module(&m_ref, &env));
                for &slot in &all_pred_slots {
                    let mut tweaked = env.clone();
                    tweaked.insert(slot, tweaked[&slot] ^ 1);
                    assert_eq!(
                        eval_module(&m_opt, &tweaked),
                        eval_module(&m_ref, &tweaked),
                        "passes={passes}, br_mask={br_mask:#b}, flipped slot={slot}"
                    );
                }
            }

            // Pseudo-random truth assignments mixing true/false guards and branch paths.
            let mut rng = 0xD1B5_4A32_D192_ED03u64;
            for seed in 0..256u32 {
                let mut env = FxHashMap::default();
                for slot in (1..=3).chain(10..21).chain(30..41).chain(50..=55) {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    env.insert(slot, (rng & 1) as u32);
                }
                for slot in 60..=114u32 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    env.insert(slot, (rng >> 32) as u32 ^ seed);
                }
                assert_eq!(
                    eval_module(&m_opt, &env),
                    eval_module(&m_ref, &env),
                    "passes={passes}: mismatch on random assignment {seed}"
                );
            }
        }
    }

    #[test]
    fn guarded_demand_same_block_header_cond_not_used_on_backedge() {
        for use_header_phi in [false, true] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let init_v = m.call(b, reads, vec![z, k1]);
            let a = m.call(b, reads, vec![z, k2]);
            let b_val = m.call(b, reads, vec![z, k3]);
            let init_c = m.cmp(b, pred::NE, init_v, z);

            let head = m.new_block();
            let latch = m.new_block();
            let exit = m.new_block();
            m.terminate(b, Term::Br(head));

            let p = m.phi(head, i32t);
            let step = m.call(head, reads, vec![k1, z]);
            let cmp_c = m.cmp(head, pred::NE, step, z);
            let (c, c_phi) = if use_header_phi {
                let cp = m.phi(head, i1t);
                (cp, Some(cp))
            } else {
                (cmp_c, None)
            };
            m.terminate(head, Term::CondBr(c, latch, exit));

            // Back-edge value guarded by `c` defined in `head` (same block as `p`!):
            // on the back edge `c` comes from the previous iteration relative to `p`'s entry.
            let v = m.select(latch, c, a, b_val);
            let next_c = m.cmp(latch, pred::NE, a, z);
            m.terminate(latch, Term::Br(head));
            m.set_phi(p, vec![(init_v, b), (v, latch)]);
            if let Some(cp) = c_phi {
                m.set_phi(cp, vec![(init_c, b), (next_c, latch)]);
            }

            let out = m.select(exit, c, p, k3);
            m.call(exit, writes, vec![out, z]);
            m.terminate(exit, Term::Ret);

            m.optimise(FOLD | DEAD);
            let Op::Phi(inc) = &m.insts[match p {
                V::Inst(id) => id as usize,
                _ => unreachable!(),
            }]
            .op
            else {
                panic!()
            };
            assert!(
                inc.iter().any(|&(val, from)| from == latch && val == v),
                "use_header_phi={use_header_phi}: same-block header condition must not unwrap back-edge select v"
            );
            assert!(select_operands(&m, v).is_some());
            m.write();
        }
    }

    #[test]
    fn guarded_demand_and_does_not_unwrap_into_poison_cone() {
        for use_shift in [false, true] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let (i32t, f32t) = (m.int(32), m.float());
            let (z, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let g = m.cmp(b, pred::NE, r0, z);

            let rhs = if use_shift {
                let inner = m.select(b, g, r1, z);
                let shifted = m.bin(b, Bin::Shl, k1, inner);
                m.cmp(b, pred::NE, shifted, z)
            } else {
                let xf = m.cast(b, Cast::Bitcast, r1, f32t);
                let zf = m.f32(0.0f32.to_bits());
                let inner = m.select(b, g, xf, zf);
                let conv = m.cast(b, Cast::FpToSi, inner, i32t);
                m.cmp(b, pred::NE, conv, z)
            };
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(FOLD | DEAD);
            let has_select = m.blocks[b]
                .body
                .iter()
                .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..)));
            assert!(
                has_select,
                "use_shift={use_shift}: and(g, rhs) must keep inner select guarding poison-capable op"
            );
            m.write();
        }

        // Direct `and(g, select(g, icmp(fptosi(x), 0), false))`: must keep select.
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let g = m.cmp(b, pred::NE, r0, z);
        let xf = m.cast(b, Cast::Bitcast, r1, f32t);
        let conv = m.cast(b, Cast::FpToSi, xf, i32t);
        let cmp = m.cmp(b, pred::NE, conv, z);
        let bf = m.bool(false);
        let inner = m.select(b, g, cmp, bf);
        let cond = m.bin(b, Bin::And, g, inner);
        let (t_blk, f_blk) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
        m.call(t_blk, writes, vec![k1, z]);
        m.terminate(t_blk, Term::Ret);
        m.call(f_blk, writes, vec![z, z]);
        m.terminate(f_blk, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert!(
            m.blocks[b]
                .body
                .iter()
                .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
            "direct and(g, select(g, icmp(fptosi(x), 0), false)) must keep select"
        );
        m.write();
    }

    #[test]
    fn guarded_demand_xor_true_and_or_false_arms() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let z = m.i32(0);
        let (k1, k2, k3, k4, k5) = (m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(5));
        let ra = m.call(b, reads, vec![z, k1]);
        let rb = m.call(b, reads, vec![z, k2]);
        let va = m.call(b, reads, vec![z, k3]);
        let vb = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let g = m.cmp(b, pred::NE, ra, z);
        let h = m.cmp(b, pred::NE, rb, z);

        // 1. `select(g, select(xor(g, true), a, b), old)` -> outer takes `g == true` => `xor(g, true) == false` => `b`.
        let bt = m.bool(true);
        let neg_g = m.bin(b, Bin::Xor, g, bt);
        let inner1 = m.select(b, neg_g, va, vb);
        let s1 = m.select(b, g, inner1, old);

        // 2. `select(or(g, h), old, select(g, va, vb))` -> false arm knows `g == false` & `h == false` => `vb`.
        let or_gh = m.bin(b, Bin::Or, g, h);
        let inner2 = m.select(b, g, va, vb);
        let s2 = m.select(b, or_gh, old, inner2);

        let sum = m.bin(b, Bin::Add, s1, s2);
        m.call(b, writes, vec![sum, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert_eq!(select_operands(&m, s1), Some((g, vb, old)));
        assert_eq!(select_operands(&m, s2), Some((or_gh, old, vb)));
        m.write();
    }

    #[test]
    fn speculatable_name_table() {
        let mut m = Module::default();
        let x = m.i32(42);
        for (name, opcode, want) in [
            ("unary.f32", Some(6u32), true),
            ("unary.f32", Some(29), true),
            ("unary.f32", Some(5), false),
            ("unary.f32", Some(31), false),
            ("unary.f32", Some(83), false),
            ("unary.f32", Some(84), false),
            ("unary.f32", Some(85), false),
            ("unary.f32", Some(86), false),
            ("unaryBits.i32", Some(0), true),
            ("tertiary.i32", Some(0), true),
            ("dot4.f32", None, true),
            ("binaryWithTwoOuts.i32", None, false),
            ("createHandle", None, false),
            ("loadInput.f32", None, false),
            ("cbufferLoadLegacy.i32", None, false),
        ] {
            let args = match opcode {
                Some(op) => vec![m.i32(op), x],
                None => vec![x],
            };
            assert_eq!(
                m.is_speculatable_pure_call(name, &args),
                want,
                "{name} opcode={opcode:?}"
            );
        }
        // Non-constant opcode on `unary` must be rejected.
        let b = m.new_block();
        let one = m.i32(1);
        let dyn_op = m.bin(b, Bin::Add, x, one);
        assert!(!m.is_speculatable_pure_call("unary.f32", &[dyn_op, x]));
    }

    #[test]
    fn guarded_demand_sdiv_urem_divisor_kept_and_fdiv_unwrapped() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let cond_v = m.call(b, reads, vec![z, k1]);
        let num = m.call(b, reads, vec![z, k2]);
        let denom = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g = m.cmp(b, pred::NE, cond_v, z);

        // Integer SDiv and URem must keep their guarded nonzero divisor.
        let safe_sdiv = m.select(b, g, denom, k1);
        let q_s = m.bin(b, Bin::SDiv, num, safe_sdiv);
        let out_s = m.select(b, g, q_s, old);

        let safe_urem = m.select(b, g, denom, k2);
        let q_u = m.bin(b, Bin::URem, num, safe_urem);
        let out_u = m.select(b, g, q_u, old);

        // Float division (`Op::Bin(Bin::SDiv, ..)` on `TypeDef::Float`) never traps and unwraps.
        let num_f = m.cast(b, Cast::Bitcast, num, f32t);
        let denom_f = m.cast(b, Cast::Bitcast, denom, f32t);
        let one_f = m.f32(1.0f32.to_bits());
        let safe_fdiv = m.select(b, g, denom_f, one_f);
        let q_f = m.bin(b, Bin::SDiv, num_f, safe_fdiv);
        let q_fi = m.cast(b, Cast::Bitcast, q_f, i32t);
        let out_f = m.select(b, g, q_fi, old);

        let su = m.bin(b, Bin::Add, out_s, out_u);
        let sum = m.bin(b, Bin::Add, su, out_f);
        m.call(b, writes, vec![sum, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        assert!(
            select_operands(&m, safe_sdiv).is_some(),
            "int SDiv divisor must stay guarded"
        );
        assert!(
            select_operands(&m, safe_urem).is_some(),
            "int URem divisor must stay guarded"
        );
        let V::Inst(q_f_id) = q_f else { unreachable!() };
        assert!(matches!(
            m.insts[q_f_id as usize].op,
            Op::Bin(Bin::SDiv, a, b) if a == num_f && b == denom_f
        ));
        m.write();
    }

    #[test]
    fn known_u32_max_and_f32_finiteness_bounds() {
        let mut k = kit();
        let (i1t, i8t, i32t, f32t) = (k.m.int(1), k.m.int(8), k.m.int(32), k.m.float());
        let (k0, k1, k2, k4, k5) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(4), k.m.i32(5));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        // DXIL intrinsic helpers for known_u32_max.
        let bin_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(bin_i32_ty);
        let bin_i32 =
            k.m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);
        let unary_bits_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(unary_bits_ty);
        let unary_bits = k.m.function(
            "dx.op.unaryBits.i32",
            unary_bits_ty,
            Some(Attr::ReadNone),
            false,
        );
        let id0_ty = k.m.func_ty(i32t, vec![i32t]);
        k.m.ptr(id0_ty);
        let flat_tid = k.m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            id0_ty,
            Some(Attr::ReadNone),
            false,
        );
        let lane_fn = k.m.function(
            "dx.op.waveGetLaneIndex",
            id0_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let tid_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(tid_ty);
        let tid_fn = k.m.function(
            "dx.op.threadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );

        let op96 = k.m.i32(96);
        let op95 = k.m.i32(95);
        let op111 = k.m.i32(111);
        let op31 = k.m.i32(31);
        let op32 = k.m.i32(32);
        let op39 = k.m.i32(39);
        let op40 = k.m.i32(40);
        let bt = k.m.bool(true);

        let v_flat = k.m.call(k.b, flat_tid, vec![op96]);
        let v_tid = k.m.call(k.b, tid_fn, vec![op95, k0]);
        let v_lane = k.m.call(k.b, lane_fn, vec![op111]);
        let v_cnt = k.m.call(k.b, unary_bits, vec![op31, x]);
        let v_fblo = k.m.call(k.b, unary_bits, vec![op32, x]);
        let v_umax = k.m.call(k.b, bin_i32, vec![op39, v_lane, v_cnt]);
        let v_umin = k.m.call(k.b, bin_i32, vec![op40, x, k4]);
        let v_or44 = k.m.bin(k.b, Bin::Or, v_umin, v_umin);
        let v_lshr_dyn = k.m.bin(k.b, Bin::LShr, v_lane, x);
        let v_mul_ok = k.m.bin(k.b, Bin::Mul, v_flat, k4);
        let v_mul_ovf = k.m.bin(k.b, Bin::Mul, x, k4);
        let v_zext_i1 = k.m.cast(k.b, Cast::ZExt, cond, i32t);
        let v_i8_k = k.m.i8(255);
        let v_zext_i8 = k.m.cast(k.b, Cast::ZExt, v_i8_k, i32t);
        let v_urem = k.m.bin(k.b, Bin::URem, x, k5);
        let v_udiv = k.m.bin(k.b, Bin::UDiv, v_flat, k2);
        let v_add_ok = k.m.bin(k.b, Bin::Add, v_lane, v_cnt);

        assert_eq!(k.m.known_u32_max(bt, 8), 1);
        assert_eq!(k.m.known_u32_max(v_i8_k, 8), 255);
        assert_eq!(k.m.known_u32_max(v_zext_i1, 8), 1);
        assert_eq!(k.m.known_u32_max(v_zext_i8, 8), 255);
        assert_eq!(k.m.known_u32_max(v_flat, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_tid, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_lane, 8), 127);
        assert_eq!(k.m.known_u32_max(v_cnt, 8), 32);
        assert_eq!(k.m.known_u32_max(v_fblo, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_umax, 8), 127);
        assert_eq!(k.m.known_u32_max(v_umin, 8), 4);
        // Critical soundness check: max(a)=4, max(b)=4 -> a|b can be 3|4 = 7, NOT 4!
        assert_eq!(k.m.known_u32_max(v_or44, 8), 7);
        // Unmasked dynamic shift: the shift operand (x) is unbounded, so
        // no bound below the type max is provable (poison otherwise).
        assert_eq!(k.m.known_u32_max(v_lshr_dyn, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_mul_ok, 8), 1023 * 4);
        assert_eq!(k.m.known_u32_max(v_mul_ovf, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_urem, 8), 4);
        assert_eq!(k.m.known_u32_max(v_udiv, 8), 1023 / 2);
        assert_eq!(k.m.known_u32_max(v_add_ok, 8), 159);
        assert_eq!(k.m.known_u32_max(v_flat, 0), u32::MAX);

        // S5: f32 nonzero-finite & max_abs_f32 / is_provably_finite_f32 checks.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 =
            k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 =
            k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let ter_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        k.m.ptr(ter_f32_ty);
        let ter_f32 = k.m.function(
            "dx.op.tertiary.f32",
            ter_f32_ty,
            Some(Attr::ReadNone),
            false,
        );

        let f0 = k.m.f32(0.0f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f1_5 = k.m.f32(1.5f32.to_bits());
        let fn2 = k.m.f32((-2.0f32).to_bits());
        let f_sub = k.m.f32(1);
        let f_huge = k.m.f32(1.0e20f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let op6 = k.m.i32(6);
        let op7 = k.m.i32(7);
        let op13 = k.m.i32(13);
        let op35 = k.m.i32(35);
        let op36 = k.m.i32(36);
        let op46 = k.m.i32(46);

        let nz_sel_ok = k.m.select(k.b, cond, f1_5, fn2);
        let nz_sel_bad = k.m.select(k.b, cond, f1_5, f0);
        let nz_neg = k.m.bin(k.b, Bin::Sub, f0, f1_5);
        let nz_fabs = k.m.call(k.b, unary_f32, vec![op6, fn2]);
        let nz_fabs_zero = k.m.call(k.b, unary_f32, vec![op6, f0]);

        assert!(k.m.is_provably_nonzero_finite_f32(f1_5));
        assert!(!k.m.is_provably_nonzero_finite_f32(f0));
        assert!(!k.m.is_provably_nonzero_finite_f32(f_sub));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_sel_ok));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_sel_bad));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_neg));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_fabs));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_fabs_zero));

        let f_ui = k.m.cast(k.b, Cast::UiToFp, x, f32t);
        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_sin_ok = k.m.call(k.b, unary_f32, vec![op13, f_sat]);
        let f_sin_bad = k.m.call(k.b, unary_f32, vec![op13, f_unk]);
        let f_add = k.m.bin(k.b, Bin::Add, f_sat, f1_5);
        let f_mul_ok = k.m.bin(k.b, Bin::Mul, f_sat, fn2);
        let f_mul_ovf = k.m.bin(k.b, Bin::Mul, f_huge, f_huge);
        let f_mad_ok = k.m.call(k.b, ter_f32, vec![op46, f_sat, fn2, f1_5]);
        let f_clamp = {
            let lo = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
            k.m.call(k.b, bin_f32, vec![op36, lo, f1])
        };

        // Acyclic diamond PHI vs cyclic loop PHI.
        let b_l = k.m.new_block();
        let b_r = k.m.new_block();
        let b_j = k.m.new_block();
        let b_loop = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_l, b_r));
        k.m.terminate(b_l, Term::Br(b_j));
        k.m.terminate(b_r, Term::Br(b_j));
        let phi_acyc = k.m.phi(b_j, f32t);
        k.m.set_phi(phi_acyc, vec![(f_sat, b_l), (f1_5, b_r)]);
        k.m.terminate(b_j, Term::Br(b_loop));
        let phi_cyc = k.m.phi(b_loop, f32t);
        let cyc_next = k.m.bin(b_loop, Bin::Add, phi_cyc, f1);
        k.m.set_phi(phi_cyc, vec![(f0, b_j), (cyc_next, b_loop)]);
        k.m.terminate(b_loop, Term::Ret);

        let _ = (i1t, i8t);
        assert!(k.m.is_provably_finite_f32(f_ui, 6));
        assert!(k.m.is_provably_finite_f32(f_sat, 6));
        assert!(k.m.is_provably_finite_f32(f_sin_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sin_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_add, 6));
        assert!(k.m.is_provably_finite_f32(f_mul_ok, 6));
        assert!(
            !k.m.is_provably_finite_f32(f_mul_ovf, 6),
            "1e20 * 1e20 exceeds finite bound"
        );
        assert!(k.m.is_provably_finite_f32(f_mad_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_clamp, 6));
        assert!(
            k.m.is_provably_finite_f32(phi_acyc, 6),
            "acyclic finite PHI must be finite"
        );
        assert!(
            !k.m.is_provably_finite_f32(phi_cyc, 6),
            "cyclic loop PHI must be rejected"
        );
    }
    #[test]
    fn s4_threads_single_pred_phi_trampoline_and_preserves_invariants() {
        // 1. Safe 1-pred empty trampoline into PHI join threads and rewrites PHI incoming block.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let other = k.m.new_block();
        let join = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, other));
        k.m.terminate(e, Term::Br(join));
        k.m.call(other, k.writes, vec![y, k1]);
        k.m.terminate(other, Term::Br(join));
        let phi = k.m.phi(join, i32t);
        k.m.set_phi(phi, vec![(x, e), (y, other)]);
        k.m.call(join, k.writes, vec![phi, k0]);
        k.m.terminate(join, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(
            !reached[e],
            "safe 1-pred empty trampoline e into PHI block must thread"
        );
        assert!(reached[k.b] && reached[other] && reached[join]);
        assert!(
            matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == join && b == other)
        );
        let Op::Phi(inc) = &k.m.insts[match phi {
            V::Inst(id) => id as usize,
            _ => unreachable!(),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(x, k.b), (y, other)]);
        k.m.write();

        // 2. Double trampoline `p -> (e1, e2) -> join` threads at most ONE arm so `p` is not duplicated.
        let mut k2 = kit();
        let i32t = k2.m.int(32);
        let (k0, k1) = (k2.m.i32(0), k2.m.i32(1));
        let x = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let y = k2.m.call(k2.b, k2.reads, vec![k0, k1]);
        let cond = k2.m.cmp(k2.b, pred::IULT, x, y);
        let (e1, e2, join) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(cond, e1, e2));
        k2.m.terminate(e1, Term::Br(join));
        k2.m.terminate(e2, Term::Br(join));
        let phi = k2.m.phi(join, i32t);
        k2.m.set_phi(phi, vec![(x, e1), (y, e2)]);
        k2.m.call(join, k2.writes, vec![phi, k0]);
        k2.m.terminate(join, Term::Ret);

        k2.m.optimise(ALL);
        let r2 = k2.m.reached();
        assert_eq!(
            usize::from(r2[e1]) + usize::from(r2[e2]),
            1,
            "exactly one of the two trampolines must survive to avoid duplicate pred in PHI"
        );
        k2.m.write();

        // 3. Dedicated loop exit into a multi-pred PHI target MUST NOT be threaded.
        let mut k3 = kit();
        let i32t = k3.m.int(32);
        let (k0, k1, k4) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(4));
        let init_v = k3.m.call(k3.b, k3.reads, vec![k0, k0]);
        let init_c = k3.m.cmp(k3.b, pred::IULT, init_v, k4);
        let h = k3.m.new_block();
        let exit_edge = k3.m.new_block();
        let other_arm = k3.m.new_block();
        let multi_exit = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(init_c, h, other_arm));
        let iv = k3.m.phi(h, i32t);
        let next = k3.m.bin(h, Bin::Add, iv, k1);
        let cont = k3.m.cmp(h, pred::IULT, next, k4);
        k3.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k3.m.set_phi(iv, vec![(k0, k3.b), (next, h)]);
        k3.m.terminate(exit_edge, Term::Br(multi_exit));
        k3.m.call(other_arm, k3.writes, vec![init_v, k1]);
        k3.m.terminate(other_arm, Term::Br(multi_exit));
        let exit_phi = k3.m.phi(multi_exit, i32t);
        k3.m.set_phi(exit_phi, vec![(next, exit_edge), (init_v, other_arm)]);
        k3.m.call(multi_exit, k3.writes, vec![exit_phi, k0]);
        k3.m.terminate(multi_exit, Term::Ret);

        k3.m.optimise(ALL);
        let r3 = k3.m.reached();
        assert!(
            r3[exit_edge],
            "dedicated loop exit into multi-pred PHI block must be preserved"
        );
        assert!(
            matches!(k3.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge)
        );
        k3.m.write();
    }

    #[test]
    fn s2_select_i1_collapse_algebra_and_learn_select() {
        // 1. select i1 collapse, CondBr inversion, xor/and/or identities, pow2 udiv/urem.
        let mut k = kit();
        let i1t = k.m.int(1);
        let (k0, k1, k2, k8, k16) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(8), k.m.i32(16));
        let (bt, bf, bu) = (k.m.bool(true), k.m.bool(false), k.m.undef(i1t));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let z = k.m.call(k.b, k.reads, vec![k1, k0]);
        let c = k.m.cmp(k.b, pred::NE, x, k0);
        let t = k.m.cmp(k.b, pred::NE, y, k0);
        let f = k.m.cmp(k.b, pred::NE, z, k0);

        let s_not = k.m.select(k.b, c, bf, bt);
        let s_and = k.m.select(k.b, c, t, bf);
        let s_or = k.m.select(k.b, c, bt, f);
        let s_undef = k.m.select(k.b, c, bu, bf);
        let s_inv = k.m.select(k.b, s_not, x, y);
        let x_dbl = k.m.bin(k.b, Bin::Xor, s_not, bt);
        let a_abs = k.m.bin(k.b, Bin::And, c, s_and);
        let a_comp = k.m.bin(k.b, Bin::And, c, s_not);
        let udiv8 = k.m.bin(k.b, Bin::UDiv, x, k8);
        let urem16 = k.m.bin(k.b, Bin::URem, x, k16);

        let pick_dbl = k.m.select(k.b, x_dbl, k1, k0);
        let pick_abs = k.m.select(k.b, a_abs, k1, k0);
        let pick_comp = k.m.select(k.b, a_comp, k1, k2);
        let pick_or = k.m.select(k.b, s_or, k1, k0);
        let pick_undef = k.m.select(k.b, s_undef, k1, k0);
        k.m.call(k.b, k.writes, vec![s_inv, udiv8]);
        k.m.call(k.b, k.writes, vec![urem16, pick_dbl]);
        k.m.call(k.b, k.writes, vec![pick_abs, pick_comp]);
        k.m.call(k.b, k.writes, vec![pick_or, pick_undef]);

        let b_then = k.m.new_block();
        let b_else = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(s_not, b_then, b_else));
        k.m.call(b_then, k.writes, vec![k1, k0]);
        k.m.terminate(b_then, Term::Ret);
        k.m.call(b_else, k.writes, vec![k2, k0]);
        k.m.terminate(b_else, Term::Ret);

        k.m.optimise(FOLD | REUSE | FACTS | DEAD);

        let inst_op = |v: V| -> &Op {
            let V::Inst(id) = v else {
                panic!("expected inst")
            };
            &k.m.insts[id as usize].op
        };
        // Deviation from upstream: Luna's demand-based FACTS (`guarded_facts`) substitutes
        // `c` by `true` here -- `s_and`'s only consumer reads it under `c` (`a_abs`), and
        // the demand join intersects over consumers, so the substitution is sound; upstream's
        // branch-learn FACTS leaves `And(c, t)`.
        assert!(
            matches!(inst_op(s_and), Op::Bin(Bin::And, a, b) if (*a == c || *a == bt) && *b == t),
            "s_and = {:?}",
            inst_op(s_and)
        );
        assert!(matches!(inst_op(s_or), Op::Bin(Bin::Or, a, b) if *a == c && *b == f));
        assert!(
            matches!(inst_op(s_undef), Op::Select(cond, a, b) if *cond == c && *a == bu && *b == bf),
            "select(c, undef, false) must NOT be rewritten to and"
        );
        assert!(
            matches!(inst_op(s_inv), Op::Select(cond, a, b) if *cond == c && *a == y && *b == x),
            "select(xor(c, true), x, y) must invert to select(c, y, x)"
        );
        assert!(
            matches!(inst_op(udiv8), Op::Bin(Bin::LShr, a, s) if *a == x && k.m.int_k(*s) == Some((32, 3))),
            "udiv by 8 must fold to lshr by 3"
        );
        assert!(
            matches!(inst_op(urem16), Op::Bin(Bin::And, a, m) if *a == x && k.m.int_k(*m) == Some((32, 15))),
            "urem by 16 must fold to and with 15"
        );
        assert!(
            matches!(inst_op(pick_dbl), Op::Select(cond, ..) if *cond == c),
            "xor(xor(c, true), true) must collapse to c"
        );
        assert!(
            matches!(inst_op(pick_abs), Op::Select(cond, ..) if *cond == s_and),
            "and(c, and(c, t)) must collapse to inner and"
        );
        assert_eq!(
            stores(&k.m, k.b)[2][1],
            k2,
            "and(c, xor(c, true)) must fold to false -> k2"
        );
        assert!(
            matches!(k.m.blocks[k.b].term, Some(Term::CondBr(cond, a, b)) if cond == c && a == b_else && b == b_then),
            "CondBr(xor(c, true), t, f) must invert to CondBr(c, f, t)"
        );
        k.m.write();

        // 2. learn(Op::Select) with FACTS only (no FOLD rewriting Select -> And/Or).
        let mut k2_kit = kit();
        let (z0, z1, z2) = (k2_kit.m.i32(0), k2_kit.m.i32(1), k2_kit.m.i32(2));
        let (y_true, y_false) = (k2_kit.m.bool(true), k2_kit.m.bool(false));
        let a = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z0]);
        let b_val = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z1]);
        let c1 = k2_kit.m.cmp(k2_kit.b, pred::NE, a, z0);
        let t1 = k2_kit.m.cmp(k2_kit.b, pred::NE, b_val, z0);
        // select(c1, t1, false): holds == true forces c1 = true and t1 = true;
        // holds == false forces NEITHER.
        let sel_and = k2_kit.m.select(k2_kit.b, c1, t1, y_false);
        let b_true = k2_kit.m.new_block();
        let b_false = k2_kit.m.new_block();
        k2_kit
            .m
            .terminate(k2_kit.b, Term::CondBr(sel_and, b_true, b_false));

        let use_c_in_true = k2_kit.m.select(b_true, c1, z1, z0);
        let use_t_in_true = k2_kit.m.select(b_true, t1, z2, z0);
        k2_kit
            .m
            .call(b_true, k2_kit.writes, vec![use_c_in_true, use_t_in_true]);
        k2_kit.m.terminate(b_true, Term::Ret);

        let use_c_in_false = k2_kit.m.select(b_false, c1, z1, z0);
        // Also test holds == false on select(c1, true, t1) -> forces c1 = false and t1 = false.
        let sel_or = k2_kit.m.select(b_false, c1, y_true, t1);
        let b_or_t = k2_kit.m.new_block();
        let b_or_f = k2_kit.m.new_block();
        k2_kit
            .m
            .call(b_false, k2_kit.writes, vec![use_c_in_false, z0]);
        k2_kit
            .m
            .terminate(b_false, Term::CondBr(sel_or, b_or_t, b_or_f));

        let use_c_or_t = k2_kit.m.select(b_or_t, c1, z1, z0);
        k2_kit.m.call(b_or_t, k2_kit.writes, vec![use_c_or_t, z1]);
        k2_kit.m.terminate(b_or_t, Term::Ret);

        let use_c_or_f = k2_kit.m.select(b_or_f, c1, z1, z0);
        let use_t_or_f = k2_kit.m.select(b_or_f, t1, z2, z0);
        k2_kit
            .m
            .call(b_or_f, k2_kit.writes, vec![use_c_or_f, use_t_or_f]);
        k2_kit.m.terminate(b_or_f, Term::Ret);

        k2_kit.m.optimise(FACTS | DEAD);
        let sel_cond = |v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match k2_kit.m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(
            sel_cond(use_c_in_true),
            y_true,
            "select(c, t, false)==true learns c=true"
        );
        assert_eq!(
            sel_cond(use_t_in_true),
            y_true,
            "select(c, t, false)==true learns t=true"
        );
        assert_eq!(
            sel_cond(use_c_in_false),
            c1,
            "select(c, t, false)==false must not learn c"
        );
        assert_eq!(
            sel_cond(use_c_or_t),
            c1,
            "select(c, true, t)==true must not learn c"
        );
        assert_eq!(
            sel_cond(use_c_or_f),
            y_false,
            "select(c, true, t)==false learns c=false"
        );
        assert_eq!(
            sel_cond(use_t_or_f),
            y_false,
            "select(c, true, t)==false learns t=false"
        );
        k2_kit.m.write();
    }

    #[test]
    fn p4_3_select_i1_absorption_and_learn_common_conjunct() {
        // 1. learn(Op::Select) common-conjunct & common-disjunct (FACTS | DEAD only, no FOLD).
        let mut k1 = kit();
        let (z0, z1, z2, z3) = (k1.m.i32(0), k1.m.i32(1), k1.m.i32(2), k1.m.i32(3));
        let (bt, bf) = (k1.m.bool(true), k1.m.bool(false));
        let r0 = k1.m.call(k1.b, k1.reads, vec![z0, z0]);
        let r1 = k1.m.call(k1.b, k1.reads, vec![z0, z1]);
        let r2 = k1.m.call(k1.b, k1.reads, vec![z0, z2]);
        let r3 = k1.m.call(k1.b, k1.reads, vec![z0, z3]);
        let a = k1.m.cmp(k1.b, pred::NE, r0, z0);
        let b = k1.m.cmp(k1.b, pred::NE, r1, z0);
        let c = k1.m.cmp(k1.b, pred::NE, r2, z0);
        let d = k1.m.cmp(k1.b, pred::NE, r3, z0);

        // 1a: select(c, a, and(a, b)) -> holds=true learns a=true (not b/c); holds=false learns nothing.
        let ab_and = k1.m.bin(k1.b, Bin::And, a, b);
        let sel_cc1 = k1.m.select(k1.b, c, a, ab_and);
        let b1_t = k1.m.new_block();
        let b1_f = k1.m.new_block();
        k1.m.terminate(k1.b, Term::CondBr(sel_cc1, b1_t, b1_f));

        let t1_a = k1.m.select(b1_t, a, z1, z0);
        let t1_b = k1.m.select(b1_t, b, z1, z0);
        let t1_c = k1.m.select(b1_t, c, z1, z0);
        k1.m.call(b1_t, k1.writes, vec![t1_a, t1_b]);
        k1.m.call(b1_t, k1.writes, vec![t1_c, z0]);
        k1.m.terminate(b1_t, Term::Ret);

        // 1b: inside b1_f (where a is NOT learned), test select(c, and(a, d), and(b, a)).
        let f1_a = k1.m.select(b1_f, a, z1, z0);
        k1.m.call(b1_f, k1.writes, vec![f1_a, z0]);
        let ad_and = k1.m.bin(b1_f, Bin::And, a, d);
        let ba_and = k1.m.bin(b1_f, Bin::And, b, a);
        let sel_cc2 = k1.m.select(b1_f, c, ad_and, ba_and);
        let b2_t = k1.m.new_block();
        let b2_f = k1.m.new_block();
        k1.m.terminate(b1_f, Term::CondBr(sel_cc2, b2_t, b2_f));

        let t2_a = k1.m.select(b2_t, a, z1, z0);
        let t2_d = k1.m.select(b2_t, d, z1, z0);
        k1.m.call(b2_t, k1.writes, vec![t2_a, t2_d]);
        k1.m.terminate(b2_t, Term::Ret);

        // 1c: inside b2_f, test common disjunct select(c, a, or(a, b)) -> holds=false learns a=false.
        let ab_or = k1.m.bin(b2_f, Bin::Or, a, b);
        let sel_cd1 = k1.m.select(b2_f, c, a, ab_or);
        let b3_t = k1.m.new_block();
        let b3_f = k1.m.new_block();
        k1.m.terminate(b2_f, Term::CondBr(sel_cd1, b3_t, b3_f));

        let t3_a = k1.m.select(b3_t, a, z1, z0);
        k1.m.call(b3_t, k1.writes, vec![t3_a, z0]);
        // 1d: inside b3_t (where a is NOT learned), test select(c, or(d, a), or(a, b)).
        let da_or = k1.m.bin(b3_t, Bin::Or, d, a);
        let sel_cd2 = k1.m.select(b3_t, c, da_or, ab_or);
        let b4_t = k1.m.new_block();
        let b4_f = k1.m.new_block();
        k1.m.terminate(b3_t, Term::CondBr(sel_cd2, b4_t, b4_f));

        k1.m.call(b4_t, k1.writes, vec![z1, z0]);
        k1.m.terminate(b4_t, Term::Ret);

        let f4_a = k1.m.select(b4_f, a, z1, z0);
        let f4_d = k1.m.select(b4_f, d, z1, z0);
        k1.m.call(b4_f, k1.writes, vec![f4_a, f4_d]);
        k1.m.terminate(b4_f, Term::Ret);

        let f3_a = k1.m.select(b3_f, a, z1, z0);
        let f3_b = k1.m.select(b3_f, b, z1, z0);
        k1.m.call(b3_f, k1.writes, vec![f3_a, f3_b]);
        k1.m.terminate(b3_f, Term::Ret);

        k1.m.optimise(FACTS | DEAD);
        let sel_cond = |m: &Module, v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(
            sel_cond(&k1.m, t1_a),
            bt,
            "select(c, a, a&b)==true must learn a=true"
        );
        assert_eq!(
            sel_cond(&k1.m, t1_b),
            b,
            "select(c, a, a&b)==true must not learn b"
        );
        assert_eq!(
            sel_cond(&k1.m, t1_c),
            c,
            "select(c, a, a&b)==true must not learn c"
        );
        assert_eq!(
            sel_cond(&k1.m, f1_a),
            a,
            "select(c, a, a&b)==false must not learn a"
        );
        assert_eq!(
            sel_cond(&k1.m, t2_a),
            bt,
            "select(c, a&d, b&a)==true must learn a=true"
        );
        assert_eq!(
            sel_cond(&k1.m, t2_d),
            d,
            "select(c, a&d, b&a)==true must not learn d"
        );
        assert_eq!(
            sel_cond(&k1.m, t3_a),
            a,
            "select(c, a, a|b)==true must not learn a"
        );
        assert_eq!(
            sel_cond(&k1.m, f3_a),
            bf,
            "select(c, a, a|b)==false must learn a=false"
        );
        assert_eq!(
            sel_cond(&k1.m, f3_b),
            b,
            "select(c, a, a|b)==false must not learn b"
        );
        assert_eq!(
            sel_cond(&k1.m, f4_a),
            bf,
            "select(c, d|a, a|b)==false must learn a=false"
        );
        assert_eq!(
            sel_cond(&k1.m, f4_d),
            d,
            "select(c, d|a, a|b)==false must not learn d"
        );
        k1.m.write();

        // 2. Zero-alloc simplify() select i1 rules (FOLD | DEAD, zero new inst allocations).
        let mut k2 = kit();
        let i1t = k2.m.int(1);
        let (q0, q1, q2, q3) = (k2.m.i32(0), k2.m.i32(1), k2.m.i32(2), k2.m.i32(3));
        let (qt, qu) = (k2.m.bool(true), k2.m.undef(i1t));
        let v0 = k2.m.call(k2.b, k2.reads, vec![q0, q0]);
        let v1 = k2.m.call(k2.b, k2.reads, vec![q0, q1]);
        let v2 = k2.m.call(k2.b, k2.reads, vec![q0, q2]);
        let v3 = k2.m.call(k2.b, k2.reads, vec![q0, q3]);
        let sc = k2.m.cmp(k2.b, pred::NE, v0, q0);
        let sa = k2.m.cmp(k2.b, pred::NE, v1, q0);
        let sb = k2.m.cmp(k2.b, pred::NE, v2, q0);
        let sx = k2.m.cmp(k2.b, pred::NE, v3, q0);
        let not_sc = k2.m.bin(k2.b, Bin::Xor, sc, qt);

        let and_cx = k2.m.bin(k2.b, Bin::And, sc, sx);
        let or_cx = k2.m.bin(k2.b, Bin::Or, sc, sx);
        let and_a_notc = k2.m.bin(k2.b, Bin::And, sa, not_sc);
        let or_a_c = k2.m.bin(k2.b, Bin::Or, sa, sc);
        let and_a_c = k2.m.bin(k2.b, Bin::And, sa, sc);

        let s_ccf = k2.m.select(k2.b, sc, sc, sb);
        let s_ctc = k2.m.select(k2.b, sc, sa, sc);
        let s_and_f = k2.m.select(k2.b, sc, sa, and_cx);
        let s_or_t = k2.m.select(k2.b, sc, or_cx, sb);
        let s_peel_t = k2.m.select(k2.b, sc, and_cx, sb);
        let s_peel_f = k2.m.select(k2.b, sc, sa, or_cx);
        let s_id_notc = k2.m.select(k2.b, sc, sa, and_a_notc);
        let s_id_orc = k2.m.select(k2.b, sc, sa, or_a_c);
        let s_id_andc = k2.m.select(k2.b, sc, and_a_c, sa);
        let s_undef_f = k2.m.select(k2.b, sc, sc, qu);
        let s_undef_t = k2.m.select(k2.b, sc, qu, and_cx);

        // Keep `and_a_notc` multi-use so `simplify()` (not `factor_select_i1`) collapses `s_id_notc`.
        let p_multi_notc = k2.m.select(k2.b, and_a_notc, q1, q0);
        let p_id_notc = k2.m.select(k2.b, s_id_notc, q1, q0);
        let p_id_orc = k2.m.select(k2.b, s_id_orc, q1, q0);
        let p_id_andc = k2.m.select(k2.b, s_id_andc, q1, q0);
        for v in [
            s_ccf, s_ctc, s_and_f, s_or_t, s_peel_t, s_peel_f, s_undef_f, s_undef_t,
        ] {
            let w = k2.m.select(k2.b, v, q1, q0);
            k2.m.call(k2.b, k2.writes, vec![w, q0]);
        }
        k2.m.call(k2.b, k2.writes, vec![p_multi_notc, p_id_notc]);
        k2.m.call(k2.b, k2.writes, vec![p_id_orc, p_id_andc]);
        k2.m.terminate(k2.b, Term::Ret);

        let insts_before = k2.m.insts.len();
        k2.m.optimise(FOLD | DEAD);
        assert_eq!(
            k2.m.insts.len(),
            insts_before,
            "simplify() must allocate zero instructions"
        );

        fn op_of(m: &Module, v: V) -> &Op {
            let V::Inst(id) = v else {
                panic!("expected inst")
            };
            &m.insts[id as usize].op
        }
        assert!(matches!(op_of(&k2.m, s_ccf), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(op_of(&k2.m, s_ctc), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_and_f), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_or_t), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(
            op_of(&k2.m, s_peel_t),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sx && *ff == sb
        ));
        assert!(matches!(
            op_of(&k2.m, s_peel_f),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sa && *ff == sx
        ));
        assert_eq!(
            sel_cond(&k2.m, p_id_notc),
            sa,
            "select(c, a, a & !c) must collapse to a"
        );
        assert_eq!(
            sel_cond(&k2.m, p_id_orc),
            sa,
            "select(c, a, a | c) must collapse to a"
        );
        assert_eq!(
            sel_cond(&k2.m, p_id_andc),
            sa,
            "select(c, a & c, a) must collapse to a"
        );
        assert!(
            matches!(op_of(&k2.m, s_undef_f), Op::Select(_, _, ff) if *ff == qu),
            "select(c, c, undef) must not rewrite to or"
        );
        assert!(
            matches!(op_of(&k2.m, s_undef_t), Op::Select(_, tt, _) if *tt == qu),
            "select(c, undef, and(c, x)) must not rewrite to and"
        );
        k2.m.write();

        // 3. factor_select_i1() single-use in-place rewrite + multi-use & dominance guards.
        let mut k3 = kit();
        let (p0, p1, p2, p3) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(2), k3.m.i32(3));
        let m0 = k3.m.call(k3.b, k3.reads, vec![p0, p0]);
        let m1 = k3.m.call(k3.b, k3.reads, vec![p0, p1]);
        let m2 = k3.m.call(k3.b, k3.reads, vec![p0, p2]);
        let m3 = k3.m.call(k3.b, k3.reads, vec![p0, p3]);
        let fa = k3.m.cmp(k3.b, pred::NE, m0, p0);
        let fb = k3.m.cmp(k3.b, pred::NE, m1, p0);
        let fc_early = k3.m.cmp(k3.b, pred::NE, m2, p0);

        // 3a. Single-use `and(a, b)` with dominating `c_early`: rewrites in place to `and(a, or(c, b))`.
        let u_and = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_and = k3.m.select(k3.b, fc_early, fa, u_and);

        // 3b. Multi-use `and(a, b)`: MUST NOT rewrite!
        let u_multi = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_multi = k3.m.select(k3.b, fc_early, fa, u_multi);

        // 3c. Single-use `and(a, b)` where `c_late` is defined AFTER `u_late`: MUST NOT rewrite!
        let u_late = k3.m.bin(k3.b, Bin::And, fa, fb);
        let fc_late = k3.m.cmp(k3.b, pred::NE, m3, p0);
        let sel_late = k3.m.select(k3.b, fc_late, fa, u_late);

        let w_u_multi = k3.m.select(k3.b, u_multi, p1, p0);
        let w_sel_multi = k3.m.select(k3.b, sel_multi, p1, p0);
        let w_sel_late = k3.m.select(k3.b, sel_late, p1, p0);
        k3.m.call(k3.b, k3.writes, vec![w_u_multi, w_sel_multi]);
        k3.m.call(k3.b, k3.writes, vec![w_sel_late, p0]);

        let bf_t = k3.m.new_block();
        let bf_f = k3.m.new_block();
        let bf2_t = k3.m.new_block();
        let bf2_f = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(sel_and, bf_t, bf_f));

        let check_a_t = k3.m.select(bf_t, fa, p1, p0);
        k3.m.call(bf_t, k3.writes, vec![check_a_t, p0]);
        k3.m.terminate(bf_t, Term::Ret);

        // 3d. Dual single-use `or(a, b)` with cross-block dominating `c_early`: rewrites to `or(a, and(c, b))`.
        let u_or = k3.m.bin(bf_f, Bin::Or, fa, fb);
        let sel_or = k3.m.select(bf_f, fc_early, u_or, fa);
        k3.m.terminate(bf_f, Term::CondBr(sel_or, bf2_t, bf2_f));

        k3.m.call(bf2_t, k3.writes, vec![p1, p0]);
        k3.m.terminate(bf2_t, Term::Ret);

        let check_a_f = k3.m.select(bf2_f, fa, p1, p2);
        k3.m.call(bf2_f, k3.writes, vec![check_a_f, p0]);
        k3.m.terminate(bf2_f, Term::Ret);

        let k3_insts_before = k3.m.insts.len();
        k3.m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(
            k3.m.insts.len(),
            k3_insts_before,
            "factor_select_i1 must allocate zero instructions"
        );

        assert!(
            matches!(op_of(&k3.m, u_and), Op::Bin(Bin::Or, x, y) if *x == fc_early && *y == fb)
        );
        assert!(
            matches!(op_of(&k3.m, sel_and), Op::Bin(Bin::And, x, y) if *x == fa && *y == u_and)
        );
        assert_eq!(
            stores(&k3.m, bf_t),
            [[p1, p0]],
            "factored And unlocks learn(a=true)"
        );

        assert!(
            matches!(op_of(&k3.m, u_or), Op::Bin(Bin::And, x, y) if *x == fc_early && *y == fb)
        );
        assert!(matches!(op_of(&k3.m, sel_or), Op::Bin(Bin::Or, x, y) if *x == fa && *y == u_or));
        assert_eq!(
            stores(&k3.m, bf2_f),
            [[p2, p0]],
            "factored Or unlocks learn(a=false)"
        );

        assert!(
            matches!(op_of(&k3.m, u_multi), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "multi-use and(a, b) must NOT be mutated in place"
        );
        assert!(
            matches!(op_of(&k3.m, sel_multi), Op::Select(cc, tt, ff) if *cc == fc_early && *tt == fa && *ff == u_multi),
            "select of multi-use and(a, b) must remain Select"
        );
        assert!(
            matches!(op_of(&k3.m, u_late), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "u_late must NOT be mutated when c_late does not dominate it"
        );
        assert!(
            matches!(op_of(&k3.m, sel_late), Op::Select(cc, tt, ff) if *cc == fc_late && *tt == fa && *ff == u_late),
            "select with non-dominating c_late must remain Select"
        );
        k3.m.write();
    }

    #[test]
    fn s1b_slot_memory_fixed_cse_across_store() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function(
            "dx.op.createHandleFromBinding",
            f_bind_ty,
            Some(Attr::ReadNone),
            false,
        );
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function(
            "dx.op.annotateHandle",
            f_ann_ty,
            Some(Attr::ReadNone),
            false,
        );
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function(
            "dx.op.rawBufferLoad.i32",
            f_load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let f_store_ty = m.func_ty(
            void,
            vec![
                i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t,
            ],
        );
        m.ptr(f_store_ty);
        let f_store = m.function(
            "dx.op.rawBufferStore.i32",
            f_store_ty,
            Some(Attr::NoUnwind),
            false,
        );

        let b = m.new_block();
        let slot_mem = m.i32(u32::from(SLOT_MEMORY));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let bind_mem = m.aggregate(bind_ty, &[slot_mem, slot_mem, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let undef = m.undef(i32t);
        let mask15 = m.i8(15);

        let h_mem_raw = m.call(b, f_bind, vec![op_bind, bind_mem, slot_mem, b_false]);
        let h_mem = m.call(b, f_ann, vec![op_ann, h_mem_raw, props]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props]);

        let r1 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v1 = m.extract(b, r1, 0);
        m.call(
            b,
            f_store,
            vec![op_store, h_uav, c0, undef, v1, v1, v1, v1, mask15, c4],
        );
        let r2 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v2 = m.extract(b, r2, 0);
        let sum = m.bin(b, Bin::Add, v1, v2);
        m.call(
            b,
            f_store,
            vec![op_store, h_uav, c4, undef, sum, sum, sum, sum, mask15, c4],
        );
        m.terminate(b, Term::Ret);

        m.optimise(FIXED | REUSE | DEAD);
        let mem_loads = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(
            mem_loads, 1,
            "SLOT_MEMORY (t254) loads must CSE across buffer stores under FIXED"
        );
        m.write();
    }

    #[test]
    fn umin_folding_and_blackwell_hang_guard_safety() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let umin_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(umin_ty);
        let umin_fn =
            k.m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let op40 = k.m.i32(40);
        let k0 = k.m.i32(0);
        let k1 = k.m.i32(1);
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);

        let umin = |m: &mut Module, a: V, b: V| m.call(k.b, umin_fn, vec![op40, a, b]);

        // 1. UMin(const_a, const_b) -> min(a, b)
        let k500 = k.m.i32(500);
        let k100 = k.m.i32(100);
        let c_fold = umin(&mut k.m, k500, k100);

        // 2. UMin(UMin(x, 606782), 999999) -> UMin(x, 606782)
        let k606 = k.m.i32(606_782);
        let k999 = k.m.i32(999_999);
        let u1 = umin(&mut k.m, x, k606);
        let u1_outer = umin(&mut k.m, u1, k999);

        // 3. UMin(UMin(y, 999999), 606782) -> UMin(y, 606782) (inner dropped)
        let u2 = umin(&mut k.m, y, k999);
        let u2_outer = umin(&mut k.m, u2, k606);

        // 4. Provably in-range t252 offset: UMin((x >> 5) << 2, 0x7fffffc0) -> (x >> 5) << 2
        let guard = k.m.i32(0x7fff_ffc0);
        let k5 = k.m.i32(5);
        let k2 = k.m.i32(2);
        let sh5 = k.m.bin(k.b, Bin::LShr, x, k5);
        let t252_byte = k.m.bin(k.b, Bin::Shl, sh5, k2);
        let t252_clamped = umin(&mut k.m, t252_byte, guard);

        // 5. Provably in-range t253 offset: UMin(UMin(x, 2097151) << 2, 0x7fffffc0) -> UMin(x, 2097151) << 2
        let k2m = k.m.i32(2_097_151);
        let slot = umin(&mut k.m, x, k2m);
        let t253_byte = k.m.bin(k.b, Bin::Shl, slot, k2);
        let t253_clamped = umin(&mut k.m, t253_byte, guard);

        // 6. ZExt(i1) and Select of masked values <= guard
        let cmp = k.m.cmp(k.b, pred::NE, x, k0);
        let zx = k.m.cast(k.b, Cast::ZExt, cmp, i32t);
        let k32 = k.m.i32(32);
        let zx_clamped = umin(&mut k.m, zx, k32);

        // 7. NEGATIVE / BLACKWELL HANG-GUARD TESTS: MUST NOT BE REMOVED!
        let k4 = k.m.i32(4);
        // 7a. Unproven dynamic x
        let keep_dyn = umin(&mut k.m, x, guard);
        // 7b. `in_heap` `entry << 4` (unbounded shift)
        let sh4 = k.m.bin(k.b, Bin::Shl, x, k4);
        let keep_sh4 = umin(&mut k.m, sh4, guard);
        // 7c. `(x & 0x07FF_FFFF) << 4`: max is 0x7FFF_FFF0 > 0x7FFF_FFC0!
        let m27 = k.m.i32(0x07ff_ffff);
        let masked27 = k.m.bin(k.b, Bin::And, x, m27);
        let sh4_27 = k.m.bin(k.b, Bin::Shl, masked27, k4);
        let keep_27 = umin(&mut k.m, sh4_27, guard);
        // 7d. `x + 4` (can wrap past 2^32!)
        let add4 = k.m.bin(k.b, Bin::Add, x, k4);
        let keep_add4 = umin(&mut k.m, add4, guard);

        // Keep all results live via writes.
        let mut sink = c_fold;
        for v in [
            u1_outer,
            u2_outer,
            t252_clamped,
            t253_clamped,
            zx_clamped,
            keep_dyn,
            keep_sh4,
            keep_27,
            keep_add4,
        ] {
            sink = k.m.bin(k.b, Bin::Add, sink, v);
        }
        k.m.call(k.b, k.writes, vec![k0, sink]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | REUSE | DEAD);

        // Count remaining UMin calls:
        // Kept: u1 (x, 606782), u2_outer (y, 606782), slot (x, 2097151),
        //       keep_dyn, keep_sh4, keep_27, keep_add4 = 7 UMin calls total!
        // Folded away: c_fold, u1_outer, u2 (inner), t252_clamped, t253_clamped, zx_clamped = 6 removed!
        let umin_calls: Vec<(V, V)> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&id| match &k.m.insts[id as usize].op {
                Op::Call(f, args) => k.m.umin_args(*f, args),
                _ => None,
            })
            .collect();
        assert_eq!(
            umin_calls.len(),
            7,
            "expected exactly 7 remaining UMin calls (3 inner clamps + 4 hang guards), got {umin_calls:?}"
        );
        // Confirm all 4 Blackwell 0x7fffffc0 hang guards on unproven offsets survived!
        let guard_calls = umin_calls
            .iter()
            .filter(|&&(_, b)| k.m.int_k(b) == Some((32, 0x7fff_ffc0)))
            .count();
        assert_eq!(
            guard_calls, 4,
            "all 4 unproven 0x7fffffc0 hang guards must be preserved, got {umin_calls:?}"
        );
        // Confirm no 999_999 clamp survived.
        assert!(
            !umin_calls
                .iter()
                .any(|&(_, b)| k.m.int_k(b) == Some((32, 999_999))),
            "outer redundant 999999 clamp must be folded away"
        );
        k.m.write();
    }

    #[test]
    fn p3c3a_rsqrt_fmax_samplecmp_finiteness_and_post_fold_legacy_mul() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));

        // 1. Extended known_u32_max (Phi, Ubfe, Shl+LShr) & f32 finiteness/nonzero bounds.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k4, k6, k10, k24, k25, k255) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(6),
            k.m.i32(10),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(255),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        let ter_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        k.m.ptr(ter_i32_ty);
        let ter_i32 = k.m.function(
            "dx.op.tertiary.i32",
            ter_i32_ty,
            Some(Attr::ReadNone),
            false,
        );
        let op51 = k.m.i32(51);
        let ubfe6 = k.m.call(k.b, ter_i32, vec![op51, k6, k4, x]);
        let ubfe0 = k.m.call(k.b, ter_i32, vec![op51, k0, k4, x]);
        let shl24 = k.m.bin(k.b, Bin::Shl, x, k24);
        let shl_lshr = k.m.bin(k.b, Bin::LShr, shl24, k24);
        assert_eq!(k.m.known_u32_max(ubfe6, 12), 63);
        assert_eq!(k.m.known_u32_max(ubfe0, 12), 0);
        assert_eq!(k.m.known_u32_max(shl_lshr, 12), 255);

        // Acyclic vs cyclic integer PHI in known_u32_max.
        let b_a = k.m.new_block();
        let b_b = k.m.new_block();
        let b_j = k.m.new_block();
        let b_lp = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_a, b_b));
        k.m.terminate(b_a, Term::Br(b_j));
        k.m.terminate(b_b, Term::Br(b_j));
        let iphi_acyc = k.m.phi(b_j, i32t);
        k.m.set_phi(iphi_acyc, vec![(k10, b_a), (k25, b_b)]);
        k.m.terminate(b_j, Term::Br(b_lp));
        let iphi_cyc = k.m.phi(b_lp, i32t);
        let iphi_next = k.m.bin(b_lp, Bin::Add, iphi_cyc, k1);
        k.m.set_phi(iphi_cyc, vec![(k0, b_j), (iphi_next, b_lp)]);
        k.m.terminate(b_lp, Term::Ret);
        assert_eq!(k.m.known_u32_max(iphi_acyc, 12), 25);
        assert_eq!(k.m.known_u32_max(iphi_cyc, 12), u32::MAX);

        // Float bounds: Rsqrt, FDiv, Sqrt, Exp, Log, Dot3, SampleCmp, UiToFp tightening.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 =
            k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 =
            k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let dot3_ty =
            k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        k.m.ptr(dot3_ty);
        let dot3_fn =
            k.m.function("dx.op.dot3.f32", dot3_ty, Some(Attr::ReadNone), false);
        let res_ret_f32 =
            k.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let scmp_ty = k.m.func_ty(res_ret_f32, vec![i32t, f32t]);
        k.m.ptr(scmp_ty);
        let scmp_fn = k.m.function(
            "dx.op.sampleCmpLevelZero.f32",
            scmp_ty,
            Some(Attr::ReadOnly),
            false,
        );

        let f0 = k.m.f32(0.0f32.to_bits());
        let feps = k.m.f32(1e-6f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f10 = k.m.f32(10.0f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, x, f32t);
        let f_unk2 = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let (op7, op21, op23, op24, op25, op35, op36, op55, op65) = (
            k.m.i32(7),
            k.m.i32(21),
            k.m.i32(23),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(35),
            k.m.i32(36),
            k.m.i32(55),
            k.m.i32(65),
        );

        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_fmax_eps = k.m.call(k.b, bin_f32, vec![op35, f_unk, feps]);
        let f_fmax_zero = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
        let f_clamp_pos = k.m.call(k.b, bin_f32, vec![op36, f_fmax_eps, f1]);
        let f_rsqrt_ok = k.m.call(k.b, unary_f32, vec![op25, f_fmax_eps]);
        let f_rsqrt_bad = k.m.call(k.b, unary_f32, vec![op25, f_fmax_zero]);
        let f_div_ok = k.m.bin(k.b, Bin::SDiv, f_sat, f_fmax_eps);
        let f_sqrt_ok = k.m.call(k.b, unary_f32, vec![op24, f_clamp_pos]);
        let f_sqrt_bad = k.m.call(k.b, unary_f32, vec![op24, f_unk]);
        let f_fmin10 = k.m.call(k.b, bin_f32, vec![op36, f_unk, f10]);
        let f_exp_ok = k.m.call(k.b, unary_f32, vec![op21, f_fmin10]);
        let f_exp_bad = k.m.call(k.b, unary_f32, vec![op21, f_unk]);
        let f_log_ok = k.m.call(k.b, unary_f32, vec![op23, f_clamp_pos]);
        let f_dot3 =
            k.m.call(k.b, dot3_fn, vec![op55, f_sat, f_sat, f_sat, f1, f1, f1]);
        let scmp_ret = k.m.call(k.b, scmp_fn, vec![op65, f_unk]);
        let f_scmp = k.m.extract(k.b, scmp_ret, 0);
        let f_one_plus_sat = k.m.bin(k.b, Bin::Add, f1, f_sat);
        let u8_v = k.m.bin(k.b, Bin::And, x, k255);
        let f_ui_tight = k.m.cast(k.b, Cast::UiToFp, u8_v, f32t);

        assert!(k.m.is_provably_finite_f32(f_rsqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_rsqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_div_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_sqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_exp_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_exp_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_log_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_dot3, 6));
        assert!(k.m.is_provably_finite_f32(f_scmp, 6));
        assert_eq!(k.m.max_abs_f32(f_ui_tight, 4, &mut Vec::new()), Some(255.0));
        assert!(k.m.is_provably_nonzero_finite_f32(f_clamp_pos));
        assert!(k.m.is_provably_nonzero_finite_f32(f_one_plus_sat));
        assert!(
            !k.m.is_provably_nonzero_finite_f32(f_fmax_eps),
            "unbounded FMax(x, eps) can be +Inf and must not be nonzero-finite"
        );

        // 2. Post-fold legacy_mul cleanup in opt.rs simplify():
        let build_legacy_mul_case = |bits: u32| -> (Module, usize, usize) {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k2 = kit();
            let (i32t, f32t) = (k2.m.int(32), k2.m.float());
            let (z0, z1) = (k2.m.i32(0), k2.m.i32(1));
            let a_i = k2.m.call(k2.b, k2.reads, vec![z0, z0]);
            let b_i = k2.m.call(k2.b, k2.reads, vec![z0, z1]);
            let fa = k2.m.cast(k2.b, Cast::Bitcast, a_i, f32t);
            let fb = k2.m.cast(k2.b, Cast::Bitcast, b_i, f32t);

            let unary_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t]);
            k2.m.ptr(unary_f32_ty);
            let unary_f32 =
                k2.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
            let bin_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t, f32t]);
            k2.m.ptr(bin_f32_ty);
            let bin_f32 =
                k2.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
            let res_ret_f32 =
                k2.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let scmp_ty = k2.m.func_ty(res_ret_f32, vec![i32t, f32t]);
            k2.m.ptr(scmp_ty);
            let scmp_fn = k2.m.function(
                "dx.op.sampleCmpLevelZero.f32",
                scmp_ty,
                Some(Attr::ReadOnly),
                false,
            );

            let f0 = k2.m.f32(0.0f32.to_bits());
            let feps = k2.m.f32(1e-6f32.to_bits());
            let f1 = k2.m.f32(1.0f32.to_bits());
            let (op25, op35, op36, op65) = (k2.m.i32(25), k2.m.i32(35), k2.m.i32(36), k2.m.i32(65));

            // Half-finite legacy_mul with provably nonzero-finite factor `clamp(fa, 1e-6, 1.0)`:
            let cl_lo = k2.m.call(k2.b, bin_f32, vec![op35, fa, feps]);
            let cl = k2.m.call(k2.b, bin_f32, vec![op36, cl_lo, f1]);
            let m_half = k2.m.bin(k2.b, Bin::Mul, cl, fb);
            let c_half = k2.m.cmp(k2.b, pred::OEQ, cl, f0);
            let sel_half = k2.m.select(k2.b, c_half, f0, m_half);

            // Full legacy_mul with `rsqrt(FMax(fa, 1e-6))` * `sampleCmp`: both finite!
            let rsq = k2.m.call(k2.b, unary_f32, vec![op25, cl_lo]);
            let scmp_r = k2.m.call(k2.b, scmp_fn, vec![op65, fb]);
            let scmp = k2.m.extract(k2.b, scmp_r, 0);
            let m_full = k2.m.bin(k2.b, Bin::Mul, rsq, scmp);
            let c_a = k2.m.cmp(k2.b, pred::OEQ, rsq, f0);
            let c_b = k2.m.cmp(k2.b, pred::OEQ, scmp, f0);
            let c_or = k2.m.bin(k2.b, Bin::Or, c_a, c_b);
            let sel_full = k2.m.select(k2.b, c_or, f0, m_full);

            let out0 = k2.m.cast(k2.b, Cast::Bitcast, sel_half, i32t);
            let out1 = k2.m.cast(k2.b, Cast::Bitcast, sel_full, i32t);
            k2.m.call(k2.b, k2.writes, vec![out0, out1]);
            k2.m.terminate(k2.b, Term::Ret);
            k2.m.optimise(ALL);
            let selects = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Select(..)))
                .count();
            let cmps = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Cmp(..)))
                .count();
            k2.m.write();
            (k2.m, selects, cmps)
        };

        // At bits=0: half-finite nonzero-finite folds unconditionally (0 selects for it),
        // while finite*finite (rsqrt * sampleCmp) keeps its 1 select + 2 cmps.
        let (_, sel0, cmp0) = build_legacy_mul_case(0);
        assert_eq!(
            sel0, 1,
            "at bits=0, nonzero-finite half-finite folds, finite*finite stays guarded"
        );
        assert_eq!(cmp0, 2);

        // At bits=2 the same: finite factors of unknown sign keep both compares, as
        // `-3 * 0` would be -0 where the select gives +0. (Upstream 236f4d10.)
        let (_, sel2, cmp2) = build_legacy_mul_case(2);
        assert_eq!(
            sel2, 1,
            "at bits=2, finite*finite of unknown sign must stay guarded"
        );
        assert_eq!(cmp2, 2);
        let _ = f_unk2;
    }

    /// The legacy-multiply selects keep their compares for finite factors of unknown
    /// sign with every `LARP_HOST_FLOAT` bit: `select(b == 0, 0, a * b)` and
    /// `select(a == 0 || b == 0, 0, a * b)` give +0 for `a = -3, b = 0`, the plain
    /// product -0.
    #[test]
    fn legacy_mul_selects_of_signed_finite_factors_stay() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));
        for bits in [0, 2, 7] {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (z0, z1) = (k.m.i32(0), k.m.i32(1));
            let a_i = k.m.call(k.b, k.reads, vec![z0, z0]);
            let b_i = k.m.call(k.b, k.reads, vec![z0, z1]);
            // Finite (|x| <= 2^31) and of either sign.
            let a = k.m.cast(k.b, Cast::SiToFp, a_i, f32t);
            let b = k.m.cast(k.b, Cast::SiToFp, b_i, f32t);
            let f0 = k.m.f32(0.0f32.to_bits());
            let m_half = k.m.bin(k.b, Bin::Mul, a, b);
            let b_zero = k.m.cmp(k.b, pred::OEQ, b, f0);
            let half = k.m.select(k.b, b_zero, f0, m_half);
            let m_full = k.m.bin(k.b, Bin::Mul, a, b);
            let a_zero = k.m.cmp(k.b, pred::OEQ, a, f0);
            let b_zero2 = k.m.cmp(k.b, pred::OEQ, b, f0);
            let either = k.m.bin(k.b, Bin::Or, a_zero, b_zero2);
            let full = k.m.select(k.b, either, f0, m_full);
            let out0 = k.m.cast(k.b, Cast::Bitcast, half, i32t);
            let out1 = k.m.cast(k.b, Cast::Bitcast, full, i32t);
            k.m.call(k.b, k.writes, vec![out0, out1]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            let body = &k.m.blocks[k.b].body;
            let count = |f: fn(&Op) -> bool| {
                body.iter()
                    .filter(|&&id| f(&k.m.insts[id as usize].op))
                    .count()
            };
            // (the two products and the zero compares of `b` may merge; each select stays)
            assert_eq!(
                count(|op| matches!(op, Op::Select(..))),
                2,
                "bits={bits}: both selects must stay"
            );
            assert!(
                count(|op| matches!(op, Op::Cmp(..))) >= 2,
                "bits={bits}: compares of a and b must stay"
            );
            k.m.write();
        }
    }
}
