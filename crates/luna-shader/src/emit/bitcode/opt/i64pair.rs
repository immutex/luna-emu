use super::*;

impl Module {
    /// Splits 64-bit equality/inequality comparisons over packed 32-bit pairs
    /// `icmp eq/ne i64 ((zext hi1 << 32) | zext lo1), ((zext hi2 << 32) | zext lo2)`
    /// (including `zext`-only halves, `shl 32`-only halves, carry-free `add`,
    /// and 64-bit constants) into native 32-bit comparisons combined by `and`/`or`:
    /// - `eq`: `(lo1 == lo2) & (hi1 == hi2)`
    /// - `ne`: `(lo1 != lo2) | (hi1 != hi2)`
    ///
    /// Eliminates synthetic 64-bit pair packing (`zext` + `shl 32` + `or` +
    /// `icmp i64`) while leaving true 64-bit arithmetic and relational
    /// comparisons untouched.
    pub(super) fn split_i64_pair_eq(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Half32 {
            Val(V),
            Const(u32),
        }

        let zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, src) if m.int_bits(m.type_of(src)) == Some(32) => Some(src),
                _ => None,
            }
        };
        let shl32_zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Bin(Bin::Shl, base, sh) if m.int_k(sh) == Some((64, 32)) => zext_i32(m, base),
                _ => None,
            }
        };
        let unpack = |m: &Module, v: V| -> Option<(Half32, Half32)> {
            if let Some((64, k)) = m.int_k(v) {
                return Some((Half32::Const(k as u32), Half32::Const((k >> 32) as u32)));
            }
            if let Some(lo) = zext_i32(m, v) {
                return Some((Half32::Val(lo), Half32::Const(0)));
            }
            if let Some(hi) = shl32_zext_i32(m, v) {
                return Some((Half32::Const(0), Half32::Val(hi)));
            }
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Or | Bin::Add, x, y) = m.insts[id as usize].op else {
                return None;
            };
            let match_ordered = |a: V, b: V| -> Option<(Half32, Half32)> {
                if let (Some(lo), Some(hi)) = (zext_i32(m, a), shl32_zext_i32(m, b)) {
                    return Some((Half32::Val(lo), Half32::Val(hi)));
                }
                if let (Some(hi), Some((64, k))) = (shl32_zext_i32(m, a), m.int_k(b))
                    && (k >> 32) == 0
                {
                    return Some((Half32::Const(k as u32), Half32::Val(hi)));
                }
                if let (Some(lo), Some((64, k))) = (zext_i32(m, a), m.int_k(b))
                    && (k & 0xffff_ffff) == 0
                {
                    return Some((Half32::Val(lo), Half32::Const((k >> 32) as u32)));
                }
                None
            };
            match_ordered(x, y).or_else(|| match_ordered(y, x))
        };

        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len());
            for inst_id in body {
                if let Op::Cmp(p @ (pred::EQ | pred::NE), a, b_val) =
                    self.insts[inst_id as usize].op
                    && self.int_bits(self.type_of(a)) == Some(64)
                    && let (Some((lo1, hi1)), Some((lo2, hi2))) =
                        (unpack(self, a), unpack(self, b_val))
                {
                    let to_v = |m: &mut Module, h: Half32| match h {
                        Half32::Val(v) => v,
                        Half32::Const(k) => m.i32(k),
                    };
                    if hi1 == hi2 {
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, l1, l2);
                        new_body.push(inst_id);
                    } else if lo1 == lo2 {
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, h1, h2);
                        new_body.push(inst_id);
                    } else {
                        let i1t = self.insts[inst_id as usize].ty;
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        let cmp_lo_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, l1, l2),
                        });
                        let cmp_hi_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, h1, h2),
                        });
                        let comb = if p == pred::EQ { Bin::And } else { Bin::Or };
                        self.insts[inst_id as usize].op =
                            Op::Bin(comb, V::Inst(cmp_lo_id), V::Inst(cmp_hi_id));
                        new_body.push(cmp_lo_id);
                        new_body.push(cmp_hi_id);
                        new_body.push(inst_id);
                    }
                    changed = true;
                } else {
                    new_body.push(inst_id);
                }
            }
            self.blocks[b].body = new_body;
        }
        changed
    }
}
