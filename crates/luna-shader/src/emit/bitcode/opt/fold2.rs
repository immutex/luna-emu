use super::*;

impl Module {
    /// [`FOLD`] of an integer operation `i` (`op` of `a` and `b`, of `bits`
    /// bits, not both constants) beyond [`Module::simplify`]'s identities.
    pub(super) fn fold_int_bin(
        &mut self,
        i: u32,
        op: Bin,
        a: V,
        b: V,
        bits: u32,
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
        match (op, ka, kb) {
            (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
            (Bin::And | Bin::Or, _, _)
                if bits == 1 && (self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a)) =>
            {
                Some(self.bool(op == Bin::Or))
            }
            // Constants added in a row: one sum.
            (Bin::Add | Bin::Sub, _, Some(k)) | (Bin::Add, Some(k), _) => {
                let (x, k) = match (op, kb) {
                    (Bin::Sub, _) => (a, k.wrapping_neg()),
                    (_, Some(_)) => (a, k),
                    _ => (b, k),
                };
                let (y, inner) = self.split_add_sub_k(bits, x)?;
                let net = inner.wrapping_add(k) & mask(bits);
                if net == 0 {
                    return Some(y);
                }
                let net = self.k(ty, bits, net);
                self.rewrite(i, Op::Bin(Bin::Add, y, net), changed)
            }
            // Unsigned division by a power of two: a shift, a mask.
            (Bin::UDiv, _, Some(k)) if k.is_power_of_two() => {
                let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                self.rewrite(i, Op::Bin(Bin::LShr, a, s), changed)
            }
            (Bin::URem, _, Some(k)) if k.is_power_of_two() => {
                let m = self.k(ty, bits, k - 1);
                self.rewrite(i, Op::Bin(Bin::And, a, m), changed)
            }
            (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                let (x, m_v) = if kb.is_some() { (a, b) } else { (b, a) };
                self.fold_and_mask(i, x, m_v, m as u32, changed)
            }
            // `x ^ k ^ k2` reassociates to `x ^ (k ^ k2)` (or `x`).
            (Bin::Xor, _, _) => {
                let all = mask(bits);
                let (other, k_outer) = match (ka, kb) {
                    (None, Some(k)) => (a, k),
                    (Some(k), None) => (b, k),
                    _ => return None,
                };
                if let V::Inst(j) = other
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                {
                    let inner = match (self.int_k(x), self.int_k(y)) {
                        (None, Some((_, k_inner))) => Some((x, k_inner)),
                        (Some((_, k_inner)), None) => Some((y, k_inner)),
                        _ => None,
                    };
                    if let Some((base, k_inner)) = inner {
                        let combined = (k_outer ^ k_inner) & all;
                        if combined == 0 {
                            return Some(base);
                        }
                        let kc = self.k(ty, bits, combined);
                        return self.rewrite(i, Op::Bin(Bin::Xor, base, kc), changed);
                    }
                }
                None
            }
            // Absorption: `a & (a & b) == a & b`, `a & (a | b) == a`, `a & !a == 0`.
            (Bin::And, _, _) => {
                let all = mask(bits);
                let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                    matches!(
                        inner,
                        V::Inst(j) if matches!(
                            m.insts[j as usize].op,
                            Op::Bin(Bin::And, x, y) if x == needle || y == needle
                        )
                    )
                };
                if is_and_with(self, b, a) {
                    return Some(b);
                }
                if is_and_with(self, a, b) {
                    return Some(a);
                }
                let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                    !m.is_undef(needle)
                        && matches!(
                            inner,
                            V::Inst(j) if matches!(
                                m.insts[j as usize].op,
                                Op::Bin(Bin::Or, x, y)
                                    if (x == needle && !m.is_undef(y))
                                        || (y == needle && !m.is_undef(x))
                            )
                        )
                };
                if is_or_with(self, b, a) {
                    return Some(a);
                }
                if is_or_with(self, a, b) {
                    return Some(b);
                }
                let is_not_of = |m: &Self, v: V, target: V| -> bool {
                    if m.is_undef(target) {
                        return false;
                    }
                    let V::Inst(j) = v else { return false };
                    let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                        return false;
                    };
                    (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                        || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                };
                if is_not_of(self, b, a) || is_not_of(self, a, b) {
                    return Some(self.k(ty, bits, 0));
                }
                None
            }
            // Absorption: `a | (a | b) == a | b`, `a | (a & b) == a`, `a | !a == all`.
            (Bin::Or, _, _) => {
                let all = mask(bits);
                let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                    matches!(
                        inner,
                        V::Inst(j) if matches!(
                            m.insts[j as usize].op,
                            Op::Bin(Bin::Or, x, y) if x == needle || y == needle
                        )
                    )
                };
                if is_or_with(self, b, a) {
                    return Some(b);
                }
                if is_or_with(self, a, b) {
                    return Some(a);
                }
                let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                    !m.is_undef(needle)
                        && matches!(
                            inner,
                            V::Inst(j) if matches!(
                                m.insts[j as usize].op,
                                Op::Bin(Bin::And, x, y)
                                    if (x == needle && !m.is_undef(y))
                                        || (y == needle && !m.is_undef(x))
                            )
                        )
                };
                if is_and_with(self, b, a) {
                    return Some(a);
                }
                if is_and_with(self, a, b) {
                    return Some(b);
                }
                let is_not_of = |m: &Self, v: V, target: V| -> bool {
                    if m.is_undef(target) {
                        return false;
                    }
                    let V::Inst(j) = v else { return false };
                    let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                        return false;
                    };
                    (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                        || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                };
                if is_not_of(self, b, a) || is_not_of(self, a, b) {
                    return Some(self.k(ty, bits, all));
                }
                None
            }
            // A shift right over a packed pair drops the low-only half, and a shift
            // back that drops no bit the shift there kept cancels cleanly.
            (Bin::LShr, _, Some(s)) if bits == 32 && s > 0 && s < 32 => {
                let V::Inst(l) = a else { return None };
                match self.insts[l as usize].op {
                    Op::Bin(Bin::Or | Bin::Xor, x, y) => {
                        let lo_cap = (1u32 << s) - 1;
                        if self.u32_upper_bound(x, 4) <= lo_cap {
                            return self.rewrite(i, Op::Bin(Bin::LShr, y, b), changed);
                        }
                        if self.u32_upper_bound(y, 4) <= lo_cap {
                            return self.rewrite(i, Op::Bin(Bin::LShr, x, b), changed);
                        }
                        None
                    }
                    Op::Bin(Bin::Shl, x, s1) => {
                        let Some((32, s1)) = self.int_k(s1) else {
                            return None;
                        };
                        if s1 == 0 || s1 > s || self.u32_upper_bound(x, 4) > u32::MAX >> s1 {
                            return None;
                        }
                        if s1 == s {
                            return Some(x);
                        }
                        let s = self.k(ty, 32, s - s1);
                        self.rewrite(i, Op::Bin(Bin::LShr, x, s), changed)
                    }
                    _ => None,
                }
            }
            (Bin::Add, None, None) => {
                // The counts of a `v_mbcnt` over both halves: the lane.
                for (lo, hi) in [(a, b), (b, a)] {
                    if let (Some(x), Some(y)) = (self.mbcnt_clamped(lo), self.mbcnt_excess(hi))
                        && x == y
                    {
                        return Some(x);
                    }
                }
                // countbits(c ? 0 : x) + countbits(c ? x : 0): countbits(x).
                let count_of_select = |v: V| -> Option<(u32, V, V, V, bool)> {
                    let V::Inst(n) = v else { return None };
                    let Op::Call(f, args) = &self.insts[n as usize].op else {
                        return None;
                    };
                    let &[op, V::Inst(s)] = &args[..] else {
                        return None;
                    };
                    if self.funcs[*f as usize].name != "dx.op.unaryBits.i32"
                        || self.int_k(op) != Some((32, 31))
                    {
                        return None;
                    }
                    let Op::Select(c, t, e) = self.insts[s as usize].op else {
                        return None;
                    };
                    if self.int_k(t) == Some((32, 0)) {
                        Some((*f, op, c, e, false))
                    } else if self.int_k(e) == Some((32, 0)) {
                        Some((*f, op, c, t, true))
                    } else {
                        None
                    }
                };
                let (Some((f, op, c, x, on)), Some((_, _, c2, x2, on2))) =
                    (count_of_select(a), count_of_select(b))
                else {
                    return None;
                };
                if c != c2 || x != x2 || on == on2 {
                    return None;
                }
                self.rewrite(i, Op::Call(f, vec![op, x]), changed)
            }
            _ => None,
        }
    }

    /// [`FOLD`] of `i`, `x & m` with the constant `m_v` (`m`, neither 0 nor
    /// all ones).
    pub(super) fn fold_and_mask(
        &mut self,
        i: u32,
        x: V,
        m_v: V,
        m: u32,
        changed: &mut bool,
    ) -> Option<V> {
        // ((y << s) >> s) & m, with no bit of m above 32 - s: y & m.
        if let V::Inst(l) = x
            && let Op::Bin(Bin::LShr, shl, s) = self.insts[l as usize].op
            && let Some((32, s)) = self.int_k(s)
            && (1..32).contains(&s)
            && let V::Inst(shl) = shl
            && let Op::Bin(Bin::Shl, y, s2) = self.insts[shl as usize].op
            && self.int_k(s2) == Some((32, s))
            && m >> (32 - s) == 0
        {
            return self.rewrite(i, Op::Bin(Bin::And, y, m_v), changed);
        }
        // The low bits alone, of a value with no other.
        if !m.wrapping_add(1).is_power_of_two() {
            return None;
        }
        if self.u32_upper_bound(x, 4) <= m {
            return Some(x);
        }
        // Of a sum / bitwise-or / bitwise-xor with a term whose low bits are zero: the other term's.
        let V::Inst(s) = x else { return None };
        let Op::Bin(Bin::Add | Bin::Or | Bin::Xor, y, z) = self.insts[s as usize].op else {
            return None;
        };
        let low = (m + 1).trailing_zeros();
        let rest = if self.low_zero_bits(y) >= low {
            z
        } else if self.low_zero_bits(z) >= low {
            y
        } else {
            return None;
        };
        if self.u32_upper_bound(rest, 4) <= m {
            return Some(rest);
        }
        self.rewrite(i, Op::Bin(Bin::And, rest, m_v), changed)
    }

    /// [`FOLD`] of the integer comparison `i` (`p` of `a` and `b`) beyond
    /// [`Module::simplify`]'s.
    pub(super) fn fold_int_cmp(
        &mut self,
        i: u32,
        p: u8,
        a: V,
        b: V,
        changed: &mut bool,
    ) -> Option<V> {
        // Of a value below the constant it is compared with.
        if let Some((32, k)) = self.int_k(b)
            && self.u32_upper_bound(a, 4) < k as u32
        {
            match p {
                pred::IULT | pred::IULE | pred::NE => return Some(self.bool(true)),
                pred::IUGE | pred::IUGT | pred::EQ => return Some(self.bool(false)),
                _ => {}
            }
        }
        if !matches!(p, pred::EQ | pred::NE) {
            return None;
        }
        for (x, k_v) in [(a, b), (b, a)] {
            let (Some((_, k)), V::Inst(xi)) = (self.int_k(k_v), x) else {
                continue;
            };
            // countbits(y) and UMin(y, nonzero) are zero where y is.
            if k == 0
                && let Op::Call(f, args) = &self.insts[xi as usize].op
            {
                let name = self.funcs[*f as usize].name.as_str();
                let nonzero = |v: V| self.int_k(v).is_some_and(|k| k.1 != 0);
                let y = match (name, &args[..]) {
                    ("dx.op.unaryBits.i32", &[op, y]) if self.int_k(op) == Some((32, 31)) => {
                        Some(y)
                    }
                    ("dx.op.binary.i32", &[op, y, n]) if self.int_k(op) == Some((32, 40)) => {
                        if nonzero(n) {
                            Some(y)
                        } else {
                            nonzero(y).then_some(n)
                        }
                    }
                    _ => None,
                };
                if let Some(y) = y {
                    return self.rewrite(i, Op::Cmp(p, y, k_v), changed);
                }
            }
            // A select of two constants compared with a constant: its
            // condition, the opposite, or a constant.
            if let Op::Select(c, t, f) = self.insts[xi as usize].op
                && let (Some((_, kt)), Some((_, kf))) = (self.int_k(t), self.int_k(f))
                && self.int_bits(self.type_of(c)) == Some(1)
            {
                let eq = p == pred::EQ;
                return match (k == kt, k == kf) {
                    (true, false) | (false, true) if eq == (k == kt) => Some(c),
                    (true, false) | (false, true) => {
                        let yes = self.bool(true);
                        self.rewrite(i, Op::Bin(Bin::Xor, c, yes), changed)
                    }
                    (false, false) => Some(self.bool(!eq)),
                    (true, true) => None,
                };
            }
        }
        None
    }

    /// [`FOLD`] of the call `i`: `dx.op` integer arithmetic on constants,
    /// and bit counts of masks.
    pub(super) fn fold_call(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let k = |v: V| self.int_k(v).filter(|k| k.0 == 32).map(|k| k.1 as u32);
        let r = match (name, &args[..]) {
            // Countbits, FirstbitLo (-1 for none), Bfrev.
            ("dx.op.unaryBits.i32", &[op, x]) => match (k(op), k(x)) {
                (Some(31), Some(x)) => Some(x.count_ones()),
                (Some(32), Some(0)) => Some(u32::MAX),
                (Some(32), Some(x)) => Some(x.trailing_zeros()),
                (Some(31), None) => return self.fold_count_of_mask(i, x, changed),
                _ => None,
            },
            ("dx.op.unary.i32", &[op, x]) if k(op) == Some(30) => k(x).map(u32::reverse_bits),
            // IMax, IMin, UMax, UMin.
            ("dx.op.binary.i32", &[op, a, b]) => match (k(op), k(a), k(b)) {
                (Some(37), Some(a), Some(b)) => Some((a as i32).max(b as i32) as u32),
                (Some(38), Some(a), Some(b)) => Some((a as i32).min(b as i32) as u32),
                (Some(39), Some(a), Some(b)) => Some(a.max(b)),
                (Some(40), Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            },
            _ => None,
        };
        r.map(|r| self.k(ty, 32, u64::from(r)))
    }

    /// [`FOLD`] of `i`, countbits(`x`): of `(1 << s) - 1` with `s` below
    /// 32, `s`; of such a mask that is all ones from `s` = 32 on, `s`
    /// clamped to 32 (`v_mbcnt`).
    pub(super) fn fold_count_of_mask(&mut self, i: u32, x: V, changed: &mut bool) -> Option<V> {
        if let Some(s) = self.low_mask_of(x) {
            let below_32 = match s {
                V::Inst(m) => matches!(self.insts[m as usize].op,
                    Op::Bin(Bin::And, _, k) if self.int_k(k) == Some((32, 31))),
                _ => false,
            };
            return (below_32 || self.u32_upper_bound(s, 4) < 32).then_some(s);
        }
        let V::Inst(sel) = x else { return None };
        let Op::Select(c, t, f) = self.insts[sel as usize].op else {
            return None;
        };
        let V::Inst(cmp) = c else { return None };
        let Op::Cmp(p, s, k32) = self.insts[cmp as usize].op else {
            return None;
        };
        if self.int_k(k32) != Some((32, 32)) {
            return None;
        }
        let ones = |v: V| self.int_k(v) == Some((32, 0xffff_ffff));
        let mask_of_s = |v: V| {
            self.low_mask_of(v)
                .is_some_and(|m| m == s || self.is_m31_of(m, s))
        };
        let op = match p {
            pred::IUGE if ones(t) && mask_of_s(f) => Op::Select(c, k32, s),
            pred::IULT if ones(f) && mask_of_s(t) => Op::Select(c, s, k32),
            _ => return None,
        };
        self.rewrite(i, op, changed)
    }

    /// Whether a `dx.op.*` name and arguments represent a pure value-only math
    /// intrinsic safe to execute speculatively (never accesses descriptors,
    /// resources, inputs, memory, or neighbor quad lanes, and never traps on
    /// any bit pattern).
    pub(super) fn is_speculatable_pure_call(&self, name: &str, args: &[V]) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        if base == "unary" {
            // Allow only pure per-lane math opcodes (6..=30); screen
            // derivatives (`DerivCoarseX/Y` = 83..=84, `DerivFineX/Y` = 85..=86)
            // read neighbor quad lanes and must not unwrap guarded operands.
            let Some(&V::Const(c)) = args.first() else {
                return false;
            };
            return matches!(
                self.consts.get(c as usize),
                Some((_, Const::Int(op))) if (6..=30).contains(op)
            );
        }
        matches!(
            base,
            "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }
}
