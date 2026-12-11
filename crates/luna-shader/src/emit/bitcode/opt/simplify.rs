use super::*;

impl Module {
    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    pub(super) fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::LShr, _, Some(sh)) if sh > 0 && sh < u64::from(bits) => {
                        // Extracting the upper half of a packed pair `lo | (hi << 16)` where
                        // `lo` fits strictly in the lower `sh` bits gives `hi` directly when
                        // `hi` already fits in `bits - sh` bits.
                        let sh32 = sh as u32;
                        let fits_below = |v: V, width: u32| -> bool {
                            let limit = mask(width);
                            if let Some((_, k)) = self.int_k(v) {
                                return k <= limit;
                            }
                            let V::Inst(idx) = v else { return false };
                            match self.insts[idx as usize].op {
                                Op::Cast(Cast::ZExt, inner) => self
                                    .int_bits(self.type_of(inner))
                                    .is_some_and(|w| w <= width),
                                Op::Bin(Bin::And, lhs, rhs) => {
                                    self.int_k(lhs).is_some_and(|(_, k)| k <= limit)
                                        || self.int_k(rhs).is_some_and(|(_, k)| k <= limit)
                                }
                                _ => false,
                            }
                        };
                        if let V::Inst(oi) = a
                            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
                        {
                            let check_pair = |lo: V, hi: V| -> Option<V> {
                                if !fits_below(lo, sh32) {
                                    return None;
                                }
                                let V::Inst(si) = hi else { return None };
                                let Op::Bin(Bin::Shl, val, s) = self.insts[si as usize].op else {
                                    return None;
                                };
                                (self.int_k(s).is_some_and(|(_, k)| k == sh)
                                    && fits_below(val, bits - sh32))
                                .then_some(val)
                            };
                            if let Some(v) = check_pair(x, y).or_else(|| check_pair(y, x)) {
                                return Some(v);
                            }
                        }
                        self.fold_int_bin(i, op, a, b, bits, changed)
                    }
                    _ => self.fold_int_bin(i, op, a, b, bits, changed),
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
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
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                self.fold_int_cmp(i, p, a, b, changed)
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // On a condition's opposite: the operands the other way round.
                let mut inner = false;
                while let Some(x) = self.bool_not(c) {
                    (c, t, f, inner) = (x, f, t, true);
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) && !self.is_undef(c) {
                    // Under `c == true`: `and(c, x) == x` and `or(!c, x) == x`.
                    for _ in 0..8 {
                        let V::Inst(x) = t else { break };
                        let next = match self.insts[x as usize].op {
                            Op::Select(c2, t2, _) if c2 == c => Some(t2),
                            Op::Bin(Bin::And, a, b) if a == c && !self.is_undef(b) => Some(b),
                            Op::Bin(Bin::And, a, b) if b == c && !self.is_undef(a) => Some(a),
                            Op::Bin(Bin::Or, a, b)
                                if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                            {
                                Some(b)
                            }
                            Op::Bin(Bin::Or, a, b)
                                if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                            {
                                Some(a)
                            }
                            _ => None,
                        };
                        match next {
                            Some(n) if n != t => {
                                t = n;
                                inner = true;
                            }
                            _ => break,
                        }
                    }
                    // Under `c == false`: `or(c, x) == x` and `and(!c, x) == x`.
                    for _ in 0..8 {
                        let V::Inst(x) = f else { break };
                        let next = match self.insts[x as usize].op {
                            Op::Select(c2, _, f2) if c2 == c => Some(f2),
                            Op::Bin(Bin::Or, a, b) if a == c && !self.is_undef(b) => Some(b),
                            Op::Bin(Bin::Or, a, b) if b == c && !self.is_undef(a) => Some(a),
                            Op::Bin(Bin::And, a, b)
                                if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                            {
                                Some(b)
                            }
                            Op::Bin(Bin::And, a, b)
                                if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                            {
                                Some(a)
                            }
                            _ => None,
                        };
                        match next {
                            Some(n) if n != f => {
                                f = n;
                                inner = true;
                            }
                            _ => break,
                        }
                    }
                    // Under `c == true`: `c` and `or(c, x)` evaluate to `true`.
                    let t_implied_true = t == c
                        || matches!(
                            t,
                            V::Inst(x) if matches!(
                                self.insts[x as usize].op,
                                Op::Bin(Bin::Or, a, b)
                                    if (a == c && !self.is_undef(b))
                                        || (b == c && !self.is_undef(a))
                            )
                        );
                    if t_implied_true {
                        t = self.bool(true);
                        inner = true;
                    }
                    // Under `c == false`: `c` and `and(c, x)` evaluate to `false`.
                    let f_implied_false = f == c
                        || matches!(
                            f,
                            V::Inst(x) if matches!(
                                self.insts[x as usize].op,
                                Op::Bin(Bin::And, a, b)
                                    if (a == c && !self.is_undef(b))
                                        || (b == c && !self.is_undef(a))
                            )
                        );
                    if f_implied_false {
                        f = self.bool(false);
                        inner = true;
                    }
                    if t == f {
                        return Some(t);
                    }
                    // `select(c, !c, f)` / `select(c, and(!c, x), f)` -> `and(!c, f)`
                    // (zero-alloc: `!c` already exists).
                    let t_not_c = if self.is_i1_not(t) == Some(c) {
                        Some(t)
                    } else if let V::Inst(x) = t
                        && let Op::Bin(Bin::And, a, b) = self.insts[x as usize].op
                    {
                        if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                            Some(a)
                        } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                            Some(b)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(not_c) = t_not_c
                        && !self.is_undef(f)
                    {
                        return self.rewrite(i, Op::Bin(Bin::And, not_c, f), changed);
                    }
                    // `select(c, t, !c)` / `select(c, t, or(!c, x))` -> `or(t, !c)`
                    // (zero-alloc: `!c` already exists).
                    let f_not_c = if self.is_i1_not(f) == Some(c) {
                        Some(f)
                    } else if let V::Inst(x) = f
                        && let Op::Bin(Bin::Or, a, b) = self.insts[x as usize].op
                    {
                        if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                            Some(a)
                        } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                            Some(b)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(not_c) = f_not_c
                        && !self.is_undef(t)
                    {
                        return self.rewrite(i, Op::Bin(Bin::Or, t, not_c), changed);
                    }
                }
                // A bit chosen by a bit: the condition, its opposite, or
                // an `or` or `and` with it (when the other operand cannot be
                // LLVM poison, since `select(false, poison, false)` is `false`
                // while `and(false, poison)` is `poison`).
                if self.int_bits(ty) == Some(1) {
                    let op = match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => Some(Op::Bin(Bin::Xor, c, self.bool(true))),
                        (Some(1), _) if guarded_facts::is_poison_free_value(self, f, 8) => {
                            Some(Op::Bin(Bin::Or, c, f))
                        }
                        (_, Some(0)) if guarded_facts::is_poison_free_value(self, t, 8) => {
                            Some(Op::Bin(Bin::And, c, t))
                        }
                        _ => None,
                    };
                    if let Some(op) = op {
                        return self.rewrite(i, op, changed);
                    }
                }
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && self.float_k(t).is_some_and(|k| k.to_bits() == 0)
                    && let V::Inst(m_id) = f
                    && self.insts[m_id as usize].ty == ty
                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[m_id as usize].op
                {
                    let eq_zero_operand = |m: &Self, v: V| -> Option<V> {
                        let V::Inst(ci) = v else { return None };
                        let Op::Cmp(pred::OEQ, x, y) = m.insts[ci as usize].op else {
                            return None;
                        };
                        if m.float_k(y).is_some_and(|k| k == 0.0) {
                            Some(x)
                        } else if m.float_k(x).is_some_and(|k| k == 0.0) {
                            Some(y)
                        } else {
                            None
                        }
                    };
                    // Each rule below gives the select's own value, the sign of a zero
                    // product included: a finite or nonzero factor alone does not, as
                    // `-3 * 0` is -0 where the select gives +0. (Upstream 236f4d10.)
                    if let Some(z_arg) = eq_zero_operand(self, c)
                        && (z_arg == ma || z_arg == mb)
                    {
                        // Half-finite legacy_mul: `select(fcmp oeq z_arg, 0.0, 0.0, fmul(ma, mb))`.
                        if self.is_provably_nonzero_finite_f32(z_arg) {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                    } else if let V::Inst(oi) = c
                        && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                        && let (Some(z1), Some(z2)) =
                            (eq_zero_operand(self, c1), eq_zero_operand(self, c2))
                        && ((z1 == ma && z2 == mb) || (z1 == mb && z2 == ma))
                    {
                        // Full legacy_mul: `select(or(fcmp oeq a, 0.0, fcmp oeq b, 0.0), 0.0, fmul(a, b))`.
                        let nz_a = self.is_provably_nonzero_finite_f32(ma);
                        let nz_b = self.is_provably_nonzero_finite_f32(mb);
                        if nz_a && nz_b {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                        let (c_ma, c_mb) = if z1 == ma { (c1, c2) } else { (c2, c1) };
                        if nz_a {
                            c = c_mb;
                            inner = true;
                        } else if nz_b {
                            c = c_ma;
                            inner = true;
                        }
                    }
                }
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && let Some(prod) = self.fold_legacy_mul_select(c, t, f)
                {
                    return Some(prod);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let is_i32_f32_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32));
                        if is_i32_f32_pair
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Truncating a packed pair `lo | (hi << k)` (with `k >= to`) or a value
                        // masked with all low `to` bits set preserves only `lo`.
                        if op == Cast::Trunc
                            && let V::Inst(y) = x
                        {
                            let to_mask = mask(to);
                            let inner = match self.insts[y as usize].op {
                                Op::Bin(Bin::And, v, m)
                                    if self
                                        .int_k(m)
                                        .is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::And, m, v)
                                    if self
                                        .int_k(m)
                                        .is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                                    if self.low_zero_bits(b) >= to {
                                        Some(a)
                                    } else if self.low_zero_bits(a) >= to {
                                        Some(b)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(inner) = inner {
                                if let V::Inst(z) = inner
                                    && let Op::Cast(Cast::ZExt | Cast::SExt, src) =
                                        self.insts[z as usize].op
                                    && self.type_of(src) == ty
                                {
                                    return Some(src);
                                }
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, inner);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            // A ballot's words above the host's lanes.
            Op::Extract(V::Inst(r), n) => {
                let Op::Call(f, _) = self.insts[r as usize].op else {
                    return None;
                };
                (n >= 1
                    && self.funcs[f as usize].name == "dx.op.waveActiveBallot"
                    && host_max_wave() == 32)
                    .then(|| self.k(ty, 32, 0))
            }
            Op::Call(..) => {
                if let Some(folded) = self.fold_call(i, changed) {
                    return Some(folded);
                }
                let Op::Call(f, ref args) = self.insts[i as usize].op else {
                    return None;
                };
                if let Some((a, b)) = self.umin_args(f, args) {
                    if self.int_bits(ty) != Some(32) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    let ka = self.int_k(a).map(|k| k.1 as u32);
                    let kb = self.int_k(b).map(|k| k.1 as u32);
                    if let (Some(x), Some(y)) = (ka, kb) {
                        return Some(self.k(ty, 32, u64::from(x.min(y))));
                    }
                    if kb == Some(0) {
                        return Some(b);
                    }
                    if ka == Some(0) {
                        return Some(a);
                    }
                    if let Some(k) = kb
                        && self.known_u32_max(a, 12) <= k
                    {
                        return Some(a);
                    }
                    if let Some(k) = ka
                        && self.known_u32_max(b, 12) <= k
                    {
                        return Some(b);
                    }
                    // UMin(UMin(x, const_a), const_b) -> UMin(x, min(const_a, const_b)).
                    let inner_const = |m: &Self, v: V| -> Option<(V, u32)> {
                        let V::Inst(j) = v else { return None };
                        let Op::Call(jf, jargs) = &m.insts[j as usize].op else {
                            return None;
                        };
                        let (x, y) = m.umin_args(*jf, jargs)?;
                        if let Some((_, c)) = m.int_k(y) {
                            Some((x, c as u32))
                        } else if let Some((_, c)) = m.int_k(x) {
                            Some((y, c as u32))
                        } else {
                            None
                        }
                    };
                    if let Some(k) = kb
                        && let Some((x, kc)) = inner_const(self, a)
                        && k < kc
                    {
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[1] = x;
                        }
                        *changed = true;
                        return None;
                    }
                    if let Some(k) = ka
                        && let Some((x, kc)) = inner_const(self, b)
                        && k < kc
                    {
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[2] = x;
                        }
                        *changed = true;
                        return None;
                    }
                    return None;
                }
                if args.len() != 3 || self.funcs[f as usize].name != "dx.op.binary.i32" {
                    return None;
                }
                let (a0, a1, a2) = (args[0], args[1], args[2]);
                let (_, code) = self.int_k(a0)?;
                let (ka, kb) = (
                    self.int_k(a1).map(|k| k.1 as u32),
                    self.int_k(a2).map(|k| k.1 as u32),
                );
                if a1 == a2 && matches!(code, 37..=40) {
                    return Some(a1);
                }
                let (dyn_v, k) = match (ka, kb) {
                    (Some(k), None) => (a2, k),
                    (None, Some(k)) => (a1, k),
                    _ => return None,
                };
                match (code, k) {
                    (37, k) if k == i32::MIN as u32 => Some(dyn_v),
                    (37, k) if k == i32::MAX as u32 => Some(self.i32(i32::MAX as u32)),
                    (38, k) if k == i32::MAX as u32 => Some(dyn_v),
                    (38, k) if k == i32::MIN as u32 => Some(self.i32(i32::MIN as u32)),
                    (39, 0) => Some(dyn_v),
                    (39, u32::MAX) => Some(self.i32(u32::MAX)),
                    (39, k) if self.u32_bound(dyn_v) <= k => Some(self.i32(k)),
                    (40, 0) => Some(self.i32(0)),
                    (40, u32::MAX) => Some(dyn_v),
                    (40, k) if self.u32_bound(dyn_v) <= k => Some(dyn_v),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (2 -> 2
    /// ops, zero new allocations) when the inner `and`/`or` is in the same block
    /// and `c` dominates it, unlocking `FACTS` `learn(And/Or)` and CSE.
    pub(super) fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef(c)
                    || self.int_k(c).is_some()
                    || self.is_undef(t)
                    || self.is_undef(f)
                {
                    continue;
                }
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                // Pattern 1: `select(c, a, u)` where single-use `u = and(a, b)` ->
                // `u = or(c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 2: `select(c, u, a)` where single-use `u = or(a, b)` ->
                // `u = and(c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        changed
    }
}
