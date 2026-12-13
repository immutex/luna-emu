use super::*;

impl Module {
    /// Whether `f` with `args` is `dx.op.binary.i32` `UMin` (opcode 40),
    /// returning its two operands `(a, b)`.
    pub(super) fn umin_args(&self, f: u32, args: &[V]) -> Option<(V, V)> {
        if args.len() == 3
            && self.int_k(args[0]) == Some((32, 40))
            && self.funcs[f as usize].name == "dx.op.binary.i32"
        {
            Some((args[1], args[2]))
        } else {
            None
        }
    }

    /// Whether `v` is a `Const::Undef`.
    pub(super) fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// If `v` is an `i1` boolean NOT (`xor x, true`), returns `Some(x)`.
    pub(super) fn is_i1_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        if self.int_k(b) == Some((1, 1)) {
            Some(a)
        } else if self.int_k(a) == Some((1, 1)) {
            Some(b)
        } else {
            None
        }
    }

    /// If `v` is a dword read from one of the host's own root SRV tables
    /// (`SLOT_TABLES` or `SLOT_SHIFTS` in `ROOT_CBV_SPACE`, SRV class 0),
    /// returns that table's register slot.
    pub(super) fn host_table_slot(&self, v: V) -> Option<u8> {
        let V::Inst(bc) = v else { return None };
        let Op::Cast(Cast::Bitcast, ext) = self.insts[bc as usize].op else {
            return None;
        };
        let V::Inst(ei) = ext else { return None };
        let Op::Extract(V::Inst(load), 0) = self.insts[ei as usize].op else {
            return None;
        };
        let Op::Call(f, args) = &self.insts[load as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let call = |val: V, want: &str| -> Option<&[V]> {
            let V::Inst(a) = val else { return None };
            let Op::Call(cf, cargs) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*cf as usize].name == want).then_some(&cargs[..])
        };
        let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
        let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
            return None;
        }
        let slot = field(0)?;
        if slot == u64::from(SLOT_SHIFTS) {
            Some(SLOT_SHIFTS)
        } else if slot == u64::from(SLOT_TABLES) {
            Some(SLOT_TABLES)
        } else {
            None
        }
    }

    /// Upper bound on an unsigned 32-bit integer value (`u32::MAX` if unknown).
    pub(super) fn max_u32_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        if self.host_table_slot(v) == Some(SLOT_SHIFTS) {
            return 12;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Or, x, y) => self
                .max_u32_bound(*x, depth - 1)
                .saturating_add(self.max_u32_bound(*y, depth - 1)),
            Op::Bin(Bin::And, x, y) => self
                .max_u32_bound(*x, depth - 1)
                .min(self.max_u32_bound(*y, depth - 1)),
            Op::Bin(Bin::LShr, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    self.max_u32_bound(*x, depth - 1) >> (sh as u32)
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Shl, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    let mx = self.max_u32_bound(*x, depth - 1);
                    if mx <= (u32::MAX >> (sh as u32)) {
                        mx << (sh as u32)
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                }
            }
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(b) if b < 32 => (1u32 << b) - 1,
                _ => u32::MAX,
            },
            Op::Select(cond, t, f) => {
                let is_in_heap_offset = |c: V, arm: V| -> bool {
                    let V::Inst(ci) = c else { return false };
                    let Op::Cmp(pred::NE, lhs, rhs) = self.insts[ci as usize].op else {
                        return false;
                    };
                    let flag = if self.int_k(rhs) == Some((32, 0)) {
                        lhs
                    } else if self.int_k(lhs) == Some((32, 0)) {
                        rhs
                    } else {
                        return false;
                    };
                    let V::Inst(fi) = flag else { return false };
                    let Op::Bin(Bin::LShr, entry, top) = self.insts[fi as usize].op else {
                        return false;
                    };
                    if self.int_k(top) != Some((32, 31))
                        || self.host_table_slot(entry) != Some(SLOT_TABLES)
                    {
                        return false;
                    }
                    let V::Inst(ai) = arm else { return false };
                    matches!(
                        self.insts[ai as usize].op,
                        Op::Bin(Bin::Shl, e2, sh) if e2 == entry && self.int_k(sh) == Some((32, 4))
                    )
                };
                if is_in_heap_offset(*cond, *t) {
                    (CONSTANTS_REACH as u32).max(self.max_u32_bound(*f, depth - 1))
                } else {
                    self.max_u32_bound(*t, depth - 1)
                        .max(self.max_u32_bound(*f, depth - 1))
                }
            }
            Op::Call(f, args)
                if args.len() == 3
                    && self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && matches!(self.int_k(args[0]), Some((32, 39 | 40))) =>
            {
                let a = self.max_u32_bound(args[1], depth - 1);
                let b = self.max_u32_bound(args[2], depth - 1);
                if self.int_k(args[0]) == Some((32, 40)) {
                    a.min(b)
                } else {
                    a.max(b)
                }
            }
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.legacyF32ToF16" => 0xFFFF,
            _ => u32::MAX,
        }
    }

    /// Gives instruction `i` the operation `op` (simpler, of the same value).
    pub(super) fn rewrite(&mut self, i: u32, op: Op, changed: &mut bool) -> Option<V> {
        self.insts[i as usize].op = op;
        *changed = true;
        None
    }

    /// `x` where `v` is `x ^ true`.
    pub(super) fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Xor, x, k) | Op::Bin(Bin::Xor, k, x) if self.int_k(k) == Some((1, 1)) => {
                Some(x)
            }
            _ => None,
        }
    }

    /// A bound the 32-bit integer `v` does not pass (`u32::MAX`: none
    /// known).
    pub(super) fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else {
            return u32::MAX;
        };
        let of = |v: V| self.u32_upper_bound(v, depth);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => of(*a).min(of(*b)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((32, s)) if s < 32 => of(*a) >> s,
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => of(*a).saturating_add(of(*b)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => mask(bits) as u32,
                _ => u32::MAX,
            },
            Op::Select(_, t, f) => match self.mbcnt_excess(v) {
                Some(x) if of(x) < u32::MAX => of(x).saturating_sub(32),
                _ => of(*t).max(of(*f)),
            },
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                // UMax / UMin
                ("dx.op.binary.i32", [op, a, b]) if self.int_k(*op) == Some((32, 39)) => {
                    of(*a).max(of(*b))
                }
                ("dx.op.binary.i32", [op, a, b]) if self.int_k(*op) == Some((32, 40)) => {
                    of(*a).min(of(*b))
                }
                ("dx.op.legacyF32ToF16", _) => 0xFFFF,
                // (The cache keys on a host of 32 lanes, not on other widths.)
                ("dx.op.waveGetLaneIndex", _) if host_max_wave() == 32 => 31,
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// How many of the 32-bit integer `v`'s low bits are known zero.
    pub(super) fn low_zero_bits(&self, v: V) -> u32 {
        let zeros = |k: V| {
            self.int_k(k)
                .map_or(0, |(_, k)| (k as u32).trailing_zeros())
        };
        if self.int_k(v).is_some() {
            return zeros(v);
        }
        let V::Inst(i) = v else { return 0 };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, s) => match self.int_k(s) {
                Some((_, s)) if s < 32 => s as u32,
                _ => 0,
            },
            Op::Bin(Bin::Mul | Bin::And, a, b) => zeros(a).max(zeros(b)),
            _ => 0,
        }
    }

    /// `(x, k)` where `v` is `x + k` or `x - (-k)`, `k` a constant of `bits`
    /// bits.
    pub(super) fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(i) = v else { return None };
        let k = |v: V| self.int_k(v).filter(|k| k.0 == bits).map(|k| k.1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, x, y) => match (k(x), k(y)) {
                (_, Some(k)) => Some((x, k)),
                (Some(k), _) => Some((y, k)),
                _ => None,
            },
            Op::Bin(Bin::Sub, x, y) => Some((x, k(y)?.wrapping_neg())),
            _ => None,
        }
    }

    /// `x` where `v` is `x` at most 32: `UMin(x, 32)` or its select (the
    /// count of a `v_mbcnt` over the low half).
    pub(super) fn mbcnt_clamped(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let k32 = |v: V| self.int_k(v) == Some((32, 32));
        match &self.insts[i as usize].op {
            Op::Select(c, t, f) => {
                let V::Inst(c) = *c else { return None };
                let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
                    return None;
                };
                let clamped = k32(k)
                    && match p {
                        pred::IUGE => k32(*t) && *f == x,
                        pred::IULT => k32(*f) && *t == x,
                        _ => false,
                    };
                clamped.then_some(x)
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                match &args[..] {
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*b) => Some(*a),
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*a) => Some(*b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `x` where `v` is what `x` passes 32 by, 0 below it (the lane a
    /// `v_mbcnt` over the high half counts to).
    pub(super) fn mbcnt_excess(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Select(V::Inst(c), t, f) = self.insts[i as usize].op else {
            return None;
        };
        let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
            return None;
        };
        let less = |v: V| {
            let V::Inst(s) = v else { return false };
            matches!(self.insts[s as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32)))
        };
        let zero = |v: V| self.int_k(v) == Some((32, 0));
        let excess = self.int_k(k) == Some((32, 32))
            && match p {
                pred::IULT => zero(t) && less(f),
                pred::IUGE => zero(f) && less(t),
                _ => false,
            };
        excess.then_some(x)
    }

    /// `s` where `v` is `(1 << s) - 1`.
    pub(super) fn low_mask_of(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::Sub, shl, one) = self.insts[i as usize].op else {
            return None;
        };
        let V::Inst(shl) = shl else { return None };
        let Op::Bin(Bin::Shl, one2, s) = self.insts[shl as usize].op else {
            return None;
        };
        (self.int_k(one) == Some((32, 1)) && self.int_k(one2) == Some((32, 1))).then_some(s)
    }

    /// Whether `s` is `x & 31`.
    pub(super) fn is_m31_of(&self, s: V, x: V) -> bool {
        let V::Inst(s) = s else { return false };
        matches!(self.insts[s as usize].op,
            Op::Bin(Bin::And, a, k) if a == x && self.int_k(k) == Some((32, 31)))
    }

    /// The stronger of [`Self::max_u32_bound`] and [`Self::known_u32_max`]:
    /// both are sound upper bounds, so their minimum is too, and proves
    /// strictly more (the newer analysis knows umin/umax/urem/udiv/mul
    /// overflow and type widths the older one does not).
    pub(super) fn u32_bound(&self, v: V) -> u32 {
        self.max_u32_bound(v, 4).min(self.known_u32_max(v, 12))
    }

    pub fn known_u32_max(&self, v: V, depth: u32) -> u32 {
        let mut visiting = Vec::new();
        self.known_u32_max_inner(v, depth, &mut visiting)
    }

    fn known_u32_max_inner(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if bits <= 32 { k as u32 } else { u32::MAX };
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(idx) = v else {
            return u32::MAX;
        };
        let TypeDef::Int(bits) = self.types[self.insts[idx as usize].ty.0 as usize] else {
            return u32::MAX;
        };
        if bits > 32 {
            return u32::MAX;
        }
        let type_max = if bits < 32 {
            (1u32 << bits) - 1
        } else {
            u32::MAX
        };
        let next = depth - 1;
        let bound = match &self.insts[idx as usize].op {
            Op::Cast(Cast::ZExt, x) => match self.types[self.type_of(*x).0 as usize] {
                TypeDef::Int(b) if b < 32 => {
                    let bits_max = (1u32 << b) - 1;
                    self.known_u32_max_inner(*x, next, visiting).min(bits_max)
                }
                TypeDef::Int(32) => self.known_u32_max_inner(*x, next, visiting),
                _ => type_max,
            },
            Op::Cast(Cast::Trunc, x) => self.known_u32_max_inner(*x, next, visiting),
            Op::Bin(Bin::And, x, y) => self
                .known_u32_max_inner(*x, next, visiting)
                .min(self.known_u32_max_inner(*y, next, visiting)),
            Op::Bin(Bin::LShr, x, y) => match self.int_k(*y) {
                Some((_, s)) if s < u64::from(bits) => {
                    self.known_u32_max_inner(*x, next, visiting).min(type_max) >> (s as u32)
                }
                Some(_) => type_max,
                // Shift by ≥ width is poison unless the shift provably
                // stays below it (masked dynamic shifts prove ≤31/63).
                None if self.known_u32_max_inner(*y, next, visiting) < bits => {
                    self.known_u32_max_inner(*x, next, visiting)
                }
                None => type_max,
            },
            Op::Bin(Bin::Shl, x, y) => match self.int_k(*y) {
                Some((_, s)) if s < u64::from(bits) => {
                    let shifted = u64::from(self.known_u32_max_inner(*x, next, visiting)) << s;
                    if shifted <= u64::from(type_max) {
                        shifted as u32
                    } else {
                        type_max & !((1u32 << (s as u32)) - 1)
                    }
                }
                _ => type_max,
            },
            Op::Bin(Bin::Add, x, y) => {
                let sum = u64::from(self.known_u32_max_inner(*x, next, visiting))
                    + u64::from(self.known_u32_max_inner(*y, next, visiting));
                if sum <= u64::from(type_max) {
                    sum as u32
                } else {
                    type_max
                }
            }
            Op::Bin(Bin::Sub, x, y) => {
                if self.int_k(*y).is_some_and(|(_, k)| k == 0) {
                    self.known_u32_max_inner(*x, next, visiting)
                } else if self.int_k(*y).is_some_and(|(_, k)| k == 1)
                    && let V::Inst(sx) = *x
                    && let Op::Bin(Bin::Shl, one, w) = self.insts[sx as usize].op
                    && self.int_k(one).is_some_and(|(_, k)| k == 1)
                {
                    let mw = self.known_u32_max_inner(w, next, visiting);
                    if mw < bits {
                        (1u32 << mw) - 1
                    } else {
                        type_max
                    }
                } else {
                    type_max
                }
            }
            Op::Bin(Bin::Mul, x, y) => {
                let prod = u64::from(self.known_u32_max_inner(*x, next, visiting))
                    * u64::from(self.known_u32_max_inner(*y, next, visiting));
                if prod <= u64::from(type_max) {
                    prod as u32
                } else {
                    type_max
                }
            }
            Op::Bin(Bin::Or, x, y) => {
                let ma = self.known_u32_max_inner(*x, next, visiting);
                let mb = self.known_u32_max_inner(*y, next, visiting);
                if ma == 0 {
                    mb
                } else if mb == 0 {
                    ma
                } else {
                    u32::MAX >> (ma | mb).leading_zeros()
                }
            }
            Op::Bin(Bin::UDiv, x, y) => match self.int_k(*y) {
                Some((_, d)) if d > 0 && d <= u64::from(type_max) => {
                    self.known_u32_max_inner(*x, next, visiting) / (d as u32)
                }
                _ => type_max,
            },
            Op::Bin(Bin::URem, _, y) => match self.int_k(*y) {
                Some((_, d)) if d > 0 && d <= u64::from(type_max) => (d as u32) - 1,
                _ => type_max,
            },
            Op::Select(cond, x, y) => {
                if let Some((1, k)) = self.int_k(*cond) {
                    if k != 0 {
                        self.known_u32_max_inner(*x, next, visiting)
                    } else {
                        self.known_u32_max_inner(*y, next, visiting)
                    }
                } else if let V::Inst(ci) = *cond
                    && let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op
                    && let Some((cb_bits, k)) = self.int_k(cb)
                    && cb_bits <= 32
                    && matches!(self.types[self.type_of(ca).0 as usize], TypeDef::Int(ab) if ab <= 32)
                    && self.known_u32_max_inner(ca, next, visiting) < k as u32
                {
                    match p {
                        pred::IUGE => self.known_u32_max_inner(*y, next, visiting),
                        pred::IULT => self.known_u32_max_inner(*x, next, visiting),
                        _ => self
                            .known_u32_max_inner(*x, next, visiting)
                            .max(self.known_u32_max_inner(*y, next, visiting)),
                    }
                } else {
                    self.known_u32_max_inner(*x, next, visiting)
                        .max(self.known_u32_max_inner(*y, next, visiting))
                }
            }
            Op::Phi(inc) => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return type_max;
                }
                visiting.push(idx);
                let mut best = 0u32;
                for &(val, _) in inc {
                    best = best.max(self.known_u32_max_inner(val, next, visiting));
                    if best >= type_max {
                        break;
                    }
                }
                visiting.pop();
                best
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // UMin (40): min of both bounds.
                        Some(40) => self
                            .known_u32_max_inner(args[1], next, visiting)
                            .min(self.known_u32_max_inner(args[2], next, visiting)),
                        // UMax (39): max of both bounds.
                        Some(39) => self
                            .known_u32_max_inner(args[1], next, visiting)
                            .max(self.known_u32_max_inner(args[2], next, visiting)),
                        _ => type_max,
                    }
                } else if name == "dx.op.tertiary.i32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(51)
                {
                    // Ubfe (51): unsigned bitfield extract of `width` bits.
                    match self.int_k(args[1]) {
                        Some((_, 0)) => 0,
                        Some((_, w)) if w < 32 => (1u32 << (w as u32)) - 1,
                        _ => type_max,
                    }
                } else if ((name == "dx.op.flattenedThreadIdInGroup.i32"
                    || name == "dx.op.flattenedThreadIdInGroup")
                    && args.first().and_then(|&a| self.int_value(a)) == Some(96))
                    || ((name == "dx.op.threadIdInGroup.i32" || name == "dx.op.threadIdInGroup")
                        && args.first().and_then(|&a| self.int_value(a)) == Some(95))
                {
                    1023
                } else if name == "dx.op.waveGetLaneIndex"
                    && args.first().and_then(|&a| self.int_value(a)) == Some(111)
                {
                    127
                } else if name == "dx.op.unaryBits.i32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(31)
                {
                    // Countbits (31): popcount of a 32-bit integer is in 0..=32.
                    32
                } else {
                    type_max
                }
            }
            _ => type_max,
        };
        bound.min(type_max)
    }

    /// Provable power-of-2 byte alignment of an integer value `v`, capped at 16
    /// (returns one of `1, 2, 4, 8, 16`).
    pub(crate) fn known_align(&self, v: V, depth: u32) -> u32 {
        let mut visiting = Vec::new();
        self.known_align_inner(v, depth, &mut visiting)
    }

    fn known_align_inner(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return if k == 0 {
                16
            } else {
                1u32 << k.trailing_zeros().min(4)
            };
        }
        if depth == 0 {
            return 1;
        }
        let V::Inst(idx) = v else {
            return 1;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::Shl, x, y) => match self.int_k(*y) {
                Some((_, s)) => {
                    let s = (s.min(4)) as u32;
                    let base = self.known_align_inner(*x, next, visiting);
                    (base << s).min(16)
                }
                None => self.known_align_inner(*x, next, visiting),
            },
            Op::Bin(Bin::And, x, y) => self
                .known_align_inner(*x, next, visiting)
                .max(self.known_align_inner(*y, next, visiting)),
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, x, y) => self
                .known_align_inner(*x, next, visiting)
                .min(self.known_align_inner(*y, next, visiting)),
            Op::Bin(Bin::Mul, x, y) => {
                let a = self.known_align_inner(*x, next, visiting);
                let b = self.known_align_inner(*y, next, visiting);
                a.saturating_mul(b).min(16)
            }
            Op::Select(_, x, y) => self
                .known_align_inner(*x, next, visiting)
                .min(self.known_align_inner(*y, next, visiting)),
            Op::Phi(inc) => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return 1;
                }
                visiting.push(idx);
                let mut best = 16u32;
                for &(val, _) in inc {
                    best = best.min(self.known_align_inner(val, next, visiting));
                    if best <= 1 {
                        break;
                    }
                }
                visiting.pop();
                best
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && matches!(self.int_value(args[0]), Some(39 | 40)) =>
            {
                self.known_align_inner(args[1], next, visiting)
                    .min(self.known_align_inner(args[2], next, visiting))
            }
            _ => 1,
        }
    }

    /// Whether `v` is a provably finite, non-zero, normal `f32` value (never 0,
    /// subnormal, Inf, or NaN).
    // Used by the P3c3a fold slice when it lands; until then only tests call it.
    #[allow(dead_code)]
    pub fn is_provably_nonzero_finite_f32(&self, v: V) -> bool {
        if self.is_provably_nonzero_finite_f32_rec(v, 4) {
            return true;
        }
        let mut min_vis = Vec::new();
        if self
            .min_val_f32(v, 6, &mut min_vis)
            .is_some_and(|lo| lo >= 1e-30)
        {
            let mut max_vis = Vec::new();
            if self.max_abs_f32(v, 6, &mut max_vis).is_some() {
                return true;
            }
        }
        false
    }

    #[allow(dead_code)]
    fn is_provably_nonzero_finite_f32_rec(&self, v: V, depth: u32) -> bool {
        if self.float_k(v).is_some_and(|k| k.is_normal()) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(idx) = v else {
            return false;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.is_provably_nonzero_finite_f32_rec(*inner, next);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.is_provably_nonzero_finite_f32_rec(f, next);
                }
                false
            }
            Op::Select(_, x, y) => {
                self.is_provably_nonzero_finite_f32_rec(*x, next)
                    && self.is_provably_nonzero_finite_f32_rec(*y, next)
            }
            Op::Bin(Bin::Sub, a, b)
                if self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float =>
            {
                self.float_k(*a).is_some_and(|k| k == 0.0)
                    && self.is_provably_nonzero_finite_f32_rec(*b, next)
            }
            Op::Call(f, args) => {
                self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(6)
                    && self.is_provably_nonzero_finite_f32_rec(args[1], next)
            }
            _ => false,
        }
    }

    /// Whether `agg` is a `dx.op.sampleCmp.f32` (64) or `dx.op.sampleCmpLevelZero.f32` (65) call.
    fn is_sample_cmp_call(&self, agg: V) -> bool {
        let V::Inst(j) = agg else { return false };
        let Op::Call(f, args) = &self.insts[j as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        (name == "dx.op.sampleCmp.f32" && args.first().and_then(|&a| self.int_value(a)) == Some(64))
            || (name == "dx.op.sampleCmpLevelZero.f32"
                && args.first().and_then(|&a| self.int_value(a)) == Some(65))
    }

    /// Sound finite `f64` lower bound `lo` on `v` (`v >= lo` for all runtime
    /// bit patterns; `v` is provably NEVER `NaN` and NEVER `-Inf`, though `+Inf`
    /// is permitted).
    pub fn min_val_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        const MAX_ARITH_BOUND: f64 = 1e35;
        const ROUND_DOWN: f64 = 1.0 - 1e-6;
        const ROUND_UP: f64 = 1.0 + 1e-6;

        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| f64::from(k));
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        let is_f32 = self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float;
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::UiToFp, _) if is_f32 => Some(0.0),
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.min_val_f32(*inner, next, visiting);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.min_val_f32(f, next, visiting);
                }
                None
            }
            Op::Extract(agg, lane) if is_f32 && *lane < 4 && self.is_sample_cmp_call(*agg) => {
                Some(0.0)
            }
            Op::Select(_, x, y) if is_f32 => {
                let lx = self.min_val_f32(*x, next, visiting)?;
                let ly = self.min_val_f32(*y, next, visiting)?;
                Some(lx.min(ly))
            }
            Op::Phi(inc) if is_f32 => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return None;
                }
                visiting.push(idx);
                let mut best = f64::INFINITY;
                let mut ok = true;
                for &(val, _) in inc {
                    if let Some(lo) = self.min_val_f32(val, next, visiting) {
                        best = best.min(lo);
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                (ok && best.is_finite()).then_some(best)
            }
            Op::Bin(Bin::Add, a, b) if is_f32 => {
                let la = self.min_val_f32(*a, next, visiting)?;
                let lb = self.min_val_f32(*b, next, visiting)?;
                let raw = la + lb;
                let lo = if la >= 0.0 && lb >= 0.0 {
                    (raw * ROUND_DOWN).max(la.max(lb))
                } else if raw >= 0.0 {
                    raw * ROUND_DOWN
                } else {
                    raw * ROUND_UP
                };
                (lo.is_finite() && lo >= -MAX_ARITH_BOUND).then_some(lo)
            }
            Op::Bin(Bin::Sub, a, b) if is_f32 => {
                let la = self.min_val_f32(*a, next, visiting)?;
                let mut max_vis = Vec::new();
                let mb = self.max_abs_f32(*b, next, &mut max_vis)?;
                let raw = la - mb;
                let lo = if raw >= 0.0 {
                    raw * ROUND_DOWN
                } else {
                    raw * ROUND_UP
                };
                (lo.is_finite() && lo >= -MAX_ARITH_BOUND).then_some(lo)
            }
            Op::Bin(Bin::Mul, a, b) if is_f32 => {
                if a == b {
                    let mut max_vis = Vec::new();
                    if self.max_abs_f32(*a, next, &mut max_vis).is_some() {
                        return Some(0.0);
                    }
                }
                let la = self.min_val_f32(*a, next, visiting)?;
                let lb = self.min_val_f32(*b, next, visiting)?;
                if la >= 0.0 && lb >= 0.0 {
                    let both_pos = la >= 1e-30 && lb >= 1e-30;
                    let both_finite = if both_pos {
                        true
                    } else {
                        let mut va = Vec::new();
                        let mut vb = Vec::new();
                        self.max_abs_f32(*a, next, &mut va).is_some()
                            && self.max_abs_f32(*b, next, &mut vb).is_some()
                    };
                    if both_finite {
                        let prod = la * lb;
                        let lo = if prod < 1e-35 { 0.0 } else { prod * ROUND_DOWN };
                        return (lo.is_finite()).then_some(lo);
                    }
                }
                None
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unary.f32" && args.len() == 2 {
                    match self.int_value(args[0]) {
                        // Saturate: always in [0, 1].
                        Some(7) => Some(0.0),
                        // FAbs of finite: always >= 0.
                        Some(6) => {
                            let mut max_vis = Vec::new();
                            self.max_abs_f32(args[1], next, &mut max_vis).map(|_| 0.0)
                        }
                        // Sqrt of non-negative: >= 0 (and >= sqrt(lo) when lo >= 1e-30).
                        Some(24) => {
                            let lo = self.min_val_f32(args[1], next, visiting)?;
                            if lo >= 1e-30 {
                                Some(lo.sqrt() * ROUND_DOWN)
                            } else if lo >= 0.0 {
                                Some(0.0)
                            } else {
                                None
                            }
                        }
                        // Rsqrt of positive: >= 0 (and >= 1/sqrt(ma) when finite).
                        Some(25) => {
                            let lo = self.min_val_f32(args[1], next, visiting)?;
                            if lo >= 1e-30 {
                                let mut max_vis = Vec::new();
                                if let Some(ma) = self.max_abs_f32(args[1], next, &mut max_vis) {
                                    let lb = (1.0 / ma.max(lo).sqrt()) * ROUND_DOWN;
                                    Some(if lb < 1e-35 { 0.0 } else { lb })
                                } else {
                                    Some(0.0)
                                }
                            } else {
                                None
                            }
                        }
                        // Exp (exp2) of non-NaN / finite: >= 0 (or >= 2^lo when bounded below).
                        Some(21) => {
                            if let Some(lo) = self.min_val_f32(args[1], next, visiting) {
                                if lo >= -100.0 {
                                    Some(2.0f64.powf(lo.min(100.0)) * ROUND_DOWN)
                                } else {
                                    Some(0.0)
                                }
                            } else {
                                let mut max_vis = Vec::new();
                                let ma = self.max_abs_f32(args[1], next, &mut max_vis)?;
                                if ma <= 100.0 {
                                    Some(2.0f64.powf(-ma) * ROUND_DOWN)
                                } else {
                                    Some(0.0)
                                }
                            }
                        }
                        // Cos, Sin of finite: always >= -1.0.
                        Some(12 | 13) => {
                            let mut max_vis = Vec::new();
                            self.max_abs_f32(args[1], next, &mut max_vis).map(|_| -1.0)
                        }
                        // Frac of finite: always >= 0.0.
                        Some(22) => {
                            let mut max_vis = Vec::new();
                            self.max_abs_f32(args[1], next, &mut max_vis).map(|_| 0.0)
                        }
                        _ => None,
                    }
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // FMax (35): DXIL maxNum(NaN, y) == y, so if EITHER arg has a sound
                        // lower bound, the result is never NaN and always >= that bound.
                        Some(35) => {
                            let la = self.min_val_f32(args[1], next, visiting);
                            let lb = self.min_val_f32(args[2], next, visiting);
                            match (la, lb) {
                                (Some(a), Some(b)) => Some(a.max(b)),
                                (Some(a), None) => Some(a),
                                (None, Some(b)) => Some(b),
                                (None, None) => None,
                            }
                        }
                        // FMin (36): both args must have sound lower bounds.
                        Some(36) => {
                            let la = self.min_val_f32(args[1], next, visiting)?;
                            let lb = self.min_val_f32(args[2], next, visiting)?;
                            Some(la.min(lb))
                        }
                        _ => None,
                    }
                } else if is_f32 && self.is_sample_cmp_call(v) {
                    Some(0.0)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Sound finite `f64` upper bound `hi` on `v` (`v <= hi` for all runtime
    /// bit patterns; `v` is provably NEVER `NaN` and NEVER `+Inf`, though `-Inf`
    /// is permitted).
    pub fn max_val_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        const MAX_ARITH_BOUND: f64 = 1e35;
        const ROUND_DOWN: f64 = 1.0 - 1e-6;
        const ROUND_UP: f64 = 1.0 + 1e-6;

        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| f64::from(k));
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        let is_f32 = self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float;
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.max_val_f32(*inner, next, visiting);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.max_val_f32(f, next, visiting);
                }
                None
            }
            Op::Extract(agg, lane) if is_f32 && *lane < 4 && self.is_sample_cmp_call(*agg) => {
                Some(1.0)
            }
            Op::Select(_, x, y) if is_f32 => {
                let hx = self.max_val_f32(*x, next, visiting)?;
                let hy = self.max_val_f32(*y, next, visiting)?;
                Some(hx.max(hy))
            }
            Op::Phi(inc) if is_f32 => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return None;
                }
                visiting.push(idx);
                let mut best = f64::NEG_INFINITY;
                let mut ok = true;
                for &(val, _) in inc {
                    if let Some(hi) = self.max_val_f32(val, next, visiting) {
                        best = best.max(hi);
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                (ok && best.is_finite()).then_some(best)
            }
            Op::Bin(Bin::Add, a, b) if is_f32 => {
                let ha = self.max_val_f32(*a, next, visiting)?;
                let hb = self.max_val_f32(*b, next, visiting)?;
                let raw = ha + hb;
                let hi = if raw >= 0.0 {
                    raw * ROUND_UP
                } else {
                    raw * ROUND_DOWN
                };
                (hi.is_finite() && hi <= MAX_ARITH_BOUND).then_some(hi)
            }
            Op::Bin(Bin::Sub, a, b) if is_f32 => {
                if self.float_k(*a).is_some_and(|k| k == 0.0) {
                    let mut min_vis = Vec::new();
                    return self.min_val_f32(*b, next, &mut min_vis).map(|lo| -lo);
                }
                let mut max_vis = Vec::new();
                self.max_abs_f32(v, depth, &mut max_vis)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(7)
                {
                    // Saturate: always <= 1.0.
                    Some(1.0)
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // FMin (36): DXIL minNum(NaN, y) == y, so if EITHER arg has a sound
                        // upper bound, the result is never NaN and always <= that bound.
                        Some(36) => {
                            let ha = self.max_val_f32(args[1], next, visiting);
                            let hb = self.max_val_f32(args[2], next, visiting);
                            match (ha, hb) {
                                (Some(a), Some(b)) => Some(a.min(b)),
                                (Some(a), None) => Some(a),
                                (None, Some(b)) => Some(b),
                                (None, None) => None,
                            }
                        }
                        // FMax (35): both args must have sound upper bounds.
                        Some(35) => {
                            let ha = self.max_val_f32(args[1], next, visiting)?;
                            let hb = self.max_val_f32(args[2], next, visiting)?;
                            Some(ha.max(hb))
                        }
                        _ => None,
                    }
                } else {
                    let mut max_vis = Vec::new();
                    self.max_abs_f32(v, depth, &mut max_vis)
                }
            }
            _ => {
                let mut max_vis = Vec::new();
                self.max_abs_f32(v, depth, &mut max_vis)
            }
        }
    }

    /// Sound `f64` upper bound on `|v|` when `v` is provably a finite `f32`
    /// (never `±Inf` or `NaN`), rejecting cyclic `Phi` nodes via `visiting`.
    pub fn max_abs_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        /// Safety ceiling well below `f32::MAX` (`~3.4e38`) so combined
        /// arithmetic results cannot overflow to `±Inf` under `f32` rounding.
        const MAX_ARITH_BOUND: f64 = 1e35;
        /// Conservative multiplicative slack per `f32` rounding step (`>> 2^-23`).
        const ROUND_SLACK: f64 = 1.0 + 1e-6;

        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| f64::from(k).abs());
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        let is_f32 = self.types[self.insts[idx as usize].ty.0 as usize] == TypeDef::Float;
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::UiToFp, x) if is_f32 => match self.types[self.type_of(*x).0 as usize] {
                TypeDef::Int(b) if b <= 32 => Some(f64::from(self.known_u32_max(*x, 4) as f32)),
                TypeDef::Int(b) if b <= 64 => Some(u64::MAX as f64),
                _ => None,
            },
            Op::Cast(Cast::SiToFp, x) if is_f32 => match self.types[self.type_of(*x).0 as usize] {
                TypeDef::Int(b) if b <= 32 => Some(f64::from(u32::MAX)),
                TypeDef::Int(b) if b <= 64 => Some(u64::MAX as f64),
                _ => None,
            },
            Op::Cast(Cast::Bitcast, inner) => {
                if self.types[self.type_of(*inner).0 as usize] == TypeDef::Float {
                    return self.max_abs_f32(*inner, next, visiting);
                }
                if let V::Inst(j) = *inner
                    && let Op::Cast(Cast::Bitcast, f) = self.insts[j as usize].op
                    && self.types[self.type_of(f).0 as usize] == TypeDef::Float
                {
                    return self.max_abs_f32(f, next, visiting);
                }
                None
            }
            Op::Extract(agg, lane) if is_f32 && *lane < 4 && self.is_sample_cmp_call(*agg) => {
                Some(1.0)
            }
            Op::Select(_, x, y) => {
                let mx = self.max_abs_f32(*x, next, visiting)?;
                let my = self.max_abs_f32(*y, next, visiting)?;
                Some(mx.max(my))
            }
            Op::Bin(op @ (Bin::Add | Bin::Sub), a, b) if is_f32 => {
                if *op == Bin::Sub && self.float_k(*a).is_some_and(|k| k == 0.0) {
                    return self.max_abs_f32(*b, next, visiting);
                }
                let ma = self.max_abs_f32(*a, next, visiting)?;
                let mb = self.max_abs_f32(*b, next, visiting)?;
                let bound = (ma + mb) * ROUND_SLACK;
                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
            }
            Op::Bin(Bin::Mul, a, b) if is_f32 => {
                let ma = self.max_abs_f32(*a, next, visiting)?;
                let mb = self.max_abs_f32(*b, next, visiting)?;
                let bound = (ma * mb) * ROUND_SLACK;
                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
            }
            Op::Bin(Bin::SDiv, num, den) if is_f32 => {
                // LLVM/DXIL FDiv is encoded as Bin::SDiv on Float types.
                let mn = self.max_abs_f32(*num, next, visiting)?;
                let eps = if let Some(k) = self.float_k(*den)
                    && k.is_finite()
                {
                    f64::from(k).abs()
                } else {
                    let mut min_vis = Vec::new();
                    self.min_val_f32(*den, next, &mut min_vis)?
                };
                if eps >= 1e-30 {
                    let bound = (mn / eps) * ROUND_SLACK;
                    (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                } else {
                    None
                }
            }
            Op::Phi(inc) if is_f32 => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return None;
                }
                visiting.push(idx);
                let mut best = 0.0f64;
                let mut ok = true;
                for &(val, _) in inc {
                    if let Some(m) = self.max_abs_f32(val, next, visiting) {
                        best = best.max(m);
                    } else {
                        ok = false;
                        break;
                    }
                }
                visiting.pop();
                ok.then_some(best)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unary.f32" && args.len() == 2 {
                    match self.int_value(args[0]) {
                        // Saturate clamps NaN -> 0 and ±Inf -> [0, 1].
                        Some(7) => Some(1.0),
                        // FAbs preserves magnitude and finiteness.
                        Some(6) => self.max_abs_f32(args[1], next, visiting),
                        // Cos, Sin, Frac: bounded in [-1, 1] / [0, 1] iff input finite.
                        Some(12 | 13 | 22) => {
                            self.max_abs_f32(args[1], next, visiting).map(|_| 1.0)
                        }
                        // Exp (exp2): finite if upper-bounded <= 116 (exp2(-Inf) == 0).
                        Some(21) => {
                            let mut max_vis = Vec::new();
                            let hi = self.max_val_f32(args[1], next, &mut max_vis)?;
                            if hi <= 116.0 {
                                let bound = 2.0f64.powf(hi.max(-150.0)) * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Log (log2): finite iff 0 < eps <= arg <= ma < +Inf.
                        Some(23) => {
                            let ma = self.max_abs_f32(args[1], next, visiting)?;
                            let mut min_vis = Vec::new();
                            let eps = self.min_val_f32(args[1], next, &mut min_vis)?;
                            if eps >= 1e-30 && ma >= eps {
                                let bound = eps.log2().abs().max(ma.log2().abs()) * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Sqrt: finite iff 0 <= arg <= ma < +Inf.
                        Some(24) => {
                            let ma = self.max_abs_f32(args[1], next, visiting)?;
                            let mut min_vis = Vec::new();
                            let lo = self.min_val_f32(args[1], next, &mut min_vis)?;
                            if lo >= 0.0 {
                                let bound = ma.sqrt() * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Rsqrt: finite iff arg >= eps >= 1e-30 (rsqrt(+Inf) == +0.0).
                        Some(25) => {
                            let mut min_vis = Vec::new();
                            let eps = self.min_val_f32(args[1], next, &mut min_vis)?;
                            if eps >= 1e-30 {
                                let bound = (1.0 / eps.sqrt()) * ROUND_SLACK;
                                (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                            } else {
                                None
                            }
                        }
                        // Round_{ne,ni,pi,z}: always finite iff input finite; grows by <= 1.
                        Some(26..=29) => self
                            .max_abs_f32(args[1], next, visiting)
                            .map(|m| (m + 1.0).min(f64::from(f32::MAX))),
                        _ => None,
                    }
                } else if name == "dx.op.binary.f32" && args.len() == 3 {
                    match self.int_value(args[0]) {
                        // FMax: finite if both finite, or one finite and the other has a finite upper bound.
                        Some(35) => {
                            let fa = self.max_abs_f32(args[1], next, visiting);
                            let fb = self.max_abs_f32(args[2], next, visiting);
                            match (fa, fb) {
                                (Some(ma), Some(mb)) => Some(ma.max(mb)),
                                (None, Some(mb)) => self
                                    .fmin_operand_max_abs_f32(args[1], next, visiting)
                                    .or_else(|| {
                                        let mut max_vis = Vec::new();
                                        self.max_val_f32(args[1], next, &mut max_vis).map(f64::abs)
                                    })
                                    .map(|ua| mb.max(ua)),
                                (Some(ma), None) => self
                                    .fmin_operand_max_abs_f32(args[2], next, visiting)
                                    .or_else(|| {
                                        let mut max_vis = Vec::new();
                                        self.max_val_f32(args[2], next, &mut max_vis).map(f64::abs)
                                    })
                                    .map(|ub| ma.max(ub)),
                                (None, None) => None,
                            }
                        }
                        // FMin: finite if both finite, or one finite and the other has a finite lower bound.
                        Some(36) => {
                            let fa = self.max_abs_f32(args[1], next, visiting);
                            let fb = self.max_abs_f32(args[2], next, visiting);
                            match (fa, fb) {
                                (Some(ma), Some(mb)) => Some(ma.max(mb)),
                                (None, Some(mb)) => self
                                    .fmax_operand_max_abs_f32(args[1], next, visiting)
                                    .or_else(|| {
                                        let mut min_vis = Vec::new();
                                        self.min_val_f32(args[1], next, &mut min_vis).map(f64::abs)
                                    })
                                    .map(|la| mb.max(la)),
                                (Some(ma), None) => self
                                    .fmax_operand_max_abs_f32(args[2], next, visiting)
                                    .or_else(|| {
                                        let mut min_vis = Vec::new();
                                        self.min_val_f32(args[2], next, &mut min_vis).map(f64::abs)
                                    })
                                    .map(|lb| ma.max(lb)),
                                (None, None) => None,
                            }
                        }
                        _ => None,
                    }
                } else if name == "dx.op.tertiary.f32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(46)
                {
                    // FMad(a, b, c) = a * b + c.
                    let ma = self.max_abs_f32(args[1], next, visiting)?;
                    let mb = self.max_abs_f32(args[2], next, visiting)?;
                    let mc = self.max_abs_f32(args[3], next, visiting)?;
                    let bound = (ma * mb + mc) * ROUND_SLACK;
                    (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                } else if (name == "dx.op.dot2.f32"
                    && args.len() == 5
                    && self.int_value(args[0]) == Some(54))
                    || (name == "dx.op.dot3.f32"
                        && args.len() == 7
                        && self.int_value(args[0]) == Some(55))
                    || (name == "dx.op.dot4.f32"
                        && args.len() == 9
                        && self.int_value(args[0]) == Some(56))
                {
                    let n = (args.len() - 1) / 2;
                    let mut sum = 0.0f64;
                    for k in 0..n {
                        let ma = self.max_abs_f32(args[1 + k], next, visiting)?;
                        let mb = self.max_abs_f32(args[1 + n + k], next, visiting)?;
                        sum += ma * mb;
                    }
                    let bound = sum * ROUND_SLACK;
                    (bound.is_finite() && bound <= MAX_ARITH_BOUND).then_some(bound)
                } else if is_f32 && self.is_sample_cmp_call(v) {
                    Some(1.0)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn fmax_operand_max_abs_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        if let Op::Call(f, args) = &self.insts[idx as usize].op
            && self.funcs[*f as usize].name == "dx.op.binary.f32"
            && args.len() == 3
            && self.int_value(args[0]) == Some(35)
        {
            return self
                .max_abs_f32(args[1], depth - 1, visiting)
                .or_else(|| self.max_abs_f32(args[2], depth - 1, visiting));
        }
        None
    }

    fn fmin_operand_max_abs_f32(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f64> {
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else {
            return None;
        };
        if let Op::Call(f, args) = &self.insts[idx as usize].op
            && self.funcs[*f as usize].name == "dx.op.binary.f32"
            && args.len() == 3
            && self.int_value(args[0]) == Some(36)
        {
            return self
                .max_abs_f32(args[1], depth - 1, visiting)
                .or_else(|| self.max_abs_f32(args[2], depth - 1, visiting));
        }
        None
    }

    /// Whether `v` (an `f32` value) is provably finite (never `±Inf` or `NaN`).
    // Used by the P3c3a fold slice when it lands; until then only tests call it.
    #[allow(dead_code)]
    pub fn is_provably_finite_f32(&self, v: V, depth: u32) -> bool {
        let mut visiting = Vec::new();
        self.max_abs_f32(v, depth, &mut visiting).is_some()
    }

    /// Whether `v` (an `f32` value) is provably non-negative with positive sign bit
    /// (never `-0.0` or negative).
    #[allow(dead_code)]
    pub fn is_provably_nonneg_f32(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_nan() && k.is_sign_positive();
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(idx) = v else {
            return false;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Select(_, x, y) => {
                self.is_provably_nonneg_f32(*x, next) && self.is_provably_nonneg_f32(*y, next)
            }
            Op::Call(f, args) => {
                self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(6) // FAbs clears sign bit
            }
            _ => false,
        }
    }
}
