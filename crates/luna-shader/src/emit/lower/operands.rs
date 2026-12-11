use super::*;

impl<'a> Lower<'a> {
    pub(super) fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.s.m.i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| self.s.m.i32(x))
                .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
            Operand::Literal(x) => Ok(self.s.m.i32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// An operand read as f16 data: GFX10 puts an inline f16 constant in
    /// the low half of the operand (upstream PR #637, checked there against
    /// the instruction encodings; the half-and-half reading taken from PR
    /// #458 gave the high half the constant too).
    pub(super) fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => Ok(self.s.m.i32(inline_f16(c))),
            _ => self.operand(inst, op),
        }
    }

    pub(super) fn as_float(&mut self, x: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, x, self.s.t.f32)
    }

    pub(super) fn as_int(&mut self, f: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, f, self.s.t.i32)
    }

    /// The SDWA operand selection of source `k`: a byte or word of the
    /// dword, zero- or sign-extended (none: the whole dword).
    pub(super) fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        let sel = *s.src_sel.get(k)?;
        let sext = s.sext >> k & 1 != 0;
        (sel < 6).then_some((sel, sext))
    }

    /// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
    pub(super) fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8, 8 * sel)
        } else {
            (16, 16 * (sel - 4))
        };
        let left = self.s.m.i32(u32::from(32 - width - at));
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - u32::from(width));
        let op = if sext { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(c, op, t, right)
    }

    /// A float source with its abs/neg modifiers.
    pub(super) fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let selected = Self::sdwa_src(inst, k);
        let mut f = match op {
            _ if selected.is_some() => {
                let (sel, sext) = selected.expect("checked");
                let x = self.operand(inst, &op)?;
                let x = self.select_bits(x, sel, sext);
                self.as_float(x)
            }
            _ if k == 0 && self.src0.is_some() => {
                let x = self.src0.expect("checked");
                self.as_float(x)
            }
            Operand::Vector { reg, .. } | Operand::Scalar { code: reg, .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = if matches!(op, Operand::Vector { .. }) {
                    Reg::V(reg)
                } else {
                    Reg::S(reg)
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                match self.floats.get(&val) {
                    Some(&f) => f,
                    None => {
                        let x = self.i32_of(val)?;
                        self.as_float(x)
                    }
                }
            }
            _ => {
                let x = self.operand(inst, &op)?;
                self.as_float(x)
            }
        };
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    /// Whether [`Self::fsrc`] reads sources `j` and `k` of `inst` as one value: the
    /// same operand with the same selection and modifiers, neither replaced by
    /// another lane's value ([`Self::src0`]).
    pub(super) fn same_fsrc(&self, inst: &Inst, j: usize, k: usize) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        let replaced = |i: usize| i == 0 && self.src0.is_some();
        let modifiers = |i: usize| (v.abs >> i & 1, v.neg >> i & 1);
        v.src.get(j).is_some()
            && v.src.get(j) == v.src.get(k)
            && !replaced(j)
            && !replaced(k)
            && Self::sdwa_src(inst, j) == Self::sdwa_src(inst, k)
            && modifiers(j) == modifiers(k)
    }

    pub(super) fn src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        match self.src0 {
            Some(x) if k == 0 => Ok(x),
            _ => {
                let x = self.operand(inst, &op)?;
                Ok(match Self::sdwa_src(inst, k) {
                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                    None => x,
                })
            }
        }
    }

    pub(super) fn unary(&mut self, op: u32, f: V) -> V {
        self.s.op(
            self.cur,
            "unary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[f],
        )
    }

    pub(super) fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[a, b],
        )
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but -0 orders below +0 (RDNA2 ISA, `v_max_f32`), where
    /// the compare and select DXIL specifies gives either zero.
    pub(super) fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        // NVIDIA native FMax/FMin (ported from longroad 630bdb4 / VIctory-RTX 7ef45ba4).
        if host_float_bits() & 1 != 0 {
            return r;
        }
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.i32(0x7FFF_FFFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.as_float(sign);
        self.s.m.select(c, zeros, signed, r)
    }

    pub(super) fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.s.op(
            self.cur,
            "tertiary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            46,
            &[a, b, c],
        )
    }

    /// Whether a rounding to a whole number ([`RCP_QUANTIZERS`]) reads the reciprocal `inst`
    /// writes after at most [`RCP_QUANT_DEPTH`] float multiplies or adds ([`RCP_CARRIERS`]);
    /// moves, selects and phis count none. Only there is a quotient one ULP off a whole step
    /// off (the title's `ceil(w * rcp(w / 2))`); elsewhere it stays one ULP, which is not worth
    /// [`Self::rcp_rounded`]'s cost in every shader.
    // shortcut: not followed, so left one ULP off where the host is: float compares
    // (`x * rcp(y) >= k` steps as `ceil` does), two carriers or more before the rounding, a
    // clamp (`v_med3_f32`) before it, the reciprocal as `v_mac`/`v_fmac`'s accumulator, and a
    // select with a modifier on either input.
    pub(super) fn rcp_quantized(&self, inst: &Inst) -> bool {
        let p = self.x.p;
        let r = &self.readers;
        let mut best: HashMap<Value, u32> = HashMap::new();
        let mut work: Vec<(Value, u32)> = inst
            .writes
            .iter()
            .filter(|w| matches!(w.0, Reg::V(_)))
            .map(|w| (w.1, 0))
            .collect();
        while let Some((val, depth)) = work.pop() {
            if best.get(&val).is_some_and(|&d| d <= depth) {
                continue;
            }
            best.insert(val, depth);
            for &phi in r.phis.get(&val).into_iter().flatten() {
                work.push((phi, depth));
            }
            for &(b, i) in r.insts.get(&val).into_iter().flatten() {
                let u = &p.blocks[b].insts[i];
                let operands = crate::ir::operand_reads(p, u);
                let regs: Vec<Reg> = u
                    .reads
                    .iter()
                    .filter(|rd| rd.1 == val && operands.contains(&rd.0))
                    .map(|rd| rd.0)
                    .collect();
                if regs.is_empty() {
                    continue;
                }
                if RCP_QUANTIZERS.contains(&u.name()) {
                    return true;
                }
                let next = if is_type_neutral_passthrough(u, &regs) {
                    depth
                } else if RCP_CARRIERS.contains(&u.name()) && depth < RCP_QUANT_DEPTH {
                    depth + 1
                } else {
                    continue;
                };
                for &(wr, w) in &u.writes {
                    if matches!(wr, Reg::V(_) | Reg::S(_)) {
                        work.push((w, next));
                    }
                }
            }
        }
        false
    }

    /// `r`, the host's quotient `1 / a` (within a few ULP), moved to the reciprocal rounded
    /// to nearest. With `a = ma * 2^i` and `r = mr * 2^j` (24-bit mantissas, the hidden bit
    /// set), `ma * mr` is near 2^46 or 2^47, both multiples of 2^32, so its low 32 bits
    /// taken as signed are `d`, the product's distance from that power of two, exactly. One
    /// ULP of `r` moves `d` by `ma`, so `d / ma` (taken as `d` times `r` scaled to `1 / ma`,
    /// powers of two only) estimates how many ULPs `r` is off; `r` steps back by that, rounded,
    /// and one check then takes the last step: `r` is the rounded reciprocal where
    /// `|2d| < ma` (never equal: `1 / a` is not a midpoint). The estimate is within a ULP even
    /// when `r` sits across a power of two from the answer. `a` outside exponents 1..=251
    /// (zero, denormals, infinities, NaN, and those whose reciprocal is near or below the
    /// smallest normal, where the host may flush it) keeps the quotient as it is
    /// ([`rcp_rounded_bits`] is the same on the CPU).
    pub(super) fn rcp_rounded(&mut self, a: V, r: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let ab = self.as_int(a);
        let r0 = self.as_int(r);
        let (frac, hidden) = (k(self, 0x7F_FFFF), k(self, 0x80_0000));
        let (zero, one, k23, k255) = (k(self, 0), k(self, 1), k(self, 23), k(self, 255));
        let ma = self.s.m.bin(c, Bin::And, ab, frac);
        let ma = self.s.m.bin(c, Bin::Or, ma, hidden);
        let e = self.s.m.bin(c, Bin::LShr, ab, k23);
        let e = self.s.m.bin(c, Bin::And, e, k255);
        let e1 = self.s.m.bin(c, Bin::Sub, e, one);
        let top = k(self, RCP_EXP_MAX - 1);
        let normal = self.s.m.cmp(c, pred::IULE, e1, top);
        let mr = self.s.m.bin(c, Bin::And, r0, frac);
        let mr = self.s.m.bin(c, Bin::Or, mr, hidden);
        let d = self.s.m.bin(c, Bin::Mul, ma, mr);
        // `1 / ma` = |r| * 2^(e - 127) * 2^-23; `a`'s exponent bits as a float are 2^(e - 127)
        let (abs, exp) = (k(self, 0x7FFF_FFFF), k(self, 0x7F80_0000));
        let inv = self.s.m.bin(c, Bin::And, r0, abs);
        let inv = self.as_float(inv);
        let scale = self.s.m.bin(c, Bin::And, ab, exp);
        let scale = self.as_float(scale);
        let inv = self.s.m.bin(c, Bin::Mul, inv, scale);
        let ulp = self.s.m.f32(0x3400_0000);
        let inv = self.s.m.bin(c, Bin::Mul, inv, ulp);
        let df = self.s.m.cast(c, Cast::SiToFp, d, self.s.t.f32);
        let off = self.s.m.bin(c, Bin::Mul, df, inv);
        let off = self.unary(26, off);
        let off = self.s.m.cast(c, Cast::FpToSi, off, self.s.t.i32);
        let rb = self.s.m.bin(c, Bin::Sub, r0, off);
        let mr = self.s.m.bin(c, Bin::And, rb, frac);
        let mr = self.s.m.bin(c, Bin::Or, mr, hidden);
        let d = self.s.m.bin(c, Bin::Mul, ma, mr);
        let d2 = self.s.m.bin(c, Bin::Shl, d, one);
        let nma = self.s.m.bin(c, Bin::Sub, zero, ma);
        let high = self.s.m.cmp(c, pred::SGT, d2, ma);
        let down = self.s.m.select(c, high, one, zero);
        let rb = self.s.m.bin(c, Bin::Sub, rb, down);
        let low = self.s.m.cmp(c, pred::SLT, d2, nma);
        let up = self.s.m.select(c, low, one, zero);
        let rb = self.s.m.bin(c, Bin::Add, rb, up);
        let rb = self.s.m.select(c, normal, rb, r0);
        self.as_float(rb)
    }

    /// `f` narrowed to an f16 in the low bits as the console's 16-bit float results are:
    /// rounded as MODE's field for them says at this point ([`round16`]), toward zero
    /// where the program set that (the title does around its 16-bit interpolation), else
    /// to nearest even ([`Self::f16_bits`]). (`f` is an f32 result of halves here;
    /// rounding it again to 16 bits gives the rounding of the exact result, 24 bits being
    /// more than twice 11 and two.)
    // shortcut: rounding toward +-infinity, or a mode not known at this point (paths that
    // set it differently join, or a write of a register), rounds to nearest even; the
    // title has neither.
    pub(super) fn f16_narrow(&mut self, f: V) -> V {
        let rtz = self.mode16 == Some(3);
        self.f16_bits(f, rtz)
    }

    pub(super) fn i32_to_half(&mut self, x: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::NATIVE_LOW_PRECISION;
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let lo = self.s.m.cast(c, Cast::Trunc, x, i16t);
        self.s.m.cast(c, Cast::Bitcast, lo, f16t)
    }

    pub(super) fn half_to_i32(&mut self, h: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::NATIVE_LOW_PRECISION;
        let i16t = self.s.m.int(16);
        let i32t = self.s.t.i32;
        let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, bits, i32t)
    }

    pub(super) fn unary_f16(&mut self, op: u32, h: V) -> V {
        let f16t = self.s.m.half();
        self.s
            .op(self.cur, "unary.f16", Attr::ReadNone, f16t, op, &[h])
    }

    pub(super) fn binary_f16(&mut self, op: u32, a: V, b: V) -> V {
        let f16t = self.s.m.half();
        self.s
            .op(self.cur, "binary.f16", Attr::ReadNone, f16t, op, &[a, b])
    }

    pub(super) fn fmad_f16(&mut self, a: V, b: V, c: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(
            self.cur,
            "tertiary.f16",
            Attr::ReadNone,
            f16t,
            46,
            &[a, b, c],
        )
    }

    /// [`Self::f16_bits`] toward zero by the host's `legacyF32ToF16` ([`f16_rtz_native`]).
    fn f16_bits_rtz_native(&mut self, f: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let r = self
            .s
            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f]);
        // The host's conversion makes every NaN one NaN; the bit path keeps the sign
        // and the top of the payload, quieted (as RDNA2 converts).
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k13, k16) = (k(self, 13), k(self, 16));
        let t = self.s.m.bin(c, Bin::LShr, x, k16);
        let m = k(self, 0x8000);
        let sign = self.s.m.bin(c, Bin::And, t, m);
        let m = k(self, 0x7FFF_FFFF);
        let a = self.s.m.bin(c, Bin::And, x, m);
        let infinity = k(self, 0x7F80_0000);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        let payload = self.s.m.bin(c, Bin::LShr, a, k13);
        let (low10, quiet) = (k(self, 0x3FF), k(self, 0x7E00));
        let payload = self.s.m.bin(c, Bin::And, payload, low10);
        let nan = self.s.m.bin(c, Bin::Or, payload, quiet);
        let nan = self.s.m.bin(c, Bin::Or, nan, sign);
        self.s.m.select(c, is_nan, nan, r)
    }

    /// `f` as an f16 in the low bits, rounded toward zero (`rtz`) on the bits, else to
    /// nearest even (native SM 6.2 `fptrunc` with NaN payload preservation when
    /// [`host_uses_native_f16`], else [`Self::f16_bits_nearest`]): the host's own
    /// conversion rounds as it likes (D3D lets `f32tof16` round toward zero; NVIDIA's,
    /// AMD's and WARP's do). Toward zero, f32 denormals read as zero (they round to a
    /// zero either way); an overflow is the largest half; a NaN keeps the top of its
    /// payload, quieted (as RDNA2 converts).
    pub(super) fn f16_bits(&mut self, f: V, rtz: bool) -> V {
        if rtz && f16_rtz_native() {
            return self.f16_bits_rtz_native(f);
        }
        let c = self.cur;
        // NVIDIA host float fast-path (`LARP_HOST_FLOAT=1`, bit 3):
        // - RTZ (`v_cvt_pkrtz_f16_f32`): hardware `dx.op.legacyF32ToF16` (1 op vs 30).
        // RNE (`!rtz`) stays on the NaN-payload-preserving native `fptrunc` path below.
        if rtz && host_float_bits() & 8 != 0 {
            return self
                .s
                .op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[f]);
        }
        if !rtz && !host_uses_native_f16() {
            return self.f16_bits_nearest(f);
        }
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k13, k16, k31) = (k(self, 13), k(self, 16), k(self, 31));
        let t = self.s.m.bin(c, Bin::LShr, x, k16);
        let m = k(self, 0x8000);
        let sign = self.s.m.bin(c, Bin::And, t, m);
        let m = k(self, 0x7FFF_FFFF);
        let a = self.s.m.bin(c, Bin::And, x, m);
        let infinity = k(self, 0x7F80_0000);
        if !rtz && host_uses_native_f16() {
            self.s.flags |= flags::NATIVE_LOW_PRECISION;
            let f16t = self.s.m.half();
            let h = self.s.m.cast(c, Cast::FpTrunc, f, f16t);
            let r = self.half_to_i32(h);
            // Hardware `fptrunc` canonicalizes NaNs; preserve the sign and top
            // quieted payload bits to match RDNA2 and the software path below.
            let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
            let payload = self.s.m.bin(c, Bin::LShr, a, k13);
            let (low10, quiet) = (k(self, 0x3FF), k(self, 0x7E00));
            let payload = self.s.m.bin(c, Bin::And, payload, low10);
            let nan = self.s.m.bin(c, Bin::Or, payload, quiet);
            let nan = self.s.m.bin(c, Bin::Or, nan, sign);
            return self.s.m.select(c, is_nan, nan, r);
        }
        // Normal halves: the exponent rebased, the mantissa rounded.
        let bias = k(self, 0x3800_0000);
        let rebased = self.s.m.bin(c, Bin::Sub, a, bias);
        let normal = self.s.m.bin(c, Bin::LShr, rebased, k13);
        let (inf, big) = (k(self, 0x7C00), k(self, 0x7BFF));
        let over = self.s.m.cmp(c, pred::IUGE, normal, inf);
        let normal = self.s.m.select(c, over, big, normal);
        let is_inf = self.s.m.cmp(c, pred::EQ, a, infinity);
        let normal = self.s.m.select(c, is_inf, inf, normal);
        // Denormal halves: the mantissa shifted into units of 2^-24.
        let k23 = k(self, 23);
        let e = self.s.m.bin(c, Bin::LShr, a, k23);
        let k126 = k(self, 126);
        let s = self.s.m.bin(c, Bin::Sub, k126, e);
        let far = self.s.m.cmp(c, pred::IUGT, s, k31);
        let s = self.s.m.select(c, far, k31, s);
        let (frac, hidden, zero) = (k(self, 0x7F_FFFF), k(self, 0x80_0000), k(self, 0));
        let mant = self.s.m.bin(c, Bin::And, a, frac);
        let mant = self.s.m.bin(c, Bin::Or, mant, hidden);
        let f32_denormal = self.s.m.cmp(c, pred::EQ, e, zero);
        let mant = self.s.m.select(c, f32_denormal, zero, mant);
        let den = self.s.m.bin(c, Bin::LShr, mant, s);
        let min_normal = k(self, 0x3880_0000);
        let small = self.s.m.cmp(c, pred::IULT, a, min_normal);
        let r = self.s.m.select(c, small, den, normal);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        let payload = self.s.m.bin(c, Bin::LShr, a, k13);
        let (low10, quiet) = (k(self, 0x3FF), k(self, 0x7E00));
        let payload = self.s.m.bin(c, Bin::And, payload, low10);
        let nan = self.s.m.bin(c, Bin::Or, payload, quiet);
        let r = self.s.m.select(c, is_nan, nan, r);
        self.s.m.bin(c, Bin::Or, r, sign)
    }

    /// [`Self::f16_bits`] to nearest even, in half the instructions: `|f|` scaled exactly
    /// (by a power of two) to units of the half's last place in its binade (2^-24 below
    /// 2^-14) and rounded by `round_ne`, under the binade's exponent bits. Not the host's
    /// `fptrunc float to half`, whose rounding is its own (WARP's truncates).
    pub(super) fn f16_bits_nearest(&mut self, f: V) -> V {
        let c = self.cur;
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let m = k(self, 0x7FFF_FFFF);
        let a = self.s.m.bin(c, Bin::And, x, m);
        // The f32's exponent bits, at least 2^-14's.
        let (k23, k113) = (k(self, 23), k(self, 113));
        let e = self.s.m.bin(c, Bin::LShr, a, k23);
        let below = self.s.m.cmp(c, pred::IULT, e, k113);
        let e = self.s.m.select(c, below, k113, e);
        // 2^(10 - exponent): bits (264 - e) << 23.
        let k264 = k(self, 264);
        let scale = self.s.m.bin(c, Bin::Sub, k264, e);
        let scale = self.s.m.bin(c, Bin::Shl, scale, k23);
        let scale = self.as_float(scale);
        let abs = self.as_float(a);
        let units = self.s.m.bin(c, Bin::Mul, abs, scale);
        let units = self.unary(26, units);
        let units = self.s.m.cast(c, Cast::FpToUi, units, self.s.t.i32);
        let k10 = k(self, 10);
        let r = self.s.m.bin(c, Bin::Sub, e, k113);
        let r = self.s.m.bin(c, Bin::Shl, r, k10);
        let r = self.s.m.bin(c, Bin::Add, r, units);
        // From 65520 on, infinity (the units of infinity and NaNs are no number).
        let (big, inf) = (k(self, 0x477F_F000), k(self, 0x7C00));
        let over = self.s.m.cmp(c, pred::IUGE, a, big);
        let r = self.s.m.select(c, over, inf, r);
        let infinity = k(self, 0x7F80_0000);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        let k13 = k(self, 13);
        let payload = self.s.m.bin(c, Bin::LShr, a, k13);
        let (low10, quiet) = (k(self, 0x3FF), k(self, 0x7E00));
        let payload = self.s.m.bin(c, Bin::And, payload, low10);
        let nan = self.s.m.bin(c, Bin::Or, payload, quiet);
        let r = self.s.m.select(c, is_nan, nan, r);
        let k16 = k(self, 16);
        let t = self.s.m.bin(c, Bin::LShr, x, k16);
        let m = k(self, 0x8000);
        let sign = self.s.m.bin(c, Bin::And, t, m);
        self.s.m.bin(c, Bin::Or, r, sign)
    }

    /// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
    /// top bit when `signed`; widths from 32 on take every bit. A signed
    /// field that runs past bit 31 extends from bit 31, as the hardware
    /// does: the shift is arithmetic then.
    pub(super) fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let c = self.cur;
        // Bit-exact constant (off, width) specialization: replaces 14-20 ops with 0-2 ops.
        if let (Some((_, raw_off)), Some((_, raw_w))) = (self.s.m.int_k(off), self.s.m.int_k(width))
        {
            let o = (raw_off as u32) & 31;
            let w = raw_w as u32;
            if w == 0 {
                return self.s.m.i32(0);
            }
            if w >= 32 {
                if o == 0 {
                    return a;
                }
                let sh = self.s.m.i32(o);
                return self
                    .s
                    .m
                    .bin(c, if signed { Bin::AShr } else { Bin::LShr }, a, sh);
            }
            if !signed {
                if o == 0 {
                    let mask = self.s.m.i32((1u32 << w) - 1);
                    return self.s.m.bin(c, Bin::And, a, mask);
                }
                let sh = self.s.m.i32(o);
                let shifted = self.s.m.bin(c, Bin::LShr, a, sh);
                if o + w >= 32 {
                    return shifted;
                }
                let mask = self.s.m.i32((1u32 << w) - 1);
                return self.s.m.bin(c, Bin::And, shifted, mask);
            } else {
                if o + w >= 32 {
                    let sh = self.s.m.i32(o);
                    return self.s.m.bin(c, Bin::AShr, a, sh);
                }
                let shl = self.s.m.i32(32 - (o + w));
                let ashr = self.s.m.i32(32 - w);
                let up = self.s.m.bin(c, Bin::Shl, a, shl);
                return self.s.m.bin(c, Bin::AShr, up, ashr);
            }
        }
        self.bfe_op(a, off, width, signed)
    }

    /// Native 1-op DXIL `Ibfe` (51) / `Ubfe` (52): extracts `width[4:0]` bits
    /// starting at `off[4:0]` from `a`, sign-extended when `signed` (0 when
    /// `width[4:0] == 0`; arithmetic/logical shift by `off[4:0]` when
    /// `width[4:0] + off[4:0] >= 32`). Bit-exact with RDNA2 `v_bfe_u32/i32`.
    pub(super) fn bfe_op(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let op = if signed { 51 } else { 52 };
        self.s.op(
            self.cur,
            "tertiary.i32",
            Attr::ReadNone,
            self.s.t.i32,
            op,
            &[width, off, a],
        )
    }

    /// Truncate (unsigned) or sign-extend (signed) a 24-bit integer operand for `v_mul/mad_*24`.
    pub(super) fn trunc24(&mut self, a: V, signed: bool) -> V {
        if let Some(k) = self.s.m.i32_k(a) {
            let v = if signed {
                (((k << 8) as i32) >> 8) as u32
            } else {
                k & 0x00FF_FFFF
            };
            return self.s.m.i32(v);
        }
        let c = self.cur;
        if signed {
            let sh = self.s.m.i32(8);
            let t = self.s.m.bin(c, Bin::Shl, a, sh);
            self.s.m.bin(c, Bin::AShr, t, sh)
        } else {
            let mask = self.s.m.i32(0x00FF_FFFF);
            self.s.m.bin(c, Bin::And, a, mask)
        }
    }

    /// Fast 0-4 op integer bit tests for constant `v_cmp_class_f32/f16` masks,
    /// bit-exact across all IEEE-754 bit patterns (including sNaN, qNaN, denorms, ±0).
    pub(super) fn cmp_class_const(&mut self, x: V, f16: bool, raw_mask: u32) -> Option<V> {
        let c = self.cur;
        let m = raw_mask & 0x3FF;
        let (sign_bit, abs_mask, inf, min_norm, quiet_bit) = if f16 {
            (0x8000u32, 0x7FFFu32, 0x7C00u32, 0x0400u32, 0x0200u32)
        } else {
            (
                0x8000_0000u32,
                0x7FFF_FFFFu32,
                0x7F80_0000u32,
                0x0080_0000u32,
                0x0040_0000u32,
            )
        };
        let emit_abs = |l: &mut Self| {
            let km = l.s.m.i32(abs_mask);
            l.s.m.bin(c, Bin::And, x, km)
        };
        // Direct fast forms (including the most common inverted predicates without trailing Xor).
        match m {
            0x000 => return Some(self.s.m.bool(false)),
            0x3FF => return Some(self.s.m.bool(true)),
            0x3FC => {
                // !NaN: abs <= inf
                let a = emit_abs(self);
                let ki = self.s.m.i32(inf);
                return Some(self.s.m.cmp(c, pred::IULE, a, ki));
            }
            0x1F8 => {
                // finite (!Inf & !NaN): abs < inf
                let a = emit_abs(self);
                let ki = self.s.m.i32(inf);
                return Some(self.s.m.cmp(c, pred::IULT, a, ki));
            }
            0x1FB => {
                // !Inf: abs != inf
                let a = emit_abs(self);
                let ki = self.s.m.i32(inf);
                return Some(self.s.m.cmp(c, pred::NE, a, ki));
            }
            0x39F => {
                // !±0: abs != 0
                let a = emit_abs(self);
                let kz = self.s.m.i32(0);
                return Some(self.s.m.cmp(c, pred::NE, a, kz));
            }
            _ => {}
        }
        let emit_pos = |l: &mut Self, mask: u32| -> Option<V> {
            let abs = |l: &mut Self| {
                let km = l.s.m.i32(abs_mask);
                l.s.m.bin(c, Bin::And, x, km)
            };
            let range = |l: &mut Self, v: V, lo: u32, len: u32, inclusive: bool| {
                let shifted = if lo == 0 {
                    v
                } else {
                    let klo = l.s.m.i32(lo);
                    l.s.m.bin(c, Bin::Sub, v, klo)
                };
                let klen = l.s.m.i32(len);
                l.s.m.cmp(
                    c,
                    if inclusive { pred::IULE } else { pred::IULT },
                    shifted,
                    klen,
                )
            };
            Some(match mask {
                0x003 => {
                    // NaN: abs > inf
                    let a = abs(l);
                    let ki = l.s.m.i32(inf);
                    l.s.m.cmp(c, pred::IUGT, a, ki)
                }
                0x002 => {
                    // qNaN: abs >= (inf | quiet_bit)
                    let a = abs(l);
                    let kq = l.s.m.i32(inf | quiet_bit);
                    l.s.m.cmp(c, pred::IUGE, a, kq)
                }
                0x001 => {
                    // sNaN: abs in [inf + 1 .. inf + quiet_bit)
                    let a = abs(l);
                    range(l, a, inf + 1, quiet_bit - 1, false)
                }
                0x204 => {
                    // ±Inf: abs == inf
                    let a = abs(l);
                    let ki = l.s.m.i32(inf);
                    l.s.m.cmp(c, pred::EQ, a, ki)
                }
                0x207 => {
                    // Inf | NaN: abs >= inf
                    let a = abs(l);
                    let ki = l.s.m.i32(inf);
                    l.s.m.cmp(c, pred::IUGE, a, ki)
                }
                0x060 => {
                    // ±0: abs == 0
                    let a = abs(l);
                    let kz = l.s.m.i32(0);
                    l.s.m.cmp(c, pred::EQ, a, kz)
                }
                0x040 => {
                    // +0: x == 0
                    let kz = l.s.m.i32(0);
                    l.s.m.cmp(c, pred::EQ, x, kz)
                }
                0x020 => {
                    // -0: x == sign_bit
                    let ks = l.s.m.i32(sign_bit);
                    l.s.m.cmp(c, pred::EQ, x, ks)
                }
                0x200 => {
                    // +Inf: x == inf
                    let ki = l.s.m.i32(inf);
                    l.s.m.cmp(c, pred::EQ, x, ki)
                }
                0x004 => {
                    // -Inf: x == sign_bit | inf
                    let ki = l.s.m.i32(sign_bit | inf);
                    l.s.m.cmp(c, pred::EQ, x, ki)
                }
                0x108 => {
                    // ±Normal: abs in [min_norm .. inf)
                    let a = abs(l);
                    range(l, a, min_norm, inf - min_norm, false)
                }
                0x090 => {
                    // ±Denorm: abs in [1 .. min_norm)
                    let a = abs(l);
                    range(l, a, 1, min_norm - 1, false)
                }
                0x0F0 => {
                    // ±0 | ±Denorm: abs < min_norm
                    let a = abs(l);
                    let km = l.s.m.i32(min_norm);
                    l.s.m.cmp(c, pred::IULT, a, km)
                }
                0x30C => {
                    // ±Normal | ±Inf: abs in [min_norm ..= inf]
                    let a = abs(l);
                    range(l, a, min_norm, inf - min_norm, true)
                }
                0x1C0 => range(l, x, 0, inf, false), // +0 | +Denorm | +Normal
                0x3C0 => range(l, x, 0, inf, true),  // +0 | +Denorm | +Normal | +Inf
                0x180 => range(l, x, 1, inf - 1, false), // +Denorm | +Normal
                0x380 => range(l, x, 1, inf, false), // +Denorm | +Normal | +Inf
                0x100 => range(l, x, min_norm, inf - min_norm, false), // +Normal
                0x080 => range(l, x, 1, min_norm - 1, false), // +Denorm
                0x0C0 => range(l, x, 0, min_norm, false), // +0 | +Denorm
                0x038 => range(l, x, sign_bit, inf, false), // -0 | -Denorm | -Normal
                0x03C => range(l, x, sign_bit, inf, true), // -0 | -Denorm | -Normal | -Inf
                0x018 => range(l, x, sign_bit + 1, inf - 1, false), // -Denorm | -Normal
                0x01C => range(l, x, sign_bit + 1, inf, false), // -Denorm | -Normal | -Inf
                0x008 => range(l, x, sign_bit | min_norm, inf - min_norm, false), // -Normal
                0x010 => range(l, x, sign_bit + 1, min_norm - 1, false), // -Denorm
                0x030 => range(l, x, sign_bit, min_norm, false), // -0 | -Denorm
                _ => return None,
            })
        };
        if let Some(r) = emit_pos(self, m) {
            return Some(r);
        }
        if let Some(inv) = emit_pos(self, 0x3FF ^ m) {
            let yes = self.s.m.bool(true);
            return Some(self.s.m.bin(c, Bin::Xor, inv, yes));
        }
        None
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    pub(super) fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    pub(super) fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        // Native clamp for med3(x, lo_const, hi_const) (ported from longroad 630bdb4 / Darner).
        if host_float_bits() & 4 != 0 {
            let k = [a, b, third].map(|x| self.s.m.float_k(x));
            let ordered = match k {
                [None, Some(x), Some(y)] => Some((a, b, third, x, y)),
                [Some(x), None, Some(y)] => Some((b, a, third, x, y)),
                [Some(x), Some(y), None] => Some((third, a, b, x, y)),
                _ => None,
            };
            if let Some((v, k1, k2, x, y)) = ordered
                && !x.is_nan()
                && !y.is_nan()
            {
                let (lo, hi) = if x.total_cmp(&y).is_le() {
                    (k1, k2)
                } else {
                    (k2, k1)
                };
                let raised = self.binary(35, v, lo);
                return self.binary(36, raised, hi);
            }
        }
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        let least = self.binary(36, lo, third);
        let nan_a = self.is_nan_f32(a);
        let nan_b = self.is_nan_f32(b);
        let nan_3 = self.is_nan_f32(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        self.s.m.select(c, nan, least, median)
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    pub(super) fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let c = self.cur;
        let r = self.unary(22, a);
        let limit = self.s.m.f32(threshold.to_bits());
        let k = self.s.m.f32(below_one.to_bits());
        let over = self.s.m.cmp(c, pred::OGE, r, limit);
        self.s.m.select(c, over, k, r)
    }

    /// Sine, or cosine, of an angle in turns, as the hardware takes it. The
    /// whole turns are taken off first (`x - round_even(x)`, exact, within
    /// half a turn), so a large angle keeps its fraction; scaling to radians
    /// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
    /// The sine of a half turn and the cosine of a quarter turn are exactly
    /// +0 on the hardware, where the host's function of the rounded angle
    /// gives about 1e-7. Infinities and NaN give NaN.
    /// shortcut: below 2^-12 turns the hardware scales by a slightly
    /// different constant than 2π (a last-place difference).
    pub(super) fn trig_turns(&mut self, x: V, cosine: bool) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let whole = self.unary(26, x);
        let part = self.s.m.bin(c, Bin::Sub, x, whole);
        let is_zero = self.s.m.cmp(c, pred::OEQ, x, zero);
        let part = self.s.m.select(c, is_zero, x, part);
        let k = self.s.m.f32(TWO_PI.to_bits());
        let angle = self.s.m.bin(c, Bin::Mul, part, k);
        let r = self.unary(if cosine { 12 } else { 13 }, angle);
        let at = if cosine { 0.25f32 } else { 0.5 };
        let at = self.s.m.f32(at.to_bits());
        let size = self.unary(6, part);
        let exact = self.s.m.cmp(c, pred::OEQ, size, at);
        self.s.m.select(c, exact, zero, r)
    }

    /// The high dword of a 32 × 32-bit product.
    pub(super) fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// `0 × anything = 0`, as in D3D9: the product of sources 0 and 1 of `inst`, `a`
    /// and `b` as [`Self::fsrc`] reads them.
    ///
    /// A source multiplied by itself is the plain product, which gives the same bits for
    /// every value: the legacy rule gives +0 where `x == 0` holds (±0, and a denormal
    /// where the host's compare flushes it), and there `x × x` is +0 too (a denormal's
    /// square is below half the least denormal, so +0 to nearest whether the host
    /// flushes or not); everywhere else the legacy product is the plain one.
    pub(super) fn legacy_mul(&mut self, inst: &Inst, a: V, b: V) -> V {
        let c = self.cur;
        if self.same_fsrc(inst, 0, 1) {
            return self.s.m.bin(c, Bin::Mul, a, a);
        }
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let zero = self.s.m.f32(0);
        // NVIDIA host float fast-path (ported from longroad 630bdb4 / VIctory-RTX 7ef45ba4):
        // check only the non-constant factor when one factor is a finite non-zero constant;
        // for two dynamic operands fall through to the 2-compare baseline instead of emitting
        // FAbs + FAbs + FMin + OEQ (which bloats DXIL without helping).
        if host_float_bits() & 2 != 0 {
            let nonzero_normal = |x: V| self.s.m.float_k(x).is_some_and(|k| k.is_normal());
            let asked = if nonzero_normal(a) {
                Some(b)
            } else if nonzero_normal(b) {
                Some(a)
            } else {
                None
            };
            if let Some(asked) = asked {
                let z = self.s.m.cmp(c, pred::OEQ, asked, zero);
                return self.s.m.select(c, z, zero, m);
            }
        }
        let az = self.s.m.cmp(c, pred::OEQ, a, zero);
        let bz = self.s.m.cmp(c, pred::OEQ, b, zero);
        let z = self.s.m.bin(c, Bin::Or, az, bz);
        self.s.m.select(c, z, zero, m)
    }

    // ---- lane booleans ----

    /// The code of lane boolean `b` in DXIL block `at`: compares the exact number of
    /// uncached BDD nodes in `st.bools` vs [`Reordered`] for block `at`, choosing the
    /// smaller DAG (preferring [`Reordered`] on ties) so exponential reversal blowups
    /// never bloat emitted DXIL. `self.bools` stays strictly per-block `(at, reordered, b)`.
    pub(super) fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        let st = self.x.st;
        let orig_ops = st
            .bools
            .uncached_ops(b, usize::MAX, |n| self.bools.contains_key(&(at, false, n)));
        if orig_ops == 0 {
            return self.lowered(b, false, at);
        }
        if let Some(r) = self.reordered.import(&st.bools, b) {
            let reordered_ops = self
                .reordered
                .uncached_ops(r, orig_ops.saturating_add(1), |n| {
                    self.bools.contains_key(&(at, true, n))
                });
            if reordered_ops <= orig_ops {
                return self.lowered(r, true, at);
            }
        }
        self.lowered(b, false, at)
    }
}
