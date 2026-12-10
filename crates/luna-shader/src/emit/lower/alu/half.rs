use super::*;

impl<'a> super::Lower<'a> {
    /// Source `k` of a 16-bit float operation in the low 16 bits (the rest
    /// 0): op_sel (or an SDWA word select) picks the high half; inline float
    /// constants are f16 values here.
    pub(crate) fn half_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        self.half_of(inst, k, false)
    }

    /// [`Self::half_src`] of a 16-bit integer operation: an inline float
    /// constant is the f32's bits, as for packed integer operations
    /// (LLVM's `getInlineEncodingV216`), so 1.0 reads 0x0000, or 0x3F80
    /// with op_sel.
    pub(crate) fn half_int_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        self.half_of(inst, k, true)
    }

    pub(super) fn half_of(&mut self, inst: &Inst, k: usize, int: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 => {}
                5 => high = true,
                6 => {}
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        let x = match self.src0 {
            Some(x) if k == 0 => x,
            _ if int => self.operand(inst, &op)?,
            _ => self.f16_operand(inst, &op)?,
        };
        let c = self.cur;
        let x = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// An f16 source as a native `half`, with its abs/neg modifiers.
    pub(crate) fn half_f16_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let raw = self.half_src(inst, k)?;
        let mut h = self.i32_to_half(raw);
        if v.abs >> k & 1 != 0 {
            h = self.unary_f16(6, h);
        }
        if v.neg >> k & 1 != 0 {
            let neg_zero = self.s.m.f16(0x8000);
            h = self.s.m.bin(self.cur, Bin::Sub, neg_zero, h);
        }
        Ok(h)
    }

    /// An f16 source as an f32 (exact), with its abs/neg modifiers.
    pub(crate) fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let h = self.half_src(inst, k)?;
        let f32t = self.s.t.f32;
        let mut f = if host_uses_native_f16() {
            let half = self.i32_to_half(h);
            self.s.m.cast(self.cur, Cast::FpExt, half, f32t)
        } else {
            self.s
                .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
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

    /// Writes a 16-bit result (low bits of `x`) into the destination's low
    /// half, or its high half with op_sel bit 3 (or an SDWA WORD_1 select);
    /// the other half is kept (GFX10).
    pub(crate) fn write_half(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        // SDWA: the word written, the other one kept (preserve) or zero
        // (pad; a sign extension above the high word adds nothing).
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => return Err("an SDWA destination of a 16-bit operation"),
            }
        }
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) if keep => o,
            _ => self.s.m.i32(0),
        };
        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
        let x = self.s.m.bin(c, Bin::And, x, low);
        let r = if high {
            let o = self.s.m.bin(c, Bin::And, old, low);
            let x = self.s.m.bin(c, Bin::Shl, x, k16);
            self.s.m.bin(c, Bin::Or, o, x)
        } else {
            let keep = self.s.m.i32(0xFFFF_0000);
            let o = self.s.m.bin(c, Bin::And, old, keep);
            self.s.m.bin(c, Bin::Or, o, x)
        };
        self.write_placed(inst, Reg::V(reg), r, guard);
        Ok(())
    }
}
