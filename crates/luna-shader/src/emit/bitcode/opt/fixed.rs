use super::*;

impl Module {
    /// What kind of instruction `i` is for merging.
    pub(crate) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer), by the store-name vec `is_store` ([`FuncFacts::store`]).
    /// The boolean is recomputed per call: which stores stand can change between rounds.
    pub(super) fn stores_to_buffers(&self, is_store: &[bool]) -> bool {
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .any(|&i| matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize]))
    }

    /// The [`FuncFacts`] of this module: one walk over its functions. The
    /// raw-load and heap ids are first matches (as the `position` lookups they
    /// replace); `annotate`/`binding` are last matches, as before.
    pub(super) fn func_facts(&self) -> FuncFacts {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut raw_load = Vec::with_capacity(self.funcs.len());
        let mut store = Vec::with_capacity(self.funcs.len());
        let (mut annotate, mut binding) = (None, None);
        let (mut raw_f32, mut raw_i32, mut heap) = (None, None, None);
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            raw_load.push(short.starts_with("rawBufferLoad."));
            store.push(
                short.starts_with("bufferStore")
                    || short.starts_with("rawBufferStore")
                    || short.starts_with("atomic"),
            );
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
            if raw_f32.is_none() && name == "dx.op.rawBufferLoad.f32" {
                raw_f32 = Some(idx as u32);
            }
            if raw_i32.is_none() && name == "dx.op.rawBufferLoad.i32" {
                raw_i32 = Some(idx as u32);
            }
            if heap.is_none() && name == "dx.op.createHandleFromHeap" {
                heap = Some(idx as u32);
            }
        }
        FuncFacts {
            buf_load,
            raw_load,
            store,
            raw_f32,
            raw_i32,
            heap,
            annotate,
            binding,
        }
    }

    /// The arguments of the call `v` is, where it calls function `f` (by id,
    /// as [`FuncFacts`] precomputes them).
    pub(super) fn call_args(&self, v: V, f: u32) -> Option<&[V]> {
        let V::Inst(a) = v else { return None };
        let Op::Call(cf, cargs) = &self.insts[a as usize].op else {
            return None;
        };
        (*cf == f).then_some(&cargs[..])
    }

    /// [`Self::call_args`] by function name, for a caller that has no
    /// precomputed ids (`host_table_slot`): matching by name is its policy.
    pub(super) fn call_args_named(&self, v: V, want: &str) -> Option<&[V]> {
        let V::Inst(a) = v else { return None };
        let Op::Call(cf, cargs) = &self.insts[a as usize].op else {
            return None;
        };
        (self.funcs[*cf as usize].name == want).then_some(&cargs[..])
    }

    /// The fields of the constant aggregate `v`, where it is one.
    pub(super) fn const_aggregate(&self, v: V) -> Option<&[u32]> {
        let V::Const(c) = v else { return None };
        match &self.consts[c as usize].1 {
            Const::Aggregate(fields) => Some(fields),
            _ => None,
        }
    }

    /// Dword `n` of an aggregate's fields as an unsigned 32-bit integer,
    /// where that field is an integer constant.
    pub(super) fn agg_field_u32(&self, fields: &[u32], n: usize) -> Option<u64> {
        match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        }
    }

    /// The binding slot of a handle `h` (an `annotateHandle` result): field
    /// 0 of the `createHandleFromBinding` aggregate behind it, where the
    /// binding is in `ROOT_CBV_SPACE` and class 0 (an SRV) — the check
    /// every caller of the binding made before reading the slot.
    pub(super) fn binding_slot(&self, h: V, ff: &FuncFacts) -> Option<u64> {
        let annotated = self.call_args(h, ff.annotate?)?;
        let made = self.call_args(*annotated.get(1)?, ff.binding?)?;
        let fields = self.const_aggregate(*made.get(1)?)?;
        if self.agg_field_u32(fields, 2)? != u64::from(ROOT_CBV_SPACE)
            || self.agg_field_u32(fields, 3)? != 0
        {
            return None;
        }
        self.agg_field_u32(fields, 0)
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    pub(super) fn fixed_read(&self, i: u32, every: bool, ff: &FuncFacts) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding slot: (first, last, space, class), class 0 an SRV.
        let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_MEMORY, SLOT_STRIDES].map(u64::from);
        args.get(1)
            .and_then(|&h| self.binding_slot(h, ff))
            .is_some_and(|slot| tables.contains(&slot))
    }
}
