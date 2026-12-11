use super::*;

impl<'a> Lower<'a> {
    pub(super) fn run(mut self) -> Result<Lowered, Stop> {
        #[cfg(test)]
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        let p = self.x.p;
        self.halves_only = self.places_read_as_halves();
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Loop headers count iterations (`LOOP_LIMIT`), but those of loops
        // that count to a literal (`super::super::counted`): they end by what
        // the code states.
        let mut counted = None;
        for &b in &order {
            let back = |q: usize| self.block[q].is_some() && self.rpo[b] <= self.rpo[q];
            let header = p.blocks[b].preds.iter().any(|&q| back(q))
                && counted
                    .get_or_insert_with(|| super::super::counted::Counted::new(p))
                    .passes(b, back)
                    .is_none();
            if header {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        if !self.left.is_empty() {
            // the innermost region around each block is that of the branch lowered last
            // (every region lies behind its branch, `ir::unfit`)
            for (k, site) in self.left.iter().enumerate() {
                for b in (0..p.blocks.len()).filter(|&b| site.region[b]) {
                    let later = |o: usize| self.rpo[self.left[o].block] < self.rpo[site.block];
                    if self.rpo[site.block] != usize::MAX && self.inner[b].is_none_or(later) {
                        self.inner[b] = Some(k);
                    }
                }
            }
            self.ways = crate::ir::ways(p);
        }
        self.cur = self.s.entry;
        self.find_sections();
        if let Some((b, Some(mut idx))) = self.mesh_alloc.as_ref().map(|p| p.alloc_at) {
            // Never let a whole-wave section skip silently disable M1: advance `idx`
            // past any skipped section `(start, sec.end)` containing `idx`.
            if let Some(secs) = self.sections.get(&b) {
                while let Some(end) = secs
                    .iter()
                    .find_map(|(&start, sec)| (idx > start && idx < sec.end).then_some(sec.end))
                {
                    idx = end;
                }
            }
            let crossed_exp = p.blocks[b]
                .insts
                .iter()
                .enumerate()
                .any(|(ei, inst)| ei < idx && matches!(inst.fields, Fields::Exp { .. }));
            if crossed_exp {
                self.mesh_alloc = None;
            } else if let Some(plan) = &mut self.mesh_alloc {
                plan.alloc_at = if idx < p.blocks[b].insts.len() {
                    (b, Some(idx))
                } else {
                    (b, None)
                };
            }
        }
        self.inputs()?;
        if self.s.pixel && QUAD_MASK.get() {
            let position = self
                .s
                .inputs
                .iter()
                .position(|e| e.kind == 3)
                .expect("declared in `Lower::new`");
            let mask = self.host_word(RootType::Other(super::super::shader::USER_QUAD_MASK), 0, 0);
            let entry = self.s.entry;
            self.s.kill_by_quad_mask(entry, position, mask);
        }
        if let Some(mesh) = self.s.mesh {
            let mesh = self
                .mesh_validate_and_clamp(mesh)
                .map_err(|w| unsupported(0, w))?;
            if self.mesh_alloc.is_none() {
                self.mesh_prologue(mesh);
                self.block[order[0]] = Some(self.cur);
            }
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                if self.made_of.makes.contains(&phi.value) {
                    // a join of values made of scalars: the join of their numbers
                    let m = self.s.m.phi(self.cur, self.s.t.i32);
                    self.made_phis.push((m, b, i));
                    self.made.insert(phi.value, m);
                }
                self.vals.insert(phi.value, val);
                // a join of values made of scalars: what the scalars made, joined alike
                if self.scalars.needed.contains(&phi.value) && !self.bad.contains_key(&phi.value) {
                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                    self.free_phis.push((v, b, i));
                    self.free.insert(phi.value, v);
                }
            }
            if self
                .lds_meet
                .as_ref()
                .is_some_and(|(_, meet)| meet[b].start)
            {
                let left =
                    self.lds_left.start.get(b).copied().unwrap_or(false) && !lds_meet_all_enabled();
                self.lds_counts[usize::from(left)] += 1;
                if !left {
                    self.lds_meeting();
                }
            }
            let mut i = 0;
            self.mode16 = self.round16[b];
            while i < p.blocks[b].insts.len() {
                if self
                    .mesh_alloc
                    .as_ref()
                    .is_some_and(|plan| plan.alloc_at == (b, Some(i)))
                {
                    self.close_span();
                    let plan = self.mesh_alloc.clone().expect("checked");
                    let offset = p.blocks[b].insts[i].machine.offset;
                    self.emit_mesh_alloc(&plan)
                        .map_err(|w| unsupported(offset, w))?;
                }
                self.inst(b, i)?;
                self.mode16 = round16_after(&p.blocks[b].insts[i], self.mode16);
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    self.close_span();
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                        self.mode16 = round16_after(&p.blocks[b].insts[j], self.mode16);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.close_span();
            if self
                .mesh_alloc
                .as_ref()
                .is_some_and(|plan| plan.alloc_at == (b, None))
            {
                let plan = self.mesh_alloc.clone().expect("checked");
                let offset = p.blocks[b]
                    .insts
                    .last()
                    .map_or(p.blocks[b].offset, |inst| inst.machine.offset);
                self.emit_mesh_alloc(&plan)
                    .map_err(|w| unsupported(offset, w))?;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].exit) {
                let left =
                    self.lds_left.exit.get(b).copied().unwrap_or(false) && !lds_meet_all_enabled();
                self.lds_counts[usize::from(left)] += 1;
                if !left {
                    self.lds_meeting();
                }
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        debug_assert!(self.mesh_alloc.is_none() || self.mesh_counts.is_some());
        if self.split_join_needed.get() {
            return Err(unsupported(0, LANE_MASK));
        }
        self.fill_phis()?;
        self.settle_left()?;
        // A join made after the joins were filled would go out with no edge, which the host's
        // converter faults on: the program is refused instead.
        if !(self.pending_masks.is_empty()
            && self.made_phis.is_empty()
            && self.data_phis.is_empty()
            && self.free_phis.is_empty())
        {
            return Err(unsupported(0, "a join made after the joins were filled"));
        }
        if LANE_PAIRS.get() {
            self.s
                .pair_lanes(MEETING_MODE)
                .map_err(|w| unsupported(0, w))?;
        }
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_srvs: Vec<u8> = self.s.root_srvs.iter().map(|r| r.0).collect();
        let mut direct_constants: Vec<super::super::DirectConstant> = self
            .direct
            .places
            .values()
            .filter(|d| root_srvs.contains(&d.root_slot))
            .copied()
            .collect();
        direct_constants.sort_by_key(|d| d.root_slot);
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        #[cfg(all(test, windows))]
        let typed_buffer_accesses = self
            .s
            .m
            .typed_buffer_accesses()
            .map(|(name, props, mask)| (name.to_owned(), props, mask))
            .collect();
        #[cfg(test)]
        let user_rows = self
            .user_data
            .map_or_else(Vec::new, |h| self.s.m.cbuffer_rows(h));
        let dxil = {
            let _zone = luna_tracy::zone!("shader: write DXIL");
            self.s.finish()
        };
        Ok(Lowered {
            #[cfg(all(test, windows))]
            typed_buffer_accesses,
            #[cfg(test)]
            user_rows,
            wave_size,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            half_views: std::mem::take(&mut self.half_views).into_iter().collect(),
            half_accesses: self.half_accesses,
            lds_meetings: self.lds_counts,
            constant_reads: self
                .constant_reads
                .iter()
                .map(|(&(slot, dword), &(end, computed))| (slot, dword, end, computed))
                .collect(),
            slot_views: std::mem::take(&mut self.slot_entries).into_iter().collect(),
            direct_constants,
            dxil,
            user_data,
            samplers: self.samplers,
        })
    }

    pub(super) fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    pub(super) fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    /// Values of the program's input registers.
    pub(super) fn inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: HashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        for &(reg, v) in &self.x.p.inputs {
            let val = match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue, // loaded on first use
                // Most programs only interpolate with them: loaded on first
                // use as a value (`get`).
                Reg::V(_) if matches!(io_inputs.get(&v), Some(Input::Barycentric { .. })) => {
                    continue;
                }
                Reg::S(n) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Above the SGPRs the hardware initializes, a register
                    // holds what the last wave left, so no program depends
                    // on it: a read the paths only seem to allow (a branch
                    // past the write, taken only with one past the read)
                    // reads zero, as VGPRs do.
                    None if n <= 105 && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        Val::I32(self.s.m.i32(0))
                    }
                    // A scalar parked in a VGPR lane (`ir::unspill`), read where the
                    // paths only seem to allow it before any save: the lane of a VGPR
                    // nobody wrote, and VGPRs nobody set read as zero.
                    None if n >= crate::ir::PARKED => Val::I32(self.s.m.i32(0)),
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::V(_) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Registers no one set read as zero (the validator
                    // refuses reads of undef).
                    None => Val::I32(self.s.m.i32(0)),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    pub(super) fn input(&mut self, input: Input) -> Val {
        let (kind, col) = match input {
            Input::VertexId => (1, 0),
            Input::InstanceId => (2, 0),
            Input::Position(c) => (3, c),
            Input::Attribute { row, channel } => {
                return match self.find_input(row, channel) {
                    Some((id, col)) => self.load_input(id, col),
                    None => Val::Missing("a vertex input the signature lacks"),
                };
            }
            Input::Barycentric { kind, index } => return self.barycentric(kind, index),
            Input::PrimitiveId => return Val::Missing("the primitive id"),
            // The console code tests it against 0 (`v_cmp_ne_u32`), as the
            // host's value can be.
            Input::FrontFace => (13, 0),
            Input::ThreadIdInGroup(c) => return self.thread_id(c),
            Input::GroupId(c) => {
                let id = self.compute_id("groupId.i32", 94, c);
                if !self.one_dimensional() {
                    return id;
                }
                let Val::I32(id) = id else { unreachable!() };
                let base =
                    self.host_word(RootType::Other(super::super::shader::USER_GROUP_BASE), 0, 0);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Add, id, base));
            }
            Input::GroupInfo => return Val::Missing("the thread-group info SGPR"),
            Input::MeshGroup => {
                let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else {
                    unreachable!()
                };
                let n = self.s.m.i32(self.x.mesh_stride);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Mul, g, n));
            }
            Input::MergedWaveInfo => {
                // shortcut: only the wave index (bits 24-27) is set; the
                // console's other bits (lane counts) are read by no program.
                let f = self.mesh_thread();
                let shift = self.s.m.i32(self.wave().trailing_zeros());
                let w = self.s.m.bin(self.s.entry, Bin::LShr, f, shift);
                let k24 = self.s.m.i32(24);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Shl, w, k24));
            }
            _ => return Val::Missing("a pixel system input"),
        };
        let free = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let id = match self.s.inputs.iter().position(|e| e.kind == kind) {
            Some(id) => {
                if kind != 3 {
                    self.s.inputs[id].row.get_or_insert(free);
                }
                id
            }
            None if kind >= 3 => return Val::Missing("a pixel system input the signature lacks"),
            None => {
                // The console signature leaves out vertex and instance ids; PC
                // gives them a row after the others.
                let row = self
                    .s
                    .inputs
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: ["", "SV_VertexID", "SV_InstanceID"][kind as usize].into(),
                    index: 0,
                    kind,
                    comp: 5,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 1,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        self.load_input(id, col)
    }

    /// A component of a compute thread or group id, read in the entry block.
    /// Whether the program is a compute program that reads its group's
    /// number in x alone, with room for a dword of the host's among its user data
    /// (the host's root signature holds 64 dwords, views included).
    pub(super) fn one_dimensional(&self) -> bool {
        const MOST: u32 = 20;
        let reads = |c| self.x.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
        let words = self
            .x
            .native
            .layout
            .iter()
            .map(|e| u32::from(e.user_data) + e.sgprs)
            .max()
            .unwrap_or(0);
        matches!(self.x.native.io, StageIo::Cs(_))
            && reads(0)
            && !reads(1)
            && !reads(2)
            && words <= MOST
            && !crate::spill::is_spilled(self.x.native)
    }

    pub(super) fn compute_id(&mut self, name: &str, opcode: u32, c: u8) -> Val {
        let (entry, c) = (self.s.entry, self.s.m.i32(u32::from(c)));
        Val::I32(
            self.s
                .op(entry, name, Attr::ReadNone, self.s.t.i32, opcode, &[c]),
        )
    }

    pub(super) fn find_input(&self, row: u8, channel: u8) -> Option<(usize, u8)> {
        self.s.inputs.iter().enumerate().find_map(|(id, e)| {
            let r = e.row?;
            // `then`, not `then_some`: the channel is only past `col` when
            // the condition holds.
            (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
                .then(|| (id, channel - e.col))
        })
    }

    pub(super) fn load_input(&mut self, id: usize, col: u8) -> Val {
        if self.s.inputs[id].half {
            // shortcut: 16-bit vertex inputs (the fetch routine's) are not
            // unpacked; pixel inputs are (`interp`).
            return Val::Missing("a 16-bit input");
        }
        self.load_any_input(id, col)
    }

    /// An input element's channel as declared (16-bit ones as 32-bit floats).
    pub(super) fn load_any_input(&mut self, id: usize, col: u8) -> Val {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let (int, bit) = (e.comp != 9, e.comp == 1);
        let ty = if bit {
            self.s.t.i1
        } else if int {
            self.s.t.i32
        } else {
            self.s.t.f32
        };
        let suffix = if bit {
            ".i1"
        } else if int {
            ".i32"
        } else {
            ".f32"
        };
        let entry = self.s.entry;
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.undef(self.s.t.i32),
        ];
        let v = self.s.op(
            entry,
            &format!("loadInput{suffix}"),
            Attr::ReadNone,
            ty,
            4,
            &args,
        );
        if bit {
            let z = self.s.m.cast(entry, Cast::ZExt, v, self.s.t.i32);
            Val::I32(z)
        } else if int {
            Val::I32(v)
        } else {
            Val::I32(self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.i32))
        }
    }

    /// The DXIL form of an IR value.
    pub(super) fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_at.contains_key(&v) {
            self.read_phis.insert(v);
        }
        // an operand of an instruction that makes a value of scalars: what the scalars made
        // of it, which is the register's value in every lane that runs the instruction
        if self.free_on
            && let Some(&f) = self.free.get(&v)
        {
            return Ok(Val::I32(f));
        }
        let is_mask = self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v);
        match self.vals.get(&v) {
            Some(&Val::Missing(_)) | None if self.mask_ok && is_mask => {
                return self.mask_dword(v).map(Val::I32);
            }
            Some(&Val::Missing(w)) => return Err(w),
            Some(&val) => return Ok(val),
            None => {}
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let val = self.user(param, dword);
            self.vals.insert(v, val);
            return Ok(val);
        }
        if let Some(loaded) = self.lazy_barycentric(v) {
            loaded?;
            return Ok(self.vals[&v]);
        }
        Err("a value defined after its use")
    }

    /// Loads `v` if it is a barycentric input VGPR not loaded yet (see
    /// `inputs`): `None` if it is not one.
    pub(super) fn lazy_barycentric(&mut self, v: Value) -> Option<Result<(), Why>> {
        let (kind, index) = self.x.io.inputs.iter().find_map(|&(w, i)| match i {
            Input::Barycentric { kind, index } if w == v => Some((kind, index)),
            _ => None,
        })?;
        let val = self.barycentric(kind, index);
        self.vals.insert(v, val);
        Some(match val {
            Val::Missing(w) => Err(w),
            _ => Ok(()),
        })
    }

    /// Barycentric `index` (0 i, 1 j) of `kind` as a value: a channel of
    /// `SV_Barycentrics` declared with the same interpolation mode.
    ///
    /// GFX10 interpolates P0 + i (P1 - P0) + j (P2 - P0), so i and j are
    /// the weights of vertices 1 and 2. The host's weights (x, y, z) are
    /// those of vertices 0, 1 and 2, vertex 0 being the provoking vertex,
    /// which is the console's P0 (`v_interp_mov` P0 is lowered to a flat
    /// input): i is y and j is z.
    /// shortcut: triangles only; on lines and points the console's i and j
    /// are not checked against the host's weights.
    pub(super) fn barycentric(&mut self, kind: Barycentric, index: u8) -> Val {
        let Some(mode) = interp_mode(kind) else {
            return Val::Missing("pull-model barycentrics");
        };
        if index > 1 {
            return Val::Missing("pull-model barycentrics");
        }
        // One element per interpolation mode (the console's own, if its
        // signature declares one): DXIL allows two.
        let bary = |e: &SigElement| e.kind == 28;
        let id = match self
            .s
            .inputs
            .iter()
            .position(|e| bary(e) && (e.interp == mode || e.usage == 0))
        {
            Some(id) => id,
            None => {
                let index = self.s.inputs.iter().filter(|e| bary(e)).count() as u32;
                if index >= 2 {
                    return Val::Missing("barycentrics of a third interpolation mode");
                }
                // A system value the validator wants unpacked (packing
                // location -1), like other non-packed system values.
                self.s.inputs.push(SigElement {
                    name: "SV_Barycentrics".into(),
                    index,
                    kind: 28,
                    comp: 9,
                    interp: mode,
                    row: None,
                    col: 0,
                    cols: 3,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        let e = &mut self.s.inputs[id];
        if e.col != 0 || e.cols < 3 {
            return Val::Missing("a console barycentrics element without i and j");
        }
        e.row = None;
        e.interp = mode;
        self.s.flags |= flags::BARYCENTRICS;
        self.load_any_input(id, index + 1)
    }

    pub(super) fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(x) => Ok(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
            Val::Missing(w) => Err(w),
        }
    }

    /// A user-data dword: a root parameter's value.
    pub(super) fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => return Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => {}
            _ => return Val::Missing("a root descriptor"),
        }
        let index = u32::from(rp.user_data) + dword - self.user_first();
        self.user_reads.insert(
            index,
            UserData {
                index,
                slot: rp.slot,
                root: rp.root,
                dword,
            },
        );
        Val::I32(self.user_at(index))
    }

    /// The user-data index that is dword 0 of the host's user data: 0, or
    /// 16 for a program with a spilled user-data table, whose parameters
    /// all sit at 16 and above. (The host's root signature has 64 dwords:
    /// a builder stage with constants up to index 45, eight root views,
    /// their biases and the memory directory would not fit with 16 dwords
    /// nothing reads in front.)
    pub(super) fn user_first(&self) -> u32 {
        if crate::spill::is_spilled(self.x.native) {
            16
        } else {
            0
        }
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    pub(super) fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        let known = self
            .user_reads
            .values()
            .find(|u| u.root == root && u.slot == slot && u.dword == dword)
            .map(|u| u.index);
        let index = match known {
            Some(index) => index,
            None => {
                let first = self.user_first();
                let layout = &self.x.native.layout;
                let mut index = layout
                    .iter()
                    .map(|e| u32::from(e.user_data) + e.sgprs)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(first);
                while self.user_reads.contains_key(&index) {
                    index += 1;
                }
                self.user_reads.insert(
                    index,
                    UserData {
                        index,
                        slot,
                        root,
                        dword,
                    },
                );
                index
            }
        };
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    pub(super) fn user_at(&mut self, index: u32) -> V {
        self.s.user_data = self.s.user_data.max(index + 1);
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let row = self.s.m.i32(index / 4);
        // The row plus a dword the host sets to 0 (`USER_ZERO`, which says why).
        let row = if self.user_zero_loading || !user_zero_wanted(self.x.native.stage) {
            row
        } else {
            let zero = match self.user_zero {
                Some(z) => z,
                None => {
                    self.user_zero_loading = true;
                    let z = self.host_word(RootType::Other(super::super::shader::USER_ZERO), 0, 0);
                    self.user_zero_loading = false;
                    self.user_zero = Some(z);
                    z
                }
            };
            self.s.m.bin(entry, Bin::Add, row, zero)
        };
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, index % 4)
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    pub(super) fn computed_with(&self, v: Value, depth: u32) -> bool {
        computed_with_readers(self.x.p, self.readers, v, depth)
    }

    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry, as the host tells it when it binds (`shader.rs`
    /// `USER_VIEW_ADDRESS`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    pub(super) fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// The title address (low dword, bits from 32 up) of the buffer view whose descriptor
    /// the scalar load at `site` reads at an index the program computes: dwords `2 * i`,
    /// `2 * i + 1` of the host's table at heap slot `i` ([`super::super::shader::SLOT_VIEW_ADDR`]),
    /// in the current block. [`Self::view_address`] for a fixed place.
    pub(super) fn dynamic_view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::super::shader::{SLOT_STRIDES_COUNT, SLOT_VIEW_ADDR};
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if !matches!(rp.root, RootType::Table | RootType::ResourceHeap) || a.dynamic.is_none() {
            return None;
        }
        let index = self.heap_index(site, 0, false).ok()?;
        let c = self.cur;
        // Inside the table whatever the index (as `shift_at`).
        let last = self.s.m.i32(SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        let eight = self.s.m.i32(8);
        let byte = self.s.m.bin(c, Bin::Shl, slot, eight);
        let h = self.s.root_srv_handle(SLOT_VIEW_ADDR);
        let iu = self.s.m.undef(i32t);
        let mask = self.s.m.i8(3);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        Some((self.as_int(lo), self.as_int(hi)))
    }

    /// For a program of `by_hash::COUNTED_VIEWS`: the used-resource entry of the buffer view
    /// whose four dwords the scalar load at `site` reads from the start of a table entry, a
    /// shader resource view with a stride; none for anything else and for every other program.
    pub(super) fn counted_view(&self, site: Site, count: u32) -> Option<&'a UsedResource> {
        if !super::super::by_hash::current_lowering().counted || count != 4 {
            return None;
        }
        let a = self.scalar.get(&site)?;
        if a.dynamic.is_some() || a.offset % 4 != 0 {
            return None;
        }
        let src = Source::Loaded {
            load: site,
            first: 0,
        };
        self.used_kind(&src).filter(|u| {
            u.kind == ResourceType::Srv
                && u.dwords == 4
                && u.stride > 0
                && u.table_offset_dwords == a.offset / 4
        })
    }

    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    pub(super) fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self
            .s
            .m
            .bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    pub(super) const MEMORY_PAGE_BYTES: u32 = 1 << 16;
}
