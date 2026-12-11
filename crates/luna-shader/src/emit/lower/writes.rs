use super::*;

impl<'a> Lower<'a> {
    /// After lowering: the branches left out by a stripped form whose answer the lowering
    /// used and took from the host wave alone, though the region behind them holds a
    /// meeting of the group ([`Self::gone`]). They are lowered again with the group's
    /// answer; a branch whose region the argument of `gone` does not cover stops the form.
    pub(super) fn settle_left(&mut self) -> Result<(), Stop> {
        if self.left.is_empty() {
            return Ok(());
        }
        let p = self.x.p;
        let offset = |b: usize| {
            p.blocks[b]
                .insts
                .last()
                .map_or(p.blocks[b].offset, |i| i.machine.offset)
        };
        for site in self.left {
            // No lane wakes in the region that was not in EXEC at the branch (what a
            // whole-wave section does to every lane is not seen outside it), and the
            // region hands on no such lane.
            let woken = self.x.st.revived.iter().any(|&(x, i)| {
                site.region[x]
                    && !self
                        .sections
                        .get(&x)
                        .is_some_and(|s| s.iter().any(|(start, sec)| i >= *start && i < sec.end))
            });
            if woken || self.x.st.leaks.contains(&site.block) {
                return Err(unsupported(
                    offset(site.block),
                    "a branch left out whose region wakes lanes it had masked",
                ));
            }
        }
        let mut more: Vec<usize> = Vec::new();
        loop {
            let before = more.len();
            for (k, site) in self.left.iter().enumerate() {
                if !self.gone.contains_key(&k)
                    || self.ask.contains(&site.block)
                    || more.contains(&site.block)
                {
                    continue;
                }
                // (a branch that will ask the group meets it where it stands)
                let meets = self.meets.iter().chain(&more).any(|&m| site.region[m]);
                if meets {
                    more.push(site.block);
                }
            }
            if more.len() == before {
                break;
            }
        }
        // Lanes left loops on their own behind a branch whose region holds a meeting they
        // might then miss, or reach more than once: again, with the wave.
        let held: Vec<usize> = (0..self.left.len())
            .filter(|&k| self.gone.contains_key(&k) && self.alone(k) && !self.steady(k, &more))
            .map(|k| self.left[k].block)
            .collect();
        if !more.is_empty() || !held.is_empty() {
            return Err(Stop::Ask(more, held, Vec::new()));
        }
        // Branches that ask the group where each console wave may answer for itself: every
        // meeting of the region (its own included) lies on every way through it and in
        // none of its loops, so a console wave gone there, walking the region inert by the
        // ways of its own registers, meets the group as often as one that is not.
        let group = self.s.threads.map_or(0, |t| t.iter().product::<u32>());
        let own: Vec<usize> = (0..self.left.len())
            .filter(|&k| {
                let site = self.left[k].block;
                group > 64
                    && group.is_multiple_of(64)
                    && self.gone.contains_key(&k)
                    && self.ask.contains(&site)
                    && !self.wavewise.contains(&site)
                    && self.steady(k, &[])
            })
            .map(|k| self.left[k].block)
            .collect();
        if own.is_empty() {
            Ok(())
        } else {
            Err(Stop::Ask(Vec::new(), Vec::new(), own))
        }
    }

    /// Whether a lane that was out of EXEC at branch `k` of `left` takes the ways out of
    /// the region's loops on its own ([`Self::exit`]), rather than with its wave when the
    /// wave is gone: where the program has no cross-lane code (no ballot or lane read
    /// could count the lane in by a mask evaluated on the way it took) and every meeting
    /// in the region is passed exactly once whatever the way ([`Self::steady`]).
    pub(super) fn alone(&self, k: usize) -> bool {
        !self.console_lanes && !self.together.contains(&self.left[k].block)
    }

    /// Whether every meeting in the region of branch `k` of `left` (those the lowering made,
    /// and those the branches of `more` will make where they stand) lies on every way
    /// through the region and in none of its loops.
    pub(super) fn steady(&self, k: usize, more: &[usize]) -> bool {
        let p = self.x.p;
        let n = p.blocks.len();
        let site = &self.left[k];
        let Exit::Jump(first) = p.blocks[site.block].exit else {
            return false;
        };
        let meets: Vec<usize> = self
            .meets
            .iter()
            .chain(more)
            .copied()
            .filter(|&m| site.region[m])
            .collect();
        meets.iter().all(|&m| {
            // in a loop of the region: the meeting's block reaches itself
            let mut seen = vec![false; n];
            let mut stack = p.blocks[m].exit.successors().to_vec();
            while let Some(x) = stack.pop() {
                if x == m {
                    return false;
                }
                if seen[x] || !site.region[x] {
                    continue;
                }
                seen[x] = true;
                stack.extend(p.blocks[x].exit.successors());
            }
            // missed by some way: the region's end is reached without the block
            let mut seen = vec![false; n];
            let mut stack = vec![first];
            while let Some(x) = stack.pop() {
                if x == m || seen[x] {
                    continue;
                }
                if !site.region[x] || p.blocks[x].exit.successors().is_empty() {
                    return false;
                }
                seen[x] = true;
                stack.extend(p.blocks[x].exit.successors());
            }
            true
        })
    }

    // ---- results ----

    pub(super) fn set(&mut self, v: Option<Value>, val: Val) {
        if let Some(v) = v {
            self.vals.insert(v, val);
        }
    }

    /// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
    pub(super) fn write(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let x = match (Self::sdwa_dst(inst), reg) {
            (Some((sel, unused)), Reg::V(_)) => self.place_bits(inst, reg, x, sel, unused),
            _ => x,
        };
        self.write_placed(inst, reg, x, guard);
    }

    /// [`Self::write`] of a dword already placed (SDWA applied).
    pub(super) fn write_placed(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let Some(new) = inst.write(reg) else { return };
        // (the register's old value is the register's, not what the scalars made)
        let free = std::mem::replace(&mut self.free_on, false);
        if free && matches!(reg, Reg::V(_)) {
            self.free.insert(new, x);
        }
        let x = match (guard, reg) {
            (Some(g), Reg::V(_)) => {
                let old = self.kept(inst, reg, false);
                self.s.m.select(self.cur, g, x, old)
            }
            _ => x,
        };
        self.free_on = free;
        self.vals.insert(new, Val::I32(x));
    }

    /// What the lanes outside a guard keep in VGPR `reg`, as `inst` reads it: its value as
    /// an i32, or as an f32 (`float`); zero where it has no DXIL form (the validator
    /// refuses reads of undef).
    pub(super) fn kept(&mut self, inst: &Inst, reg: Reg, float: bool) -> V {
        let o = inst.read(reg);
        let read = o.is_some_and(|o| self.read_phis.contains(&o));
        let old = match o.map(|o| {
            if float {
                self.float_of(o)
            } else {
                self.i32_of(o)
            }
        }) {
            Some(Ok(o)) => o,
            _ if float => self.s.m.f32(0),
            _ => self.s.m.i32(0),
        };
        // What lanes outside the guard keep is zero where it has no DXIL form, so keeping
        // a join does not make it read: an edge that brings it no value gives those lanes
        // zero either way ([`Self::live_edges`]).
        if let Some(o) = o.filter(|_| !read) {
            self.read_phis.remove(&o);
        }
        old
    }

    /// The SDWA destination selection: a byte or word, and what the other
    /// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
    pub(super) fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
    }

    /// The low byte or word of `x` placed at `sel` in VGPR `reg`.
    pub(super) fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.s.m.i32(32 - width);
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - width - at);
        if unused == 1 {
            // Bits below the field shift in as zeros.
            return self.s.m.bin(c, Bin::AShr, t, right);
        }
        let field = self.s.m.bin(c, Bin::LShr, t, right);
        if unused != 2 {
            return field;
        }
        let old = match inst.read(reg).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let keep = self.s.m.i32(!((((1u64 << width) - 1) as u32) << at));
        let old = self.s.m.bin(c, Bin::And, old, keep);
        self.s.m.bin(c, Bin::Or, old, field)
    }

    pub(super) fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut f = f;
        match v.omod {
            0 => {}
            k => {
                let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                let c = self.s.m.f32(factor.to_bits());
                f = self.s.m.bin(self.cur, Bin::Mul, f, c);
            }
        }
        if v.clamp {
            f = self.unary(7, f);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        let reg = Reg::V(reg);
        match (guard, Self::sdwa_dst(inst), inst.write(reg)) {
            // The register's new value as a float too, which its float reads take as it is.
            (None, None, Some(new)) => {
                let x = self.as_int(f);
                self.write(inst, reg, x, None);
                self.floats.insert(new, f);
            }
            // Under a guard, the pick between the result and the old value is made on
            // floats, and the next float read takes it without a cast back. The bits are
            // the same as those of a pick between i32s: a bitcast is one-to-one on 32
            // bits and a select moves bits without looking at them. Its i32 form goes
            // when nothing reads it (`opt::DEAD`).
            (Some(g), None, Some(new)) => {
                // (the register's old value is the register's, not what the scalars made)
                let free = std::mem::replace(&mut self.free_on, false);
                if free {
                    let x = self.as_int(f);
                    self.free.insert(new, x);
                }
                let old = self.kept(inst, reg, true);
                let picked = self.s.m.select(self.cur, g, f, old);
                let x = self.as_int(picked);
                self.free_on = free;
                self.vals.insert(new, Val::I32(x));
                self.floats.insert(new, picked);
            }
            _ => {
                let x = self.as_int(f);
                self.write(inst, reg, x, guard);
            }
        }
        Ok(())
    }

    pub(super) fn write_i(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => return Err("a result without a register"),
        }
        Ok(())
    }

    /// Starts code only the lanes where `guard` holds run (a store under a
    /// lane guard): returns where it started and the join block.
    pub(super) fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let g = guard?;
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(g, then, join));
        let head = self.cur;
        self.cur = then;
        self.guard_depth += 1;
        Some((head, join))
    }

    /// Ends guarded code; each (value inside, value outside) becomes a phi.
    pub(super) fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let Some((head, join)) = at else {
            return values.iter().map(|v| v.0).collect();
        };
        debug_assert!(self.guard_depth > 0, "end_guarded without begin_guarded");
        self.guard_depth -= 1;
        let then = self.cur;
        self.s.m.terminate(then, Term::Br(join));
        self.cur = join;
        values
            .iter()
            .map(|&(inside, outside)| {
                let ty = self.s.m.type_of(inside);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
                phi
            })
            .collect()
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    pub(super) fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(self.s.threads.is_none() || self.console_lanes);
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Component `c` of the thread id in the group. With console lanes, the
    /// thread is relabelled so that its host lane is its console lane: the
    /// flat id is the wave's first lane's, rounded down to the wave size,
    /// plus the lane index. (A bijection while each host wave holds a
    /// wave-aligned run of flat ids, as the console's waves do.)
    pub(super) fn thread_id(&mut self, c: u8) -> Val {
        if !self.console_lanes && !self.s.flat_group() {
            return self.compute_id("threadIdInGroup.i32", 95, c);
        }
        let [x, y, _] = self.s.threads.expect("compute");
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        if !self.console_lanes {
            // The group is declared as one row (`Shader::host_threads`): the
            // thread's place in the console's group is its flat index's.
            let f = self.s.op(
                e,
                "flattenedThreadIdInGroup.i32",
                Attr::ReadNone,
                i32t,
                96,
                &[],
            );
            let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
            return Val::I32(match c {
                0 => self.s.m.bin(e, Bin::URem, f, xk),
                1 => {
                    let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                    self.s.m.bin(e, Bin::URem, t, yk)
                }
                _ => self.s.m.bin(e, Bin::UDiv, f, xy),
            });
        }
        if self.halves.is_some() {
            let f = self.console_thread();
            self.s.flags |= flags::WAVE_OPS;
            let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
            return Val::I32(match c {
                0 => self.s.m.bin(e, Bin::URem, f, xk),
                1 => {
                    let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                    self.s.m.bin(e, Bin::URem, t, yk)
                }
                _ => self.s.m.bin(e, Bin::UDiv, f, xy),
            });
        }
        let flat = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let first = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[flat],
        );
        let wave = self.s.wave_size.expect("set with console lanes");
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        let lane = self.lane_index();
        let f = self.s.m.bin(e, Bin::Add, base, lane);
        self.s.flags |= flags::WAVE_OPS;
        let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
        Val::I32(match c {
            0 => self.s.m.bin(e, Bin::URem, f, xk),
            1 => {
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                self.s.m.bin(e, Bin::URem, t, yk)
            }
            _ => self.s.m.bin(e, Bin::UDiv, f, xy),
        })
    }

    /// Mesh: validate the declared maxima (the static prologue's checks, split
    /// out so a deferred allocation plan validates the same).
    pub(super) fn mesh_validate_and_clamp(
        &mut self,
        mut mesh: super::super::shader::Mesh,
    ) -> Result<super::super::shader::Mesh, Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit.
        use super::super::container::{MESH_OUTPUT_LIMIT, mesh_output_bytes};
        let (outputs, prims) = (&self.s.outputs, &self.s.prims);
        let fits = |m: super::super::shader::Mesh| {
            mesh_output_bytes(outputs, prims, m.max_vertices, m.max_primitives) <= MESH_OUTPUT_LIMIT
        };
        if !fits(mesh) {
            mesh.max_vertices = mesh.max_vertices.min(threads);
            mesh.max_primitives = mesh.max_primitives.min(threads);
            // shortcut: outputs past the cap even at the lane count are
            // still emitted with the lower maxima (drivers take them);
            // refuse them here if one hangs.
            self.s.mesh = Some(mesh);
        }
        Ok(mesh)
    }

    /// Mesh fallback prologue: used when a mesh shader does not pass all M1
    /// structural verification checks for deferred dynamic `setMeshOutputCounts`.
    pub(super) fn mesh_prologue(&mut self, mesh: super::super::shader::Mesh) {
        let threads = self.s.threads.expect("mesh")[0];
        let e = self.s.entry;
        let void = self.s.t.void;
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.s
            .op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        // Every primitive of the declared count starts culled, also those
        // past the lanes (a count of 256 with 128 lanes): lane n culls
        // primitives n, n + lanes, ... The host draws all it was promised,
        // and one never written has whatever indices its memory held: long
        // triangles over the whole target, each pixel of them shaded.
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = ((pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
    }

    pub(super) fn eval_mesh_expr(
        &mut self,
        cone: &MeshCone,
        id: usize,
        e_vals: &mut [Option<V>],
        b_vals: &mut [Option<V>],
    ) -> Result<V, Why> {
        if let Some(v) = e_vals[id] {
            return Ok(v);
        }
        let c = self.cur;
        let v = match cone.exprs[id] {
            MeshExprNode::Const(k) => self.s.m.i32(k),
            MeshExprNode::Leaf(val) => self.i32_of(val)?,
            MeshExprNode::Packed { inner, shift } => {
                let raw = self.eval_mesh_expr(cone, inner, e_vals, b_vals)?;
                let shifted = if shift == 0 {
                    raw
                } else {
                    let s = self.s.m.i32(shift);
                    self.s.m.bin(c, Bin::LShr, raw, s)
                };
                let mask = self.s.m.i32(0x7FF);
                self.s.m.bin(c, Bin::And, shifted, mask)
            }
            MeshExprNode::Bin(op, a, b) => {
                let va = self.eval_mesh_expr(cone, a, e_vals, b_vals)?;
                let vb = self.eval_mesh_expr(cone, b, e_vals, b_vals)?;
                self.s.m.bin(c, op, va, vb)
            }
            MeshExprNode::Shift(op, a, b) => {
                let va = self.eval_mesh_expr(cone, a, e_vals, b_vals)?;
                let vb = self.eval_mesh_expr(cone, b, e_vals, b_vals)?;
                let k31 = self.s.m.i32(31);
                let sh = self.s.m.bin(c, Bin::And, vb, k31);
                self.s.m.bin(c, op, va, sh)
            }
            MeshExprNode::MinU32(a, b) => {
                let va = self.eval_mesh_expr(cone, a, e_vals, b_vals)?;
                let vb = self.eval_mesh_expr(cone, b, e_vals, b_vals)?;
                let lt = self.s.m.cmp(c, pred::IULT, va, vb);
                self.s.m.select(c, lt, va, vb)
            }
            MeshExprNode::MaxU32(a, b) => {
                let va = self.eval_mesh_expr(cone, a, e_vals, b_vals)?;
                let vb = self.eval_mesh_expr(cone, b, e_vals, b_vals)?;
                let gt = self.s.m.cmp(c, pred::IUGT, va, vb);
                self.s.m.select(c, gt, va, vb)
            }
            MeshExprNode::SBfeU32(a, b) => {
                let va = self.eval_mesh_expr(cone, a, e_vals, b_vals)?;
                let vb = self.eval_mesh_expr(cone, b, e_vals, b_vals)?;
                let (k16, k127) = (self.s.m.i32(16), self.s.m.i32(0x7F));
                let w = self.s.m.bin(c, Bin::LShr, vb, k16);
                let w = self.s.m.bin(c, Bin::And, w, k127);
                self.bfe(va, vb, w, false)
            }
            MeshExprNode::Select(cond, a, b) => {
                let vc = self.eval_mesh_bool(cone, cond, e_vals, b_vals)?;
                let va = self.eval_mesh_expr(cone, a, e_vals, b_vals)?;
                let vb = self.eval_mesh_expr(cone, b, e_vals, b_vals)?;
                self.s.m.select(c, vc, va, vb)
            }
            MeshExprNode::ReadFirstLane(inner) => {
                let vi = self.eval_mesh_expr(cone, inner, e_vals, b_vals)?;
                self.s.flags |= flags::WAVE_OPS;
                self.s.op(
                    c,
                    "waveReadLaneFirst.i32",
                    Attr::NoUnwind,
                    self.s.t.i32,
                    118,
                    &[vi],
                )
            }
        };
        e_vals[id] = Some(v);
        Ok(v)
    }

    pub(super) fn eval_mesh_bool(
        &mut self,
        cone: &MeshCone,
        id: usize,
        e_vals: &mut [Option<V>],
        b_vals: &mut [Option<V>],
    ) -> Result<V, Why> {
        if let Some(v) = b_vals[id] {
            return Ok(v);
        }
        let c = self.cur;
        let v = match cone.bools[id] {
            MeshBoolNode::Const(k) => self.s.m.bool(k),
            MeshBoolNode::AtomLeaf(atom) => self.atom(atom, c)?,
            MeshBoolNode::BoolLeaf(b) => self.boolean(b, c)?,
            MeshBoolNode::Cmp(p, a, b) => {
                let va = self.eval_mesh_expr(cone, a, e_vals, b_vals)?;
                let vb = self.eval_mesh_expr(cone, b, e_vals, b_vals)?;
                self.s.m.cmp(c, p, va, vb)
            }
            MeshBoolNode::Ite(cond, lo, hi) => {
                let a = self.eval_mesh_bool(cone, cond, e_vals, b_vals)?;
                match (cone.bools[lo], cone.bools[hi]) {
                    (MeshBoolNode::Const(false), MeshBoolNode::Const(true)) => a,
                    (MeshBoolNode::Const(true), MeshBoolNode::Const(false)) => {
                        let t = self.s.m.bool(true);
                        self.s.m.bin(c, Bin::Xor, a, t)
                    }
                    (MeshBoolNode::Const(false), _) => {
                        let h = self.eval_mesh_bool(cone, hi, e_vals, b_vals)?;
                        self.s.m.bin(c, Bin::And, a, h)
                    }
                    (_, MeshBoolNode::Const(true)) => {
                        let l = self.eval_mesh_bool(cone, lo, e_vals, b_vals)?;
                        self.s.m.bin(c, Bin::Or, a, l)
                    }
                    (_, MeshBoolNode::Const(false)) => {
                        let l = self.eval_mesh_bool(cone, lo, e_vals, b_vals)?;
                        let t = self.s.m.bool(true);
                        let na = self.s.m.bin(c, Bin::Xor, a, t);
                        self.s.m.bin(c, Bin::And, na, l)
                    }
                    (MeshBoolNode::Const(true), _) => {
                        let h = self.eval_mesh_bool(cone, hi, e_vals, b_vals)?;
                        let t = self.s.m.bool(true);
                        let na = self.s.m.bin(c, Bin::Xor, a, t);
                        self.s.m.bin(c, Bin::Or, na, h)
                    }
                    _ => {
                        let l = self.eval_mesh_bool(cone, lo, e_vals, b_vals)?;
                        let h = self.eval_mesh_bool(cone, hi, e_vals, b_vals)?;
                        self.s.m.select(c, a, h, l)
                    }
                }
            }
        };
        b_vals[id] = Some(v);
        Ok(v)
    }

    /// M1 + P4-1: emits hoisted deferred dynamic `setMeshOutputCounts(out_v, out_p)`
    /// from the verified pure count cone at the earliest legal `all_lanes` site,
    /// broadcasting thread 0's counts through 8 bytes of LDS if needed, optionally
    /// early-returning empty meshlets (`if (out_v == 0) return;`) when no external
    /// side effects exist, followed by guarded Phase-A `emitIndices` initialization
    /// (`index < out_p`) unless Phase-B coverage was statically proven.
    pub(super) fn emit_mesh_alloc(&mut self, plan: &MeshAllocPlan) -> Result<(), Why> {
        let mesh = self.s.mesh.expect("mesh");
        let threads = self.s.threads.expect("mesh")[0];
        let mut e_vals = vec![None; plan.cone.exprs.len()];
        let mut b_vals = vec![None; plan.cone.bools.len()];
        let actual_v =
            self.eval_mesh_expr(&plan.cone, plan.cone.verts, &mut e_vals, &mut b_vals)?;
        let actual_p =
            self.eval_mesh_expr(&plan.cone, plan.cone.prims, &mut e_vals, &mut b_vals)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let void = self.s.t.void;
        let zero = self.s.m.i32(0);
        let max_v = self.s.m.i32(mesh.max_vertices);
        let max_p = self.s.m.i32(mesh.max_primitives);
        // Normalize empty / OOB meshlets so `(0, p > 0)` / `(v > 0, 0)` is never emitted.
        let v_zero = self.s.m.cmp(c, pred::EQ, actual_v, zero);
        let p_zero = self.s.m.cmp(c, pred::EQ, actual_p, zero);
        let mut empty = self.s.m.bin(c, Bin::Or, v_zero, p_zero);
        if let Some(oob_id) = plan.cone.oob {
            let oob_v = self.eval_mesh_bool(&plan.cone, oob_id, &mut e_vals, &mut b_vals)?;
            empty = self.s.m.bin(c, Bin::Or, empty, oob_v);
        }
        let clamped_v = self.s.op(
            c,
            "binary.i32",
            Attr::ReadNone,
            i32t,
            40,
            &[actual_v, max_v],
        );
        let clamped_p = self.s.op(
            c,
            "binary.i32",
            Attr::ReadNone,
            i32t,
            40,
            &[actual_p, max_p],
        );
        let out_v = self.s.m.select(c, empty, zero, clamped_v);
        let out_p = self.s.m.select(c, empty, zero, clamped_p);
        let (out_v, out_p) = if let Some(slot) = plan.lds_slot {
            let flat = self.mesh_thread();
            let is0 = self.s.m.cmp(self.cur, pred::EQ, flat, zero);
            let lds = self.s.lds();
            let k0 = self.s.m.i32(slot);
            let k1 = self.s.m.i32(slot + 1);
            let at = self.begin_guarded(Some(is0));
            let p0 = self.s.m.element(self.cur, lds, k0);
            self.s.m.store(self.cur, p0, out_v);
            let p1 = self.s.m.element(self.cur, lds, k1);
            self.s.m.store(self.cur, p1, out_p);
            self.end_guarded(at, &[]);
            let c2 = self.cur;
            self.group_sync(c2);
            let p0 = self.s.m.element(c2, lds, k0);
            let lv = self.s.m.load(c2, p0);
            let p1 = self.s.m.element(c2, lds, k1);
            let lp = self.s.m.load(c2, p1);
            (lv, lp)
        } else {
            (out_v, out_p)
        };
        let c_emit = self.cur;
        self.s.op(
            c_emit,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void,
            168,
            &[out_v, out_p],
        );
        self.mesh_counts = Some((out_v, out_p));
        if plan.early_return_empty {
            // `out_v` is threadgroup-uniform (either uniform across group or broadcast
            // post-barrier via `lds_slot`), so all threads take `ret void` together.
            let is_empty = self.s.m.cmp(c_emit, pred::EQ, out_v, zero);
            let empty_ret = self.s.m.new_block();
            let cont = self.s.m.new_block();
            self.s
                .m
                .terminate(c_emit, Term::CondBr(is_empty, empty_ret, cont));
            self.s.m.terminate(empty_ret, Term::Ret);
            self.cur = cont;
        }
        if !plan.skip_prim_init {
            // Phase A (100% safe against conditional / wave-skipped `exp prim`):
            // initialize only the dynamically allocated primitives `0..out_p`.
            let flat = self.mesh_thread();
            let passes = mesh.max_primitives.div_ceil(threads.max(1));
            for pass in 0..passes {
                let index = if pass == 0 {
                    flat
                } else {
                    let past = self.s.m.i32(pass * threads);
                    self.s.m.bin(self.cur, Bin::Add, flat, past)
                };
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, index, out_p);
                let at = self.begin_guarded(Some(in_bounds));
                self.s.op(
                    self.cur,
                    "emitIndices",
                    Attr::NoUnwind,
                    void,
                    169,
                    &[index, zero, zero, zero],
                );
                self.end_guarded(at, &[]);
            }
        }
        Ok(())
    }

    /// Mesh: the thread's index in the group, which is its vertex and
    /// primitive index.
    pub(super) fn mesh_thread(&mut self) -> V {
        if let Some(f) = self.flat {
            return f;
        }
        let e = self.s.entry;
        let f = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        );
        self.flat = Some(f);
        f
    }

    /// The console wave size.
    pub(super) fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    pub(super) fn lane_index(&mut self) -> V {
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    /// `x` of lane `src` (in this lane's quad) through quad reads, whose
    /// lane must be a constant.
    pub(super) fn quad_pick(&mut self, x: V, src: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, src, three);
        let mut r = x;
        for n in 0..4 {
            let kn = self.s.m.i32(n);
            let read = self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, kn],
            );
            let is = self.s.m.cmp(c, pred::EQ, q, kn);
            r = self.s.m.select(c, is, read, r);
        }
        r
    }

    /// A pixel program's read of `x` across its quad: the lane at quad position `p` takes `x`
    /// of quad position `pick[p]`, the same pattern in every quad. On the console a cross-lane
    /// read takes its source lane's value whether or not that lane is a helper lane; the
    /// host's quad operations read helper lanes as any other, where a wave read of a helper
    /// lane (`WaveReadLaneAt`) has no defined value. A pattern that is one lane for the
    /// whole quad is a quad read of that lane; one that is a fixed exchange (across x,
    /// across y, the diagonal) is that quad operation; any other takes, by this lane's
    /// position, its own value or that of one such exchange.
    pub(super) fn quad_read(&mut self, x: V, pick: [u32; 4]) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let i32t = self.s.t.i32;
        if pick.iter().all(|&q| q == pick[0]) {
            let k = self.s.m.i32(pick[0]);
            return self
                .s
                .op(c, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[x, k]);
        }
        // the exchange each position reads through: 0 its own lane, 1 across x, 2 across y,
        // 3 the diagonal
        let by: [u32; 4] = std::array::from_fn(|p| pick[p] ^ p as u32);
        let mut across = [None; 4];
        across[0] = Some(x);
        for &d in &by {
            if across[d as usize].is_none() {
                let op = self.s.m.i8(d as u8 - 1);
                across[d as usize] =
                    Some(
                        self.s
                            .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, op]),
                    );
            }
        }
        let read = |d: u32| across[d as usize].expect("made above");
        if by.iter().all(|&d| d == by[0]) {
            return read(by[0]);
        }
        let pos = self.quad_position();
        let mut r = read(by[0]);
        for p in 1..4u32 {
            if by[p as usize] != by[0] {
                let kp = self.s.m.i32(p);
                let is = self.s.m.cmp(c, pred::EQ, pos, kp);
                r = self.s.m.select(c, is, read(by[p as usize]), r);
            }
        }
        r
    }

    /// `x`, the value of the VGPR value `v`, in lanes 0, 1 and 2 of this lane's quad (lanes
    /// 4k..4k+3: a program with such samples keeps the console's lanes, [`implicit_derivatives`]),
    /// for a compute program's sample with derivatives.
    ///
    /// The console's sampler takes them from the registers of the quad's lanes, those outside
    /// EXEC there included, which hold what they last wrote; a host lane that is not at the
    /// read has no value to give. So the lanes are read where every lane of the host wave is:
    /// here if every lane runs this block, else where `v` was made if every lane runs that
    /// block (a lane outside EXEC here holds `v` from there, as on the console, unless what it
    /// ran since wrote that register).
    /// shortcut: where neither holds they are read here, a lane that is not here as the host
    /// gives it.
    pub(super) fn quad_lanes(&mut self, v: Value, x: V) -> [V; 3] {
        self.s.flags |= flags::WAVE_OPS;
        let every = self
            .quad_every
            .get_or_insert_with(|| all_lane_blocks(self.x.st))
            .clone();
        let runs = |b: usize| {
            every
                .as_ref()
                .is_some_and(|e| e.get(b).copied().unwrap_or(false))
        };
        let mut at = if runs(self.cur_ir) {
            self.cur
        } else {
            match self.def_block.get(&v) {
                // (a program input: there on entry)
                None => self.s.entry,
                Some(&d) if runs(d) => self.tail[d].unwrap_or(self.cur),
                Some(_) => self.cur,
            }
        };
        let i32t = self.s.t.i32;
        // read earlier: the value as made there (`x` may be made here of it)
        let x = if at == self.cur {
            x
        } else {
            match self.vals.get(&v) {
                Some(&Val::I32(y)) => y,
                Some(&Val::Bit(b)) => self.s.m.cast(at, Cast::ZExt, b, i32t),
                _ => {
                    at = self.cur;
                    x
                }
            }
        };
        let lane = self
            .s
            .op(at, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let not3 = self.s.m.i32(!3);
        let first = self.s.m.bin(at, Bin::And, lane, not3);
        let mut r = [x; 3];
        for (k, slot) in r.iter_mut().enumerate() {
            let src = if k == 0 {
                first
            } else {
                let kk = self.s.m.i32(k as u32);
                self.s.m.bin(at, Bin::Or, first, kk)
            };
            *slot = self.s.op(
                at,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[x, src],
            );
        }
        r
    }
}
