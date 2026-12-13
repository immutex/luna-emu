//! Mesh output-count cones: group-uniformity proofs and the bounded pure
//! expression DAG a hoisted deferred allocation is emitted from
//! (`find_mesh_alloc`, `MeshConeBuilder`), ported from upstream #5478.
//! When no plan is found the static entry prologue stands
//! (`Lower::mesh_prologue`), byte-identical to the pre-port lowering.

use super::*;

/// How a mesh shader's dynamic vertex or primitive count is obtained at
/// `MeshAllocPlan::alloc_at`.
#[derive(Debug, Clone, Copy)]
pub(super) enum MeshCountSrc {
    /// SSA value holding the count directly.
    Value(Value),
    /// Compile-time constant count.
    Const(u32),
    /// Packed `m0` SSA value: extract `(m0 >> shift) & 0x7ff`.
    Packed { m0: Value, shift: u32 },
}

/// A pure expression node in a hoisted M1 mesh-count cone (depth `<= 8`, `<= 16` ops).
#[derive(Debug, Clone, Copy)]
pub(super) enum MeshExprNode {
    Const(u32),
    /// Leaf SSA `Value` already lowered in `self.vals` at `alloc_at`.
    Leaf(Value),
    /// `(inner >> shift) & 0x7FF` (packed `m0` fallback).
    Packed {
        inner: usize,
        shift: u32,
    },
    Bin(Bin, usize, usize),
    /// Shift with `& 31` masking on `rhs`.
    Shift(Bin, usize, usize),
    MinU32(usize, usize),
    MaxU32(usize, usize),
    /// `s_bfe_u32(src0, src1)`: offset in `src1[4:0]`, width in `src1[22:16]`.
    SBfeU32(usize, usize),
    /// `select(cond_bool, if_true, if_false)`.
    Select(usize, usize, usize),
    /// Unguarded `all[db]` `v_readfirstlane_b32(inner)`.
    ReadFirstLane(usize),
}

/// A pure boolean node in a hoisted M1 mesh-count cone.
#[derive(Debug, Clone, Copy)]
pub(super) enum MeshBoolNode {
    Const(bool),
    /// Leaf `Atom` evaluated via `self.atom(atom, cur)` at `alloc_at`.
    AtomLeaf(Atom),
    /// Fallback leaf `Bool` evaluated via `self.boolean(b, cur)` when a BDD exceeds cone budget.
    BoolLeaf(Bool),
    /// Pure integer compare (`s_cmp_*`, `s_cmpk_*`, `v_cmp_*_u32`, `v_cmp_*_i32`).
    Cmp(u8, usize, usize),
    /// BDD ITE: `cond ? hi : lo`.
    Ite(usize, usize, usize),
}

/// Bounded pure DAG for hoisted `(verts, prims, oob)` mesh output counts.
#[derive(Debug, Clone)]
pub(super) struct MeshCone {
    pub(super) exprs: Vec<MeshExprNode>,
    pub(super) bools: Vec<MeshBoolNode>,
    pub(super) verts: usize,
    pub(super) prims: usize,
    pub(super) oob: Option<usize>,
    /// All leaf SSA `Value`s that anchor the earliest legal hoist site.
    pub(super) leaves: Vec<Value>,
}

/// Verified deferred `SetMeshOutputCounts` plan for a mesh shader (M1).
#[derive(Debug, Clone)]
pub(super) struct MeshAllocPlan {
    /// `(block, before_inst)`: `Some(i)` emits right before instruction `i`
    /// of `block`; `None` emits at the end of `block` before its terminator.
    pub(super) alloc_at: (usize, Option<usize>),
    /// Pure cone evaluating `(verts, prims, oob)` at `alloc_at`.
    pub(super) cone: MeshCone,
    /// When `Some(slot)`, `(verts, prims, oob)` were not statically proven
    /// group-uniform, and `alloc_site` branches to `alloc_blk` exclusively for
    /// thread 0 (`flat == 0`): thread 0 stores `(out_v, out_p)` into
    /// `lds[slot..slot + 2]` and a group barrier broadcasts them to all threads.
    pub(super) lds_slot: Option<u32>,
    /// Phase B: true when every lane `flat < out_p` is statically proven to
    /// execute an unguarded `exp prim` after `alloc_site` (with
    /// `max_primitives <= threads` and `lds_slot.is_none()`), so Phase-A
    /// `emitIndices(flat, 0, 0, 0)` pre-initialization can be omitted.
    pub(super) skip_prim_init: bool,
    /// True when the mesh shader has no external memory writes or non-alloc
    /// `s_sendmsg`, so `if (out_v == 0) return;` is 100% bit-exact immediately
    /// after `setMeshOutputCounts(out_v, out_p)`.
    pub(super) early_return_empty: bool,
}

struct MeshUniformCtx<'a> {
    p: &'a Program,
    st: &'a Structured,
    res: &'a Resources,
    bad: &'a HashMap<Value, Why>,
    fixed: &'a Fixed<'a>,
    index: &'a [usize],
    io_inputs: HashMap<Value, Input>,
    prog_inputs: HashMap<Value, Reg>,
    all_branches: Vec<(usize, Vec<bool>)>,
}

#[derive(Default)]
struct MeshUniformMemo {
    vals: HashMap<Value, bool>,
    bools: HashMap<Bool, bool>,
    branches: HashMap<usize, bool>,
    visiting_val: HashSet<Value>,
    visiting_bool: HashSet<Bool>,
    visiting_branch: HashSet<usize>,
}

fn operand_is_group_uniform(
    ctx: &MeshUniformCtx<'_>,
    inst: &Inst,
    op: &Operand,
    memo: &mut MeshUniformMemo,
    depth: u32,
) -> (bool, bool) {
    match *op {
        Operand::Const(251 | 252) => (false, false), // VCCZ / EXECZ
        Operand::Const(253) => match inst.read(Reg::Scc) {
            Some(rv) => value_is_group_uniform(ctx, rv, memo, depth),
            None => (false, false),
        },
        Operand::Const(_) | Operand::Literal(_) => (true, false),
        Operand::Scalar { code: NULL, .. } => (true, false),
        Operand::Scalar { code, dwords } => {
            if code == EXEC
                || code == EXEC + 1
                || code == crate::ir::VCC
                || code == crate::ir::VCC + 1
            {
                return (false, false);
            }
            let mut cyclic = false;
            for k in 0..dwords {
                let Some(rv) = inst.read(Reg::S(code + k)) else {
                    return (false, false);
                };
                let (ok, cyc) = value_is_group_uniform(ctx, rv, memo, depth);
                if !ok {
                    return (false, false);
                }
                cyclic |= cyc;
            }
            (true, cyclic)
        }
        Operand::Vector { reg, dwords } => {
            let mut cyclic = false;
            for k in 0..dwords {
                let Some(rv) = inst.read(Reg::V(reg + k)) else {
                    return (false, false);
                };
                let (ok, cyc) = value_is_group_uniform(ctx, rv, memo, depth);
                if !ok {
                    return (false, false);
                }
                cyclic |= cyc;
            }
            (true, cyclic)
        }
        _ => (false, false),
    }
}

fn mask_op_is_group_uniform(
    ctx: &MeshUniformCtx<'_>,
    inst: &Inst,
    op: &Operand,
    memo: &mut MeshUniformMemo,
    depth: u32,
) -> (bool, bool) {
    let Operand::Scalar { code, .. } = *op else {
        return (false, false);
    };
    let Some(mask_v) = inst.read(Reg::S(code)) else {
        return (false, false);
    };
    let Some(&mask_b) = ctx.st.masks.get(&mask_v) else {
        return (false, false);
    };
    bool_is_group_uniform(ctx, mask_b, memo, depth)
}

fn lane_cmp_is_group_uniform(
    ctx: &MeshUniformCtx<'_>,
    v: Value,
    memo: &mut MeshUniformMemo,
    depth: u32,
) -> (bool, bool) {
    if depth == 0 || ctx.bad.contains_key(&v) {
        return (false, false);
    }
    let Some(&db) = ctx.fixed.def_block.get(&v) else {
        return (false, false);
    };
    let Some((di, inst)) = ctx.p.blocks[db]
        .insts
        .iter()
        .enumerate()
        .find(|(_, inst)| inst.writes.iter().any(|w| w.1 == v))
    else {
        return (false, false);
    };
    let Fields::Valu(valu) = &inst.fields else {
        return (false, false);
    };
    let name = inst.name();
    if valu.dpp.is_some()
        || valu.sdwa.is_some()
        || !(name.starts_with("v_cmp_") || name.contains("_co_"))
        || name.starts_with("v_cmpx")
    {
        return (false, false);
    }
    let mut cyclic = false;
    if let Some(g) = ctx.st.guards[db][di] {
        let (ok, cyc) = bool_is_group_uniform(ctx, g, memo, depth - 1);
        if !ok {
            return (false, false);
        }
        cyclic |= cyc;
    }
    let carry_in = name.contains("_co_ci_");
    for (idx, op) in valu.src.iter().enumerate() {
        let (ok, cyc) = if carry_in && idx == 2 {
            mask_op_is_group_uniform(ctx, inst, op, memo, depth - 1)
        } else {
            operand_is_group_uniform(ctx, inst, op, memo, depth - 1)
        };
        if !ok {
            return (false, false);
        }
        cyclic |= cyc;
    }
    (true, cyclic)
}

fn bool_is_group_uniform(
    ctx: &MeshUniformCtx<'_>,
    b: Bool,
    memo: &mut MeshUniformMemo,
    depth: u32,
) -> (bool, bool) {
    if b == Bool::FALSE || b == Bool::TRUE {
        return (true, false);
    }
    if depth == 0 {
        return (false, false);
    }
    if let Some(&cached) = memo.bools.get(&b) {
        return (cached, false);
    }
    if !memo.visiting_bool.insert(b) {
        return (true, true);
    }
    let mut ok = true;
    let mut cyclic = false;
    for atom in ctx.st.bools.support(b) {
        let (a_ok, a_cyc) = match atom {
            Atom::Uniform(u) => value_is_group_uniform(ctx, u, memo, depth - 1),
            Atom::Lane(lv) => lane_cmp_is_group_uniform(ctx, lv, memo, depth - 1),
            Atom::Phi(pv) => {
                if let (Some(&(pb, _)), Some(edges)) =
                    (ctx.fixed.phi_at.get(&pv), ctx.st.phi_masks.get(&pv))
                {
                    let mut p_ok = true;
                    let mut p_cyc = false;
                    for (d, reg) in &ctx.all_branches {
                        let controls = reg[pb]
                            || ctx.p.blocks[pb]
                                .preds
                                .iter()
                                .any(|&q| ctx.index[q] != usize::MAX && reg[q]);
                        if controls {
                            let (b_ok, b_cyc) = branch_is_group_uniform(ctx, *d, memo, depth - 1);
                            if !b_ok {
                                p_ok = false;
                                break;
                            }
                            p_cyc |= b_cyc;
                        }
                    }
                    if p_ok {
                        for (&eb, &q) in edges.iter().zip(&ctx.p.blocks[pb].preds) {
                            if ctx.index[q] == usize::MAX {
                                continue;
                            }
                            let (e_ok, e_cyc) = bool_is_group_uniform(ctx, eb, memo, depth - 1);
                            if !e_ok {
                                p_ok = false;
                                break;
                            }
                            p_cyc |= e_cyc;
                        }
                    }
                    (p_ok, p_cyc)
                } else {
                    (false, false)
                }
            }
            Atom::Quad(_) | Atom::QuadLive(_) | Atom::Opaque(..) | Atom::Constant(_) => {
                (false, false)
            }
        };
        if !a_ok {
            ok = false;
            break;
        }
        cyclic |= a_cyc;
    }
    memo.visiting_bool.remove(&b);
    if !ok || !cyclic {
        memo.bools.insert(b, ok);
    }
    (ok, cyclic)
}

fn value_is_group_uniform(
    ctx: &MeshUniformCtx<'_>,
    v: Value,
    memo: &mut MeshUniformMemo,
    depth: u32,
) -> (bool, bool) {
    if depth == 0 {
        return (false, false);
    }
    if ctx.bad.contains_key(&v) || ctx.st.masks.contains_key(&v) || ctx.st.highs.contains_key(&v) {
        return (false, false);
    }
    if let Some(&cached) = memo.vals.get(&v) {
        return (cached, false);
    }
    if !memo.visiting_val.insert(v) {
        return (true, true);
    }
    let (ok, cyclic) = if let Some(&reg) = ctx.prog_inputs.get(&v) {
        let is_unif = match (reg, ctx.io_inputs.get(&v)) {
            (Reg::S(c), None | Some(Input::GroupId(_)))
                if c != EXEC && c != EXEC + 1 && c != crate::ir::VCC && c != crate::ir::VCC + 1 =>
            {
                true
            }
            // MeshGroup (`v5`) is `groupId.x * mesh_stride`; uninitialized VGPRs lower to `0`.
            (Reg::V(_), None | Some(Input::MeshGroup)) => true,
            _ => false,
        };
        (is_unif, false)
    } else if let Some(&(pb, pi)) = ctx.fixed.phi_at.get(&v) {
        let phi = &ctx.p.blocks[pb].phis[pi];
        let reg_ok = matches!(
            phi.reg,
            Reg::Scc
                | Reg::V(_)
                | Reg::S(0..=105)
                | Reg::S(108..=123)
                | Reg::S(crate::ir::M0)
                | Reg::S(crate::ir::PARKED..=u8::MAX)
        );
        let mut p_ok = reg_ok;
        let mut p_cyc = false;
        if p_ok {
            for (d, reg) in &ctx.all_branches {
                let controls = reg[pb]
                    || ctx.p.blocks[pb]
                        .preds
                        .iter()
                        .any(|&q| ctx.index[q] != usize::MAX && reg[q]);
                if controls {
                    let (b_ok, b_cyc) = branch_is_group_uniform(ctx, *d, memo, depth - 1);
                    if !b_ok {
                        p_ok = false;
                        break;
                    }
                    p_cyc |= b_cyc;
                }
            }
        }
        if p_ok {
            for (&a, &q) in phi.args.iter().zip(&ctx.p.blocks[pb].preds) {
                if ctx.index[q] == usize::MAX {
                    continue;
                }
                let (a_ok, a_cyc) = value_is_group_uniform(ctx, a, memo, depth - 1);
                if !a_ok {
                    p_ok = false;
                    break;
                }
                p_cyc |= a_cyc;
            }
        }
        (p_ok, p_cyc)
    } else if let Some(&db) = ctx.fixed.def_block.get(&v) {
        if let Some((di, inst)) = ctx.p.blocks[db]
            .insts
            .iter()
            .enumerate()
            .find(|(_, inst)| inst.writes.iter().any(|w| w.1 == v))
        {
            let name = inst.name();
            let reg_ok = inst.writes.iter().any(|&(r, w)| {
                w == v
                    && matches!(
                        r,
                        Reg::Scc
                            | Reg::V(_)
                            | Reg::S(0..=105)
                            | Reg::S(108..=123)
                            | Reg::S(crate::ir::M0)
                            | Reg::S(crate::ir::PARKED..=u8::MAX)
                    )
            });
            let mut i_ok = reg_ok;
            let mut i_cyc = false;
            if i_ok && let Some(g) = ctx.st.guards[db][di] {
                let (g_ok, g_cyc) = bool_is_group_uniform(ctx, g, memo, depth - 1);
                i_ok = g_ok;
                i_cyc |= g_cyc;
            }
            let check_old_dst = |memo: &mut MeshUniformMemo, i_ok: &mut bool, i_cyc: &mut bool| {
                for &(wr, wv) in &inst.writes {
                    if wv == v
                        && matches!(wr, Reg::V(_))
                        && let Some(old) = inst.read(wr)
                    {
                        let (o_ok, o_cyc) = value_is_group_uniform(ctx, old, memo, depth - 1);
                        if !o_ok {
                            *i_ok = false;
                            return;
                        }
                        *i_cyc |= o_cyc;
                    }
                }
            };
            if i_ok {
                match &inst.fields {
                    Fields::Sop { src, .. } => {
                        if matches!(
                            name,
                            "s_getreg_b32" | "s_memtime" | "s_memrealtime" | "s_getpc_b64"
                        ) || src.iter().any(|o| matches!(*o, Operand::Const(251 | 252)))
                        {
                            i_ok = false;
                        } else {
                            for &(r, rv) in &inst.reads {
                                if matches!(
                                    r,
                                    Reg::V(_)
                                        | Reg::S(EXEC)
                                        | Reg::S(127)
                                        | Reg::S(crate::ir::VCC)
                                        | Reg::S(107)
                                ) {
                                    i_ok = false;
                                    break;
                                }
                                let (r_ok, r_cyc) =
                                    value_is_group_uniform(ctx, rv, memo, depth - 1);
                                if !r_ok {
                                    i_ok = false;
                                    break;
                                }
                                i_cyc |= r_cyc;
                            }
                        }
                    }
                    Fields::Smem { base, soffset, .. } => {
                        if ctx.res.waterfall.loads.contains(&(db, di))
                            || !(name.starts_with("s_load_") || name.starts_with("s_buffer_load_"))
                        {
                            i_ok = false;
                        } else {
                            for op in [base, soffset] {
                                let (o_ok, o_cyc) =
                                    operand_is_group_uniform(ctx, inst, op, memo, depth - 1);
                                if !o_ok {
                                    i_ok = false;
                                    break;
                                }
                                i_cyc |= o_cyc;
                            }
                        }
                    }
                    Fields::Valu(valu) => {
                        if valu.dpp.is_some() || valu.sdwa.is_some() {
                            i_ok = false;
                        } else if name == "v_readfirstlane_b32" {
                            if ctx.res.waterfall.reads.contains(&v) {
                                i_ok = false;
                            } else if let Some(src0) = valu.src.first() {
                                let (o_ok, o_cyc) =
                                    operand_is_group_uniform(ctx, inst, src0, memo, depth - 1);
                                i_ok = o_ok;
                                i_cyc |= o_cyc;
                            } else {
                                i_ok = false;
                            }
                        } else if name == "v_cndmask_b32" || name.contains("_co_ci_") {
                            if valu.src.len() < 3 {
                                i_ok = false;
                            } else {
                                for op in &valu.src[..2] {
                                    let (o_ok, o_cyc) =
                                        operand_is_group_uniform(ctx, inst, op, memo, depth - 1);
                                    if !o_ok {
                                        i_ok = false;
                                        break;
                                    }
                                    i_cyc |= o_cyc;
                                }
                                if i_ok {
                                    let (m_ok, m_cyc) = mask_op_is_group_uniform(
                                        ctx,
                                        inst,
                                        &valu.src[2],
                                        memo,
                                        depth - 1,
                                    );
                                    i_ok = m_ok;
                                    i_cyc |= m_cyc;
                                }
                                if i_ok
                                    && (ctx.st.guards[db][di].is_some()
                                        || super::super::made::partial(name))
                                {
                                    check_old_dst(memo, &mut i_ok, &mut i_cyc);
                                }
                            }
                        } else if name.starts_with("v_mbcnt")
                            || name.starts_with("v_interp_")
                            || name.starts_with("v_cmpx")
                            || name.contains("lane")
                            || name.contains("movrel")
                            || name.contains("dpp")
                            || name.contains("swizzle")
                            || name.contains("permute")
                            || name.starts_with("v_div_fmas_")
                        {
                            i_ok = false;
                        } else {
                            for op in &valu.src {
                                let (o_ok, o_cyc) =
                                    operand_is_group_uniform(ctx, inst, op, memo, depth - 1);
                                if !o_ok {
                                    i_ok = false;
                                    break;
                                }
                                i_cyc |= o_cyc;
                            }
                            if i_ok
                                && (ctx.st.guards[db][di].is_some()
                                    || super::super::made::partial(name)
                                    || name.contains("mac_")
                                    || (name.starts_with("v_dot") && name.contains("c_"))
                                    || name == "v_swap_b32")
                            {
                                check_old_dst(memo, &mut i_ok, &mut i_cyc);
                            }
                        }
                    }
                    Fields::Buffer {
                        addr,
                        rsrc,
                        soffset,
                        offen,
                        idxen,
                        lds,
                        tfe,
                        ..
                    } => {
                        if *lds
                            || *tfe
                            || ctx.res.waterfall.loads.contains(&(db, di))
                            || !(name.starts_with("buffer_load_")
                                || name.starts_with("tbuffer_load_"))
                        {
                            i_ok = false;
                        } else {
                            for op in [rsrc, soffset] {
                                let (o_ok, o_cyc) =
                                    operand_is_group_uniform(ctx, inst, op, memo, depth - 1);
                                if !o_ok {
                                    i_ok = false;
                                    break;
                                }
                                i_cyc |= o_cyc;
                            }
                            if i_ok && (*offen || *idxen) {
                                let (o_ok, o_cyc) =
                                    operand_is_group_uniform(ctx, inst, addr, memo, depth - 1);
                                i_ok = o_ok;
                                i_cyc |= o_cyc;
                            }
                            if i_ok
                                && (ctx.st.guards[db][di].is_some()
                                    || super::super::made::partial(name))
                            {
                                check_old_dst(memo, &mut i_ok, &mut i_cyc);
                            }
                        }
                    }
                    Fields::Flat {
                        addr, saddr, lds, ..
                    } => {
                        if *lds
                            || ctx.res.waterfall.loads.contains(&(db, di))
                            || !name.starts_with("global_load_")
                        {
                            i_ok = false;
                        } else {
                            for op in [addr, saddr].into_iter().flatten() {
                                let (o_ok, o_cyc) =
                                    operand_is_group_uniform(ctx, inst, op, memo, depth - 1);
                                if !o_ok {
                                    i_ok = false;
                                    break;
                                }
                                i_cyc |= o_cyc;
                            }
                            if i_ok
                                && (ctx.st.guards[db][di].is_some()
                                    || super::super::made::partial(name))
                            {
                                check_old_dst(memo, &mut i_ok, &mut i_cyc);
                            }
                        }
                    }
                    _ => i_ok = false,
                }
            }
            (i_ok, i_cyc)
        } else {
            (false, false)
        }
    } else {
        (false, false)
    };
    memo.visiting_val.remove(&v);
    if !ok || !cyclic {
        memo.vals.insert(v, ok);
    }
    (ok, cyclic)
}

fn branch_is_group_uniform(
    ctx: &MeshUniformCtx<'_>,
    d: usize,
    memo: &mut MeshUniformMemo,
    depth: u32,
) -> (bool, bool) {
    if depth == 0 || ctx.st.wide.contains(&d) {
        return (false, false);
    }
    if let Some(&cached) = memo.branches.get(&d) {
        return (cached, false);
    }
    if !memo.visiting_branch.insert(d) {
        return (true, true);
    }
    let (ok, cyclic) = match ctx.st.exits[d] {
        LaneExit::Branch { when, .. } => bool_is_group_uniform(ctx, when, memo, depth - 1),
        _ => (false, false),
    };
    memo.visiting_branch.remove(&d);
    if !ok || !cyclic {
        memo.branches.insert(d, ok);
    }
    (ok, cyclic)
}

/// Evaluates `b` under a fixed truth assignment `assign` for `atoms`.
fn eval_bool_assign(st: &Structured, b: Bool, atoms: &[Atom], assign: u32) -> bool {
    let mut cur = b;
    loop {
        if cur == Bool::FALSE {
            return false;
        }
        if cur == Bool::TRUE {
            return true;
        }
        let Some((atom, lo, hi)) = st.bools.node(cur) else {
            return false;
        };
        let pos = atoms
            .iter()
            .position(|&a| a == atom)
            .expect("atom in support");
        cur = if (assign >> pos) & 1 != 0 { hi } else { lo };
    }
}

/// Returns `true` if a mesh shader contains ANY external memory write, atomic,
/// or non-alloc `s_sendmsg` / `s_sendmsghalt` anywhere in the program.
/// (`Fields::Ds` LDS writes are threadgroup-local and discarded on `ret void`.)
fn mesh_has_external_side_effects(p: &Program) -> bool {
    p.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        let name = inst.name();
        match &inst.fields {
            Fields::Buffer { .. }
            | Fields::Image { .. }
            | Fields::Flat { .. }
            | Fields::Smem { .. } => {
                let is_pure_read_or_cache = name.starts_with("buffer_load")
                    || name.starts_with("tbuffer_load")
                    || name.starts_with("image_load")
                    || name.starts_with("image_sample")
                    || name.starts_with("image_gather")
                    || name.starts_with("image_get")
                    || name.starts_with("image_bvh")
                    || name.starts_with("global_load")
                    || name.starts_with("flat_load")
                    || name.starts_with("scratch_load")
                    || name.starts_with("s_load")
                    || name.starts_with("s_buffer_load")
                    || name.starts_with("s_memtime")
                    || name.starts_with("s_memrealtime")
                    || name.starts_with("s_dcache")
                    || name.starts_with("s_gl1")
                    || name.starts_with("s_atc");
                !is_pure_read_or_cache
                    || name.contains("store")
                    || name.contains("atomic")
                    || name.contains("cmpswap")
            }
            Fields::Sopp { imm } => {
                (name == "s_sendmsg" && (imm & 0xF) != GS_ALLOC_REQ && (imm & 0xF) != 0)
                    || name == "s_sendmsghalt"
            }
            _ => false,
        }
    })
}

const MAX_MESH_CONE_DEPTH: u8 = 8;
const MAX_MESH_CONE_OPS: usize = 16;

struct MeshConeBuilder<'a> {
    p: &'a Program,
    st: &'a Structured,
    res: &'a Resources,
    bad: &'a HashMap<Value, Why>,
    fixed: &'a Fixed<'a>,
    all: &'a [bool],
    exprs: Vec<MeshExprNode>,
    bools: Vec<MeshBoolNode>,
    val_memo: HashMap<Value, usize>,
    bool_memo: HashMap<Bool, usize>,
    atom_memo: HashMap<Atom, usize>,
    visiting: HashSet<Value>,
    ops: usize,
}

impl<'a> MeshConeBuilder<'a> {
    fn new(
        p: &'a Program,
        st: &'a Structured,
        res: &'a Resources,
        bad: &'a HashMap<Value, Why>,
        fixed: &'a Fixed<'a>,
        all: &'a [bool],
    ) -> Self {
        MeshConeBuilder {
            p,
            st,
            res,
            bad,
            fixed,
            all,
            exprs: Vec::new(),
            bools: Vec::new(),
            val_memo: HashMap::new(),
            bool_memo: HashMap::new(),
            atom_memo: HashMap::new(),
            visiting: HashSet::new(),
            ops: 0,
        }
    }

    fn push_expr(&mut self, node: MeshExprNode) -> usize {
        let id = self.exprs.len();
        self.exprs.push(node);
        id
    }

    fn push_bool(&mut self, node: MeshBoolNode) -> usize {
        let id = self.bools.len();
        self.bools.push(node);
        id
    }

    fn def_inst(&self, v: Value) -> Option<(usize, usize, &'a Inst)> {
        if self.fixed.phi_at.contains_key(&v) {
            return None;
        }
        let &b = self.fixed.def_block.get(&v)?;
        self.p.blocks[b]
            .insts
            .iter()
            .enumerate()
            .find(|(_, inst)| inst.writes.iter().any(|w| w.1 == v))
            .map(|(i, inst)| (b, i, inst))
    }

    fn const_op(op: &Operand) -> Option<u32> {
        match *op {
            Operand::Const(k) => crate::resource::inline(k),
            Operand::Literal(lit) => Some(lit),
            Operand::Scalar { code: NULL, .. } => Some(0),
            _ => None,
        }
    }

    fn operand_to_expr(&mut self, inst: &Inst, op: &Operand, depth: u8) -> Option<usize> {
        if let Some(k) = Self::const_op(op) {
            return Some(self.push_expr(MeshExprNode::Const(k)));
        }
        match *op {
            Operand::Scalar { code, .. }
                if code != EXEC
                    && code != EXEC + 1
                    && code != crate::ir::VCC
                    && code != crate::ir::VCC + 1 =>
            {
                let rv = inst.read(Reg::S(code))?;
                self.build_val(rv, depth)
            }
            Operand::Vector { reg, .. } => {
                let rv = inst.read(Reg::V(reg))?;
                self.build_val(rv, depth)
            }
            _ => None,
        }
    }

    fn build_src(&mut self, src: MeshCountSrc) -> Option<usize> {
        match src {
            MeshCountSrc::Const(k) => Some(self.push_expr(MeshExprNode::Const(k))),
            MeshCountSrc::Value(v) => self.build_val(v, 0),
            MeshCountSrc::Packed { m0, shift } => {
                let inner = self.build_val(m0, 0)?;
                Some(self.push_expr(MeshExprNode::Packed { inner, shift }))
            }
        }
    }

    fn build_val(&mut self, v: Value, depth: u8) -> Option<usize> {
        if let Some(&id) = self.val_memo.get(&v) {
            return Some(id);
        }
        if self.bad.contains_key(&v)
            || self.st.masks.contains_key(&v)
            || self.st.highs.contains_key(&v)
        {
            return None;
        }
        if depth < MAX_MESH_CONE_DEPTH && self.ops < MAX_MESH_CONE_OPS && self.visiting.insert(v) {
            let saved_ops = self.ops;
            let expanded = self.try_expand_val(v, depth);
            self.visiting.remove(&v);
            if let Some(id) = expanded {
                self.val_memo.insert(v, id);
                return Some(id);
            }
            self.ops = saved_ops;
        }
        let id = self.push_expr(MeshExprNode::Leaf(v));
        self.val_memo.insert(v, id);
        Some(id)
    }

    fn try_expand_val(&mut self, v: Value, depth: u8) -> Option<usize> {
        let (db, di, inst) = self.def_inst(v)?;
        if self.st.guards[db][di].is_some() {
            return None;
        }
        let is_data_dst = inst.writes.iter().any(|&(r, w)| {
            w == v
                && match r {
                    Reg::V(_) => true,
                    Reg::S(c) => {
                        c != EXEC && c != EXEC + 1 && c != crate::ir::VCC && c != crate::ir::VCC + 1
                    }
                    Reg::Scc => false,
                }
        });
        if !is_data_dst {
            return None;
        }
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, imm, .. } => match name {
                "s_mov_b32" if src.len() == 1 => self.operand_to_expr(inst, &src[0], depth + 1),
                "s_movk_i32" => {
                    let k = i32::from((*imm)? as i16) as u32;
                    Some(self.push_expr(MeshExprNode::Const(k)))
                }
                "s_addk_i32" if src.len() == 1 => {
                    let k = i32::from((*imm)? as i16) as u32;
                    if self.ops >= MAX_MESH_CONE_OPS {
                        return None;
                    }
                    self.ops += 1;
                    let a = self.operand_to_expr(inst, &src[0], depth + 1)?;
                    let b = self.push_expr(MeshExprNode::Const(k));
                    Some(self.push_expr(MeshExprNode::Bin(Bin::Add, a, b)))
                }
                "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_and_b32"
                | "s_or_b32" | "s_xor_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_min_u32"
                | "s_max_u32" | "s_bfe_u32"
                    if src.len() == 2 =>
                {
                    if self.ops >= MAX_MESH_CONE_OPS {
                        return None;
                    }
                    self.ops += 1;
                    let a = self.operand_to_expr(inst, &src[0], depth + 1)?;
                    let b = self.operand_to_expr(inst, &src[1], depth + 1)?;
                    let node = match name {
                        "s_add_u32" | "s_add_i32" => MeshExprNode::Bin(Bin::Add, a, b),
                        "s_sub_u32" | "s_sub_i32" => MeshExprNode::Bin(Bin::Sub, a, b),
                        "s_and_b32" => MeshExprNode::Bin(Bin::And, a, b),
                        "s_or_b32" => MeshExprNode::Bin(Bin::Or, a, b),
                        "s_xor_b32" => MeshExprNode::Bin(Bin::Xor, a, b),
                        "s_lshl_b32" => MeshExprNode::Shift(Bin::Shl, a, b),
                        "s_lshr_b32" => MeshExprNode::Shift(Bin::LShr, a, b),
                        "s_min_u32" => MeshExprNode::MinU32(a, b),
                        "s_max_u32" => MeshExprNode::MaxU32(a, b),
                        "s_bfe_u32" => MeshExprNode::SBfeU32(a, b),
                        _ => unreachable!(),
                    };
                    Some(self.push_expr(node))
                }
                "s_cselect_b32" if src.len() == 2 => {
                    if self.ops >= MAX_MESH_CONE_OPS {
                        return None;
                    }
                    self.ops += 1;
                    let scc_v = inst.read(Reg::Scc)?;
                    let cond = self.build_atom(Atom::Uniform(scc_v), depth + 1)?;
                    let a = self.operand_to_expr(inst, &src[0], depth + 1)?;
                    let b = self.operand_to_expr(inst, &src[1], depth + 1)?;
                    Some(self.push_expr(MeshExprNode::Select(cond, a, b)))
                }
                _ => None,
            },
            Fields::Valu(valu)
                if valu.dpp.is_none()
                    && valu.sdwa.is_none()
                    && valu.abs == 0
                    && valu.neg == 0
                    && !valu.clamp
                    && valu.omod == 0
                    && valu.opsel == 0 =>
            {
                match name {
                    "v_mov_b32" if valu.src.len() == 1 => {
                        self.operand_to_expr(inst, &valu.src[0], depth + 1)
                    }
                    "v_add_nc_u32" | "v_sub_nc_u32" | "v_and_b32" | "v_or_b32"
                    | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_min_u32" | "v_max_u32"
                        if valu.src.len() == 2 =>
                    {
                        if self.ops >= MAX_MESH_CONE_OPS {
                            return None;
                        }
                        self.ops += 1;
                        let a = self.operand_to_expr(inst, &valu.src[0], depth + 1)?;
                        let b = self.operand_to_expr(inst, &valu.src[1], depth + 1)?;
                        let node = match name {
                            "v_add_nc_u32" => MeshExprNode::Bin(Bin::Add, a, b),
                            "v_sub_nc_u32" => MeshExprNode::Bin(Bin::Sub, a, b),
                            "v_and_b32" => MeshExprNode::Bin(Bin::And, a, b),
                            "v_or_b32" => MeshExprNode::Bin(Bin::Or, a, b),
                            "v_lshlrev_b32" => MeshExprNode::Shift(Bin::Shl, b, a),
                            "v_lshrrev_b32" => MeshExprNode::Shift(Bin::LShr, b, a),
                            "v_min_u32" => MeshExprNode::MinU32(a, b),
                            "v_max_u32" => MeshExprNode::MaxU32(a, b),
                            _ => unreachable!(),
                        };
                        Some(self.push_expr(node))
                    }
                    "v_cndmask_b32" if valu.src.len() >= 3 => {
                        if self.ops >= MAX_MESH_CONE_OPS {
                            return None;
                        }
                        self.ops += 1;
                        let Operand::Scalar { code, .. } = valu.src[2] else {
                            return None;
                        };
                        let mask_v = inst.read(Reg::S(code))?;
                        let &mask_b = self.st.masks.get(&mask_v)?;
                        let cond = self.build_bool(mask_b, depth + 1)?;
                        let a = self.operand_to_expr(inst, &valu.src[0], depth + 1)?;
                        let b = self.operand_to_expr(inst, &valu.src[1], depth + 1)?;
                        // `v_cndmask_b32 dst, src0, src1, mask`: `mask ? src1 : src0`.
                        Some(self.push_expr(MeshExprNode::Select(cond, b, a)))
                    }
                    "v_readfirstlane_b32"
                        if self.all[db]
                            && !valu.src.is_empty()
                            && !self.res.waterfall.reads.contains(&v) =>
                    {
                        if self.ops >= MAX_MESH_CONE_OPS {
                            return None;
                        }
                        self.ops += 1;
                        let a = self.operand_to_expr(inst, &valu.src[0], depth + 1)?;
                        Some(self.push_expr(MeshExprNode::ReadFirstLane(a)))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn build_bool(&mut self, b: Bool, depth: u8) -> Option<usize> {
        if b == Bool::FALSE {
            return Some(self.push_bool(MeshBoolNode::Const(false)));
        }
        if b == Bool::TRUE {
            return Some(self.push_bool(MeshBoolNode::Const(true)));
        }
        if let Some(&id) = self.bool_memo.get(&b) {
            return Some(id);
        }
        let (atom, lo, hi) = self.st.bools.node(b)?;
        let cond = self.build_atom(atom, depth)?;
        if (lo, hi) == (Bool::FALSE, Bool::TRUE) {
            self.bool_memo.insert(b, cond);
            return Some(cond);
        }
        if self.ops >= MAX_MESH_CONE_OPS {
            return None;
        }
        self.ops += 1;
        let lo_id = self.build_bool(lo, depth)?;
        let hi_id = self.build_bool(hi, depth)?;
        let id = self.push_bool(MeshBoolNode::Ite(cond, lo_id, hi_id));
        self.bool_memo.insert(b, id);
        Some(id)
    }

    fn build_atom(&mut self, atom: Atom, depth: u8) -> Option<usize> {
        if let Some(&id) = self.atom_memo.get(&atom) {
            return Some(id);
        }
        let id = match atom {
            Atom::Uniform(u) => {
                if self.bad.contains_key(&u) {
                    return None;
                }
                let mut expanded = None;
                if depth < MAX_MESH_CONE_DEPTH
                    && self.ops < MAX_MESH_CONE_OPS
                    && let Some((db, di, inst)) = self.def_inst(u)
                    && self.st.guards[db][di].is_none()
                    && inst.write(Reg::Scc) == Some(u)
                    && let Fields::Sop { src, imm, .. } = &inst.fields
                {
                    let name = inst.name();
                    if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_"))
                        && (op.ends_with("_u32") || op.ends_with("_i32"))
                    {
                        let signed = op.ends_with("_i32");
                        let cmp_pred = match &op[..2] {
                            "eq" => Some(pred::EQ),
                            "lg" => Some(pred::NE),
                            "gt" if signed => Some(pred::SGT),
                            "ge" if signed => Some(pred::SGE),
                            "lt" if signed => Some(pred::SLT),
                            "le" if signed => Some(pred::SLE),
                            "gt" => Some(pred::IUGT),
                            "ge" => Some(pred::IUGE),
                            "lt" => Some(pred::IULT),
                            "le" => Some(pred::IULE),
                            _ => None,
                        };
                        if let Some(p) = cmp_pred {
                            let saved_ops = self.ops;
                            self.ops += 1;
                            let pair = if name.starts_with("s_cmpk_") {
                                if src.len() == 1 {
                                    let b_val = if signed {
                                        i32::from(imm.unwrap_or(0) as i16) as u32
                                    } else {
                                        u32::from(imm.unwrap_or(0))
                                    };
                                    self.operand_to_expr(inst, &src[0], depth + 1).map(|a| {
                                        let b = self.push_expr(MeshExprNode::Const(b_val));
                                        (a, b)
                                    })
                                } else {
                                    None
                                }
                            } else if src.len() == 2 {
                                self.operand_to_expr(inst, &src[0], depth + 1)
                                    .and_then(|a| {
                                        self.operand_to_expr(inst, &src[1], depth + 1)
                                            .map(|b| (a, b))
                                    })
                            } else {
                                None
                            };
                            if let Some((a, b)) = pair {
                                expanded = Some(self.push_bool(MeshBoolNode::Cmp(p, a, b)));
                            } else {
                                self.ops = saved_ops;
                            }
                        }
                    }
                }
                expanded.unwrap_or_else(|| self.push_bool(MeshBoolNode::AtomLeaf(atom)))
            }
            Atom::Lane(lv) => {
                if self.bad.contains_key(&lv) {
                    return None;
                }
                // A DPP compare cannot be answered by `atom()` either
                // (the `lane_fail` it records): refuse the cone here so
                // the static prologue fallback runs instead of a fatal.
                if let Some((_, _, inst)) = self.def_inst(lv)
                    && let Fields::Valu(valu) = &inst.fields
                    && inst.name().starts_with("v_cmp_")
                    && valu.dpp.is_some()
                {
                    return None;
                }
                let mut expanded = None;
                if depth < MAX_MESH_CONE_DEPTH
                    && self.ops < MAX_MESH_CONE_OPS
                    && let Some((db, di, inst)) = self.def_inst(lv)
                    && self.st.guards[db][di].is_none()
                    && let Fields::Valu(valu) = &inst.fields
                    && valu.dpp.is_none()
                    && valu.sdwa.is_none()
                    && valu.abs == 0
                    && valu.neg == 0
                    && valu.opsel == 0
                    && valu.src.len() == 2
                    && let Some(rest) = inst.name().strip_prefix("v_cmp_")
                    && let Some((op, ty)) = rest.rsplit_once('_')
                    && matches!(ty, "u32" | "i32")
                {
                    let signed = ty == "i32";
                    let cmp_pred = match op {
                        "eq" => Some(pred::EQ),
                        "ne" | "lg" => Some(pred::NE),
                        "lt" if signed => Some(pred::SLT),
                        "le" if signed => Some(pred::SLE),
                        "gt" if signed => Some(pred::SGT),
                        "ge" if signed => Some(pred::SGE),
                        "lt" => Some(pred::IULT),
                        "le" => Some(pred::IULE),
                        "gt" => Some(pred::IUGT),
                        "ge" => Some(pred::IUGE),
                        _ => None,
                    };
                    if let Some(p) = cmp_pred {
                        let saved_ops = self.ops;
                        self.ops += 1;
                        let pair = self
                            .operand_to_expr(inst, &valu.src[0], depth + 1)
                            .and_then(|a| {
                                self.operand_to_expr(inst, &valu.src[1], depth + 1)
                                    .map(|b| (a, b))
                            });
                        if let Some((a, b)) = pair {
                            expanded = Some(self.push_bool(MeshBoolNode::Cmp(p, a, b)));
                        } else {
                            self.ops = saved_ops;
                        }
                    }
                }
                expanded.unwrap_or_else(|| self.push_bool(MeshBoolNode::AtomLeaf(atom)))
            }
            Atom::Phi(pv) => {
                if self.bad.contains_key(&pv) {
                    return None;
                }
                self.push_bool(MeshBoolNode::AtomLeaf(atom))
            }
            // `atom()` cannot answer a constant lane mask without
            // console lanes (mesh has none): refuse the cone instead of
            // failing the whole shader at emit.
            Atom::Constant(_) => return None,
            Atom::Quad(_) | Atom::QuadLive(_) | Atom::Opaque(..) => return None,
        };
        self.atom_memo.insert(atom, id);
        Some(id)
    }

    fn finish(self, verts: usize, prims: usize, oob: Option<usize>) -> MeshCone {
        let mut seen_e = vec![false; self.exprs.len()];
        let mut seen_b = vec![false; self.bools.len()];
        let mut e_stack = vec![verts, prims];
        let mut b_stack: Vec<usize> = oob.into_iter().collect();
        let mut leaves = Vec::new();
        let mut seen_leaves: HashSet<Value> = HashSet::new();
        let mut push_leaf = |v: Value| {
            if seen_leaves.insert(v) {
                leaves.push(v);
            }
        };
        while !e_stack.is_empty() || !b_stack.is_empty() {
            while let Some(ei) = e_stack.pop() {
                if seen_e[ei] {
                    continue;
                }
                seen_e[ei] = true;
                match self.exprs[ei] {
                    MeshExprNode::Const(_) => {}
                    MeshExprNode::Leaf(v) => push_leaf(v),
                    MeshExprNode::Packed { inner, .. } | MeshExprNode::ReadFirstLane(inner) => {
                        e_stack.push(inner);
                    }
                    MeshExprNode::Bin(_, a, b)
                    | MeshExprNode::Shift(_, a, b)
                    | MeshExprNode::MinU32(a, b)
                    | MeshExprNode::MaxU32(a, b)
                    | MeshExprNode::SBfeU32(a, b) => {
                        e_stack.push(a);
                        e_stack.push(b);
                    }
                    MeshExprNode::Select(c, a, b) => {
                        b_stack.push(c);
                        e_stack.push(a);
                        e_stack.push(b);
                    }
                }
            }
            while let Some(bi) = b_stack.pop() {
                if seen_b[bi] {
                    continue;
                }
                seen_b[bi] = true;
                match self.bools[bi] {
                    MeshBoolNode::Const(_) => {}
                    MeshBoolNode::AtomLeaf(atom) => {
                        for v in atom.values() {
                            push_leaf(v);
                        }
                    }
                    MeshBoolNode::BoolLeaf(b) => {
                        for atom in self.st.bools.support(b) {
                            for v in atom.values() {
                                push_leaf(v);
                            }
                        }
                    }
                    MeshBoolNode::Cmp(_, a, b) => {
                        e_stack.push(a);
                        e_stack.push(b);
                    }
                    MeshBoolNode::Ite(c, lo, hi) => {
                        b_stack.push(c);
                        b_stack.push(lo);
                        b_stack.push(hi);
                    }
                }
            }
        }
        MeshCone {
            exprs: self.exprs,
            bools: self.bools,
            verts,
            prims,
            oob,
            leaves,
        }
    }
}

/// Statically verifies whether a mesh shader qualifies for M1 deferred dynamic
/// `SetMeshOutputCounts(out_v, out_p)` and hoists it to the earliest legal
/// `all_lanes` non-loop, non-branch-region site where its pure count cone is ready.
/// Returns `None` (falling back to static `mesh_prologue`) if ANY guardrail fails.
#[allow(clippy::too_many_arguments)]
pub(super) fn find_mesh_alloc(
    p: &Program,
    st: &Structured,
    io: &Io,
    res: &Resources,
    bad: &HashMap<Value, Why>,
    fixed: &Fixed<'_>,
    order: &[usize],
    index: &[usize],
    idom: &[usize],
    wave64: bool,
    threads: u32,
    max_primitives: u32,
    lds_dwords: u32,
) -> Option<MeshAllocPlan> {
    if !fixed.left.is_empty() {
        return None;
    }
    let mut alloc_sites = Vec::new();
    let mut end_blocks = Vec::new();
    let mut exp_sites = Vec::new();
    for &b in order {
        if matches!(p.blocks[b].exit, Exit::Indirect) || matches!(st.exits[b], LaneExit::Indirect) {
            return None;
        }
        if matches!(p.blocks[b].exit, Exit::End) || matches!(st.exits[b], LaneExit::End) {
            end_blocks.push(b);
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "s_sendmsg"
                && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
            {
                alloc_sites.push((b, i));
            }
            if matches!(inst.fields, Fields::Exp { .. }) {
                exp_sites.push((b, i));
            }
        }
    }
    // Guardrail 1: require EXACTLY ONE `GS_ALLOC_REQ` and at least one exit.
    let [(alloc_blk, alloc_idx)] = alloc_sites[..] else {
        return None;
    };
    if end_blocks.is_empty() {
        return None;
    }
    let dominates = |a: usize, mut b: usize| -> bool {
        loop {
            if b == a {
                return true;
            }
            if idom[b] == b || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        }
    };
    let alloc_blk_valid = end_blocks.iter().all(|&e| dominates(alloc_blk, e))
        && exp_sites
            .iter()
            .all(|&(eb, ei)| dominates(alloc_blk, eb) && (eb != alloc_blk || ei > alloc_idx));
    let alloc_at = if alloc_blk_valid {
        (alloc_blk, Some(alloc_idx))
    } else {
        let dom = idom[alloc_blk];
        if dom == alloc_blk || dom == usize::MAX {
            return None;
        }
        let dom_valid = end_blocks.iter().all(|&e| dominates(dom, e))
            && exp_sites
                .iter()
                .all(|&(eb, _)| eb != dom && dominates(dom, eb));
        if !dom_valid {
            return None;
        }
        (dom, None)
    };
    let (alloc_site, alloc_before_inst) = alloc_at;
    let in_loop = |target: usize| -> bool {
        let mut seen = vec![false; p.blocks.len()];
        let mut stack = Vec::new();
        let push_succs = |u: usize, stack: &mut Vec<usize>| {
            for s in p.blocks[u].exit.successors() {
                stack.push(s);
            }
            match st.exits[u] {
                LaneExit::Jump(t) => stack.push(t),
                LaneExit::Branch {
                    taken, not_taken, ..
                } => {
                    stack.push(taken);
                    stack.push(not_taken);
                }
                _ => {}
            }
        };
        push_succs(target, &mut stack);
        while let Some(u) = stack.pop() {
            if u == target {
                return true;
            }
            if seen[u] {
                continue;
            }
            seen[u] = true;
            push_succs(u, &mut stack);
        }
        false
    };
    // Verify `alloc_site` is NOT inside any loop (cannot reach itself).
    if in_loop(alloc_site) {
        return None;
    }
    // Verify `alloc_site` runs unconditionally for every thread in the group.
    let all = fixed.whole_blocks(st)?;
    if !all[alloc_site] {
        return None;
    }
    if let Some(idx) = alloc_before_inst
        && st.guards[alloc_site][idx].is_some()
    {
        return None;
    }
    let all_branches = branch_regions(st, true)?;
    if all_branches.iter().any(|(_, reg)| reg[alloc_site]) {
        return None;
    }
    // Extract `(verts, prims)` from `s_sendmsg(GS_ALLOC_REQ)`'s `m0` input.
    let m0_val = p.blocks[alloc_blk].insts[alloc_idx].read(Reg::S(crate::ir::M0))?;
    let def_inst = |v: Value| -> Option<(usize, usize, &Inst)> {
        if fixed.phi_at.contains_key(&v) {
            return None;
        }
        let &b = fixed.def_block.get(&v)?;
        p.blocks[b]
            .insts
            .iter()
            .enumerate()
            .find(|(_, inst)| inst.writes.iter().any(|w| w.1 == v))
            .map(|(i, inst)| (b, i, inst))
    };
    let const_op = |op: &Operand| -> Option<u32> {
        match op {
            Operand::Const(k) => crate::resource::inline(*k),
            Operand::Literal(lit) => Some(*lit),
            Operand::Scalar { code: NULL, .. } => Some(0),
            _ => None,
        }
    };
    let peel_mov = |mut v: Value| -> MeshCountSrc {
        for _ in 0..4 {
            let Some((_, _, inst)) = def_inst(v) else {
                break;
            };
            match (&inst.fields, inst.name()) {
                (Fields::Sop { src, .. }, "s_mov_b32") if src.len() == 1 => {
                    if let Some(k) = const_op(&src[0]) {
                        return MeshCountSrc::Const(k);
                    }
                    if let Operand::Scalar { code, .. } = src[0]
                        && let Some(prev) = inst.read(Reg::S(code))
                    {
                        v = prev;
                        continue;
                    }
                    break;
                }
                (Fields::Valu(valu), "v_mov_b32")
                    if valu.src.len() == 1 && valu.dpp.is_none() && valu.sdwa.is_none() =>
                {
                    if let Some(k) = const_op(&valu.src[0]) {
                        return MeshCountSrc::Const(k);
                    }
                    match valu.src[0] {
                        Operand::Scalar { code, .. } => {
                            if let Some(prev) = inst.read(Reg::S(code)) {
                                v = prev;
                                continue;
                            }
                        }
                        Operand::Vector { reg, .. } => {
                            if let Some(prev) = inst.read(Reg::V(reg)) {
                                v = prev;
                                continue;
                            }
                        }
                        _ => {}
                    }
                    break;
                }
                (Fields::Sop { imm: Some(k), .. }, "s_movk_i32") => {
                    return MeshCountSrc::Const(i32::from(*k as i16) as u32);
                }
                _ => break,
            }
        }
        MeshCountSrc::Value(v)
    };
    let src_of_op = |inst: &Inst, op: &Operand| -> Option<MeshCountSrc> {
        if let Some(k) = const_op(op) {
            return Some(MeshCountSrc::Const(k));
        }
        match *op {
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map(peel_mov),
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(peel_mov),
            _ => None,
        }
    };
    let extract_shl12 = |src: MeshCountSrc| -> Option<MeshCountSrc> {
        match src {
            MeshCountSrc::Const(k) if k & 0xFFF == 0 => {
                Some(MeshCountSrc::Const((k >> 12) & 0x7FF))
            }
            MeshCountSrc::Value(v) => {
                let (_, _, inst) = def_inst(v)?;
                if inst.name() == "s_lshl_b32"
                    && let Fields::Sop { src: ops, .. } = &inst.fields
                    && ops.len() == 2
                    && const_op(&ops[1]) == Some(12)
                {
                    return src_of_op(inst, &ops[0]);
                }
                None
            }
            MeshCountSrc::Const(_) | MeshCountSrc::Packed { .. } => None,
        }
    };
    let (mut verts, mut prims) = match peel_mov(m0_val) {
        MeshCountSrc::Const(k) => (
            MeshCountSrc::Const(k & 0x7FF),
            MeshCountSrc::Const((k >> 12) & 0x7FF),
        ),
        MeshCountSrc::Value(packed) => {
            let mut decomposed = None;
            if let Some((_, _, inst)) = def_inst(packed) {
                if matches!(inst.name(), "s_or_b32" | "s_add_u32" | "s_add_i32")
                    && let Fields::Sop { src: ops, .. } = &inst.fields
                    && ops.len() == 2
                    && let (Some(a), Some(b)) = (src_of_op(inst, &ops[0]), src_of_op(inst, &ops[1]))
                {
                    if let Some(p_src) = extract_shl12(a) {
                        decomposed = Some((b, p_src));
                    } else if let Some(p_src) = extract_shl12(b) {
                        decomposed = Some((a, p_src));
                    }
                } else if let Some(p_src) = extract_shl12(MeshCountSrc::Value(packed)) {
                    decomposed = Some((MeshCountSrc::Const(0), p_src));
                }
            }
            match decomposed {
                Some(pair) => pair,
                None => (
                    MeshCountSrc::Packed {
                        m0: packed,
                        shift: 0,
                    },
                    MeshCountSrc::Packed {
                        m0: packed,
                        shift: 12,
                    },
                ),
            }
        }
        MeshCountSrc::Packed { .. } => unreachable!(),
    };
    let io_inputs: HashMap<Value, Input> = io.inputs.iter().copied().collect();
    let prog_inputs: HashMap<Value, Reg> = p.inputs.iter().map(|&(r, v)| (v, r)).collect();
    let val_available = |v: Value| -> bool {
        if bad.contains_key(&v) {
            return false;
        }
        if prog_inputs.contains_key(&v) {
            true
        } else if let Some(&db) = fixed.def_block.get(&v) {
            if db != alloc_site {
                dominates(db, alloc_site)
            } else {
                match alloc_before_inst {
                    None => true,
                    Some(idx) => {
                        fixed.phi_at.contains_key(&v)
                            || def_inst(v).is_some_and(|(_, di, _)| di < idx)
                    }
                }
            }
        } else {
            false
        }
    };
    let src_available = |src: MeshCountSrc| -> bool {
        match src {
            MeshCountSrc::Const(_) => true,
            MeshCountSrc::Value(v) | MeshCountSrc::Packed { m0: v, .. } => {
                !st.masks.contains_key(&v) && !st.highs.contains_key(&v) && val_available(v)
            }
        }
    };
    let bool_available = |b: Bool| -> bool {
        st.bools.support(b).iter().all(|atom| match *atom {
            Atom::Uniform(v) | Atom::Lane(v) | Atom::Phi(v) => val_available(v),
            Atom::Constant(_) => false,
            Atom::Quad(_) | Atom::QuadLive(_) | Atom::Opaque(..) => false,
        })
    };
    // Detect Xbox DXC's `oob` `(1, 1)` + null-prim (`0x80000000`) workaround:
    //   v_cndmask_b32 v_x, actual_x, 1, s_oob_mask
    //   v_readfirstlane_b32 s_x, v_x
    // When every `exp prim` is either a provably culled constant (bit 31 set)
    // or provably unreachable under `oob == true`, emitting `(0, 0)` on `oob`
    // is 100% semantically identical and avoids allocating even 1 vert/prim.
    let peel_oob_one = |src: MeshCountSrc| -> Option<(MeshCountSrc, Value)> {
        let MeshCountSrc::Value(sv) = src else {
            return None;
        };
        let (rb, ri, rf) = def_inst(sv)?;
        if rf.name() != "v_readfirstlane_b32" || st.guards[rb][ri].is_some() {
            return None;
        }
        let Fields::Valu(rf_v) = &rf.fields else {
            return None;
        };
        let Some(&Operand::Vector { reg, .. }) = rf_v.src.first() else {
            return None;
        };
        let vv = rf.read(Reg::V(reg))?;
        let (cb, ci, cm) = def_inst(vv)?;
        if cm.name() != "v_cndmask_b32" || st.guards[cb][ci].is_some() {
            return None;
        }
        let Fields::Valu(cm_v) = &cm.fields else {
            return None;
        };
        if cm_v.src.len() < 3 || const_op(&cm_v.src[1]) != Some(1) {
            return None;
        }
        let Operand::Scalar { code, .. } = cm_v.src[2] else {
            return None;
        };
        let mask_v = cm.read(Reg::S(code))?;
        let actual = src_of_op(cm, &cm_v.src[0])?;
        Some((actual, mask_v))
    };
    let is_culled_prim_const = |v: Value| -> bool {
        let Some((_, _, inst)) = def_inst(v) else {
            return false;
        };
        match (&inst.fields, inst.name()) {
            (Fields::Valu(valu), "v_bfrev_b32") if valu.src.len() == 1 => {
                const_op(&valu.src[0]).is_some_and(|k| k.reverse_bits() & 0x8000_0000 != 0)
            }
            (Fields::Valu(valu), "v_mov_b32") if valu.src.len() == 1 => {
                const_op(&valu.src[0]).is_some_and(|k| k & 0x8000_0000 != 0)
            }
            (Fields::Sop { src, .. }, "s_mov_b32") if src.len() == 1 => {
                const_op(&src[0]).is_some_and(|k| k & 0x8000_0000 != 0)
            }
            _ => false,
        }
    };
    let mut oob = None;
    if let (Some((actual_v, m1)), Some((actual_p, m2))) = (peel_oob_one(verts), peel_oob_one(prims))
        && m1 == m2
        && let Some(&oob_bool) = st.masks.get(&m1)
        && src_available(actual_v)
        && src_available(actual_p)
        && bool_available(oob_bool)
    {
        let oob_exports_zero = io
            .exports
            .iter()
            .filter(|e| e.target == Target::Primitive)
            .all(|e| {
                if e.values[0].is_some_and(is_culled_prim_const) {
                    return true;
                }
                let (eb, ei) = e.site;
                let mut conds = vec![(st.reach[eb], true), (oob_bool, true)];
                if let Some(g) = st.guards[eb][ei] {
                    conds.push((g, true));
                }
                !st.bools.meet(&conds)
            });
        if oob_exports_zero {
            verts = actual_v;
            prims = actual_p;
            oob = Some(oob_bool);
        }
    }
    if !src_available(verts) || !src_available(prims) || oob.is_some_and(|b| !bool_available(b)) {
        return None;
    }
    // Helper: proves `v` equals `flattenedThreadIdInGroup` (`0..threads - 1`).
    let wave_shift = if wave64 { 6u32 } else { 5u32 };
    let is_wave_idx = |v: Value| -> bool {
        let MeshCountSrc::Value(mut cur) = peel_mov(v) else {
            return false;
        };
        // Optional `s_and_b32(_, mask)` with `mask >= 0xF` after `s_lshr_b32(s3, 24)`.
        if let Some((_, _, inst)) = def_inst(cur)
            && inst.name() == "s_and_b32"
            && let Fields::Sop { src, .. } = &inst.fields
            && src.len() == 2
        {
            let other = if const_op(&src[0]).is_some_and(|m| m & 0xF == 0xF) {
                src_of_op(inst, &src[1])
            } else if const_op(&src[1]).is_some_and(|m| m & 0xF == 0xF) {
                src_of_op(inst, &src[0])
            } else {
                None
            };
            if let Some(MeshCountSrc::Value(nv)) = other {
                cur = nv;
            }
        }
        let Some((_, _, inst)) = def_inst(cur) else {
            return false;
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        if src.len() != 2 {
            return false;
        }
        let src0_is_wave_info = matches!(
            src_of_op(inst, &src[0]),
            Some(MeshCountSrc::Value(w)) if io_inputs.get(&w) == Some(&Input::MergedWaveInfo)
        );
        if !src0_is_wave_info {
            return false;
        }
        match inst.name() {
            "s_bfe_u32" => {
                const_op(&src[1]).is_some_and(|k| (k & 0x1F) == 24 && ((k >> 16) & 0x7F) >= 4)
            }
            "s_lshr_b32" => const_op(&src[1]) == Some(24),
            _ => false,
        }
    };
    let is_wave_base = |v: Value| -> bool {
        let MeshCountSrc::Value(cur) = peel_mov(v) else {
            return false;
        };
        let Some((_, _, inst)) = def_inst(cur) else {
            return false;
        };
        match (&inst.fields, inst.name()) {
            (Fields::Sop { src, .. }, "s_lshl_b32") if src.len() == 2 => {
                const_op(&src[1]) == Some(wave_shift)
                    && matches!(
                        src_of_op(inst, &src[0]),
                        Some(MeshCountSrc::Value(w)) if is_wave_idx(w)
                    )
            }
            (Fields::Valu(valu), "v_lshlrev_b32")
                if valu.src.len() == 2 && valu.dpp.is_none() && valu.sdwa.is_none() =>
            {
                const_op(&valu.src[0]) == Some(wave_shift)
                    && matches!(
                        src_of_op(inst, &valu.src[1]),
                        Some(MeshCountSrc::Value(w)) if is_wave_idx(w)
                    )
            }
            _ => false,
        }
    };
    // Returns `Some(acc_src)` if `v` is `lane_in_wave + acc_src`.
    let match_lane_plus = |v: Value| -> Option<MeshCountSrc> {
        let MeshCountSrc::Value(cur) = peel_mov(v) else {
            return None;
        };
        let (_, _, inst) = def_inst(cur)?;
        let Fields::Valu(valu) = &inst.fields else {
            return None;
        };
        if valu.dpp.is_some() || valu.sdwa.is_some() || valu.src.len() < 2 {
            return None;
        }
        if wave64 {
            if inst.name() != "v_mbcnt_hi_u32_b32" || const_op(&valu.src[0]) != Some(u32::MAX) {
                return None;
            }
            let MeshCountSrc::Value(lo_v) = src_of_op(inst, &valu.src[1])? else {
                return None;
            };
            let (_, _, lo) = def_inst(lo_v)?;
            let Fields::Valu(lo_valu) = &lo.fields else {
                return None;
            };
            if lo.name() != "v_mbcnt_lo_u32_b32"
                || lo_valu.dpp.is_some()
                || lo_valu.sdwa.is_some()
                || lo_valu.src.len() < 2
                || const_op(&lo_valu.src[0]) != Some(u32::MAX)
            {
                return None;
            }
            src_of_op(lo, &lo_valu.src[1])
        } else {
            if inst.name() != "v_mbcnt_lo_u32_b32" || const_op(&valu.src[0]) != Some(u32::MAX) {
                return None;
            }
            src_of_op(inst, &valu.src[1])
        }
    };
    let is_lane_zero_based =
        |v: Value| -> bool { matches!(match_lane_plus(v), Some(MeshCountSrc::Const(0))) };
    let is_mesh_thread = |v: Value| -> bool {
        let MeshCountSrc::Value(cur) = peel_mov(v) else {
            return false;
        };
        // Form B / Form C: `mbcnt(..., wave_base)` or single-wave `mbcnt(..., 0)`.
        if let Some(acc) = match_lane_plus(cur) {
            match acc {
                MeshCountSrc::Const(0) if threads <= (1u32 << wave_shift) => return true,
                MeshCountSrc::Value(w) if is_wave_base(w) => return true,
                _ => {}
            }
        }
        // Form A: `(wave_idx << wave_shift) + lane` or `wave_base + lane`.
        let Some((_, _, inst)) = def_inst(cur) else {
            return false;
        };
        let Fields::Valu(valu) = &inst.fields else {
            return false;
        };
        if valu.dpp.is_some() || valu.sdwa.is_some() {
            return false;
        }
        match inst.name() {
            "v_lshl_add_u32" | "v_lshl_or_b32" if valu.src.len() == 3 => {
                const_op(&valu.src[1]) == Some(wave_shift)
                    && matches!(
                        src_of_op(inst, &valu.src[0]),
                        Some(MeshCountSrc::Value(w)) if is_wave_idx(w)
                    )
                    && matches!(
                        src_of_op(inst, &valu.src[2]),
                        Some(MeshCountSrc::Value(l)) if is_lane_zero_based(l)
                    )
            }
            "v_mad_u32_u24" if valu.src.len() == 3 => {
                let ws = 1u32 << wave_shift;
                let mul_ok = (const_op(&valu.src[1]) == Some(ws)
                    && matches!(
                        src_of_op(inst, &valu.src[0]),
                        Some(MeshCountSrc::Value(w)) if is_wave_idx(w)
                    ))
                    || (const_op(&valu.src[0]) == Some(ws)
                        && matches!(
                            src_of_op(inst, &valu.src[1]),
                            Some(MeshCountSrc::Value(w)) if is_wave_idx(w)
                        ));
                mul_ok
                    && matches!(
                        src_of_op(inst, &valu.src[2]),
                        Some(MeshCountSrc::Value(l)) if is_lane_zero_based(l)
                    )
            }
            "v_add_nc_u32" | "v_or_b32" if valu.src.len() == 2 => {
                matches!(
                    (src_of_op(inst, &valu.src[0]), src_of_op(inst, &valu.src[1])),
                    (Some(MeshCountSrc::Value(a)), Some(MeshCountSrc::Value(b)))
                        if (is_wave_base(a) && is_lane_zero_based(b))
                            || (is_wave_base(b) && is_lane_zero_based(a))
                )
            }
            _ => false,
        }
    };
    let is_thread0_branch = |from: usize, target: usize| -> bool {
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = st.exits[from]
        else {
            return false;
        };
        if taken == not_taken || (taken != target && not_taken != target) {
            return false;
        }
        let want_when = taken == target;
        let Some((Atom::Lane(cmp_v), lo, hi)) = st.bools.node(when) else {
            return false;
        };
        let want_cmp = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => want_when,
            (Bool::TRUE, Bool::FALSE) => !want_when,
            _ => return false,
        };
        let Some((_, _, cmp)) = def_inst(cmp_v) else {
            return false;
        };
        let Fields::Valu(valu) = &cmp.fields else {
            return false;
        };
        if valu.dpp.is_some() || valu.sdwa.is_some() || valu.src.len() != 2 {
            return false;
        }
        let op_ok = match cmp.name() {
            "v_cmpx_eq_u32" | "v_cmpx_eq_i32" | "v_cmp_eq_u32" | "v_cmp_eq_i32" => want_cmp,
            "v_cmpx_ne_u32" | "v_cmpx_ne_i32" | "v_cmp_ne_u32" | "v_cmp_ne_i32" => !want_cmp,
            _ => false,
        };
        if !op_ok {
            return false;
        }
        let check_pair = |a: &Operand, b: &Operand| -> bool {
            const_op(a) == Some(0)
                && matches!(src_of_op(cmp, b), Some(MeshCountSrc::Value(t)) if is_mesh_thread(t))
        };
        check_pair(&valu.src[0], &valu.src[1]) || check_pair(&valu.src[1], &valu.src[0])
    };
    let ctx = MeshUniformCtx {
        p,
        st,
        res,
        bad,
        fixed,
        index,
        io_inputs: io_inputs.clone(),
        prog_inputs: prog_inputs.clone(),
        all_branches,
    };
    let mut memo = MeshUniformMemo::default();
    let check_uniform_src = |src: MeshCountSrc, memo: &mut MeshUniformMemo| -> bool {
        match src {
            MeshCountSrc::Const(_) => true,
            MeshCountSrc::Value(v) | MeshCountSrc::Packed { m0: v, .. } => {
                value_is_group_uniform(&ctx, v, memo, 256).0
            }
        }
    };
    let is_uniform = check_uniform_src(verts, &mut memo)
        && check_uniform_src(prims, &mut memo)
        && oob.is_none_or(|b| bool_is_group_uniform(&ctx, b, &mut memo, 256).0);
    // D3D12 mesh shader group-shared memory limit is 28 KiB (7,168 dwords).
    const MAX_MESH_LDS_DWORDS: u32 = 28 * 1024 / 4;
    let lds_slot = if is_uniform {
        None
    } else if alloc_before_inst.is_none()
        && is_thread0_branch(alloc_site, alloc_blk)
        && lds_dwords
            .checked_add(2)
            .is_some_and(|n| n <= MAX_MESH_LDS_DWORDS)
    {
        // Non-uniform count cone (e.g. instanced meshlets reading thread-0's
        // `waveReadLaneFirst`), guarded by `tid == 0` into `GS_ALLOC_REQ`:
        // broadcast thread 0's exact `(out_v, out_p)` through 8 bytes of LDS.
        Some(lds_dwords)
    } else {
        return None;
    };
    // Phase B: omit Phase-A `if (flat < out_p) emitIndices(flat, 0, 0, 0)` only
    // when statically proven that every thread `flat < out_p` executes an
    // unguarded `exp prim` after `alloc_site`.
    let prim_src_matches = |cmp: &Inst, op: &Operand, expected: MeshCountSrc| -> bool {
        match (src_of_op(cmp, op), expected) {
            (Some(MeshCountSrc::Const(a)), MeshCountSrc::Const(b)) => a == b,
            (Some(MeshCountSrc::Value(a)), MeshCountSrc::Value(b)) => a == b,
            _ => false,
        }
    };
    let skip_prim_init = lds_slot.is_none()
        && max_primitives <= threads
        && matches!(prims, MeshCountSrc::Value(_) | MeshCountSrc::Const(_))
        && io
            .exports
            .iter()
            .filter(|e| e.target == Target::Primitive)
            .any(|e| {
                let (real_blk, exp_i) = e.site;
                if e.values[0].is_none() || st.guards[real_blk][exp_i].is_some() {
                    return false;
                }
                let chk = idom[real_blk];
                if chk == real_blk
                    || chk == usize::MAX
                    || !all[chk]
                    || !dominates(alloc_site, chk)
                    || !end_blocks.iter().all(|&end| dominates(chk, end))
                    || in_loop(chk)
                    || ctx.all_branches.iter().any(|(_, reg)| reg[chk])
                {
                    return false;
                }
                let LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } = st.exits[chk]
                else {
                    return false;
                };
                if taken == not_taken || (taken != real_blk && not_taken != real_blk) {
                    return false;
                }
                let enter_holds = taken == real_blk;
                let mut atoms = st.bools.support(when);
                if let Some(oob_b) = oob {
                    for a in st.bools.support(oob_b) {
                        if !atoms.contains(&a) {
                            atoms.push(a);
                        }
                    }
                }
                if atoms.len() > 8 {
                    return false;
                }
                // Find an `Atom::Lane(cmp_v)` proving `flat < prims`.
                let found_cmp = atoms.iter().enumerate().find_map(|(pos, &atom)| {
                    let Atom::Lane(cmp_v) = atom else {
                        return None;
                    };
                    let (cmp_b, cmp_i, cmp) = def_inst(cmp_v)?;
                    if st.guards[cmp_b][cmp_i].is_some() {
                        return None;
                    }
                    let Fields::Valu(valu) = &cmp.fields else {
                        return None;
                    };
                    if valu.dpp.is_some() || valu.sdwa.is_some() || valu.src.len() != 2 {
                        return None;
                    }
                    let lt_hold = match cmp.name() {
                        "v_cmp_gt_u32" => {
                            prim_src_matches(cmp, &valu.src[0], prims)
                                && matches!(
                                    src_of_op(cmp, &valu.src[1]),
                                    Some(MeshCountSrc::Value(t)) if is_mesh_thread(t)
                                )
                        }
                        "v_cmp_lt_u32" => {
                            matches!(
                                src_of_op(cmp, &valu.src[0]),
                                Some(MeshCountSrc::Value(t)) if is_mesh_thread(t)
                            ) && prim_src_matches(cmp, &valu.src[1], prims)
                        }
                        _ => false,
                    };
                    if lt_hold {
                        return Some((pos, true));
                    }
                    let ge_hold = match cmp.name() {
                        "v_cmp_le_u32" => {
                            prim_src_matches(cmp, &valu.src[0], prims)
                                && matches!(
                                    src_of_op(cmp, &valu.src[1]),
                                    Some(MeshCountSrc::Value(t)) if is_mesh_thread(t)
                                )
                        }
                        "v_cmp_ge_u32" => {
                            matches!(
                                src_of_op(cmp, &valu.src[0]),
                                Some(MeshCountSrc::Value(t)) if is_mesh_thread(t)
                            ) && prim_src_matches(cmp, &valu.src[1], prims)
                        }
                        _ => false,
                    };
                    ge_hold.then_some((pos, false))
                });
                let Some((cmp_pos, cmp_holds)) = found_cmp else {
                    return false;
                };
                // Exhaustively verify `(flat < prims && !oob) => enter real_blk`.
                let mut any_valid = false;
                for assign in 0..(1u32 << atoms.len()) {
                    let cmp_bit = ((assign >> cmp_pos) & 1) != 0;
                    if cmp_bit != cmp_holds {
                        continue;
                    }
                    if let Some(oob_b) = oob
                        && eval_bool_assign(st, oob_b, &atoms, assign)
                    {
                        continue;
                    }
                    any_valid = true;
                    if eval_bool_assign(st, when, &atoms, assign) != enter_holds {
                        return false;
                    }
                }
                any_valid
            });
    // P4-1: Build bounded pure-cone DAG for `(verts, prims, oob)` (depth <= 8,
    // <= 16 ops) and hoist `setMeshOutputCounts` (+ `lds_slot` broadcast & barrier)
    // to the earliest `all_lanes`, non-loop, non-branch-region block dominating all
    // exports and exits where every leaf of the cone is already defined.
    let mut builder = MeshConeBuilder::new(p, st, res, bad, fixed, all);
    let verts_id = builder.build_src(verts)?;
    let prims_id = builder.build_src(prims)?;
    let oob_id = oob.map(|oob_b| {
        let saved_ops = builder.ops;
        builder.build_bool(oob_b, 0).unwrap_or_else(|| {
            builder.ops = saved_ops;
            builder.push_bool(MeshBoolNode::BoolLeaf(oob_b))
        })
    });
    let cone = builder.finish(verts_id, prims_id, oob_id);
    // Walk up `idom` from `alloc_site` to entry and pick the earliest legal hoist site.
    let mut chain = Vec::new();
    let mut cur_dom = alloc_site;
    loop {
        chain.push(cur_dom);
        if idom[cur_dom] == cur_dom || idom[cur_dom] == usize::MAX {
            break;
        }
        cur_dom = idom[cur_dom];
    }
    let mut hoisted_at = alloc_at;
    for cand in chain.into_iter().rev() {
        if !all[cand]
            || in_loop(cand)
            || ctx.all_branches.iter().any(|(_, reg)| reg[cand])
            || !end_blocks.iter().all(|&e| dominates(cand, e))
        {
            continue;
        }
        let mut ok = true;
        let mut min_idx = 0usize;
        for &lv in &cone.leaves {
            if prog_inputs.contains_key(&lv) {
                continue;
            }
            let Some(&db) = fixed.def_block.get(&lv) else {
                ok = false;
                break;
            };
            if !dominates(db, cand) {
                ok = false;
                break;
            }
            if db == cand && !fixed.phi_at.contains_key(&lv) {
                let Some((_, di, _)) = def_inst(lv) else {
                    ok = false;
                    break;
                };
                min_idx = min_idx.max(di + 1);
            }
        }
        if !ok {
            continue;
        }
        if cand == alloc_site
            && let Some(orig_idx) = alloc_before_inst
            && min_idx > orig_idx
        {
            continue;
        }
        let exp_ok = exp_sites
            .iter()
            .all(|&(eb, ei)| dominates(cand, eb) && (eb != cand || ei >= min_idx));
        if !exp_ok {
            continue;
        }
        hoisted_at = if min_idx < p.blocks[cand].insts.len() {
            (cand, Some(min_idx))
        } else {
            (cand, None)
        };
        break;
    }
    let early_return_empty = !mesh_has_external_side_effects(p);
    Some(MeshAllocPlan {
        alloc_at: hoisted_at,
        cone,
        lds_slot,
        skip_prim_init,
        early_return_empty,
    })
}
