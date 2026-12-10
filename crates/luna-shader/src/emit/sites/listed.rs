use super::lanes::*;
use super::synth::*;
use super::types::*;
use super::walk::*;
use super::*;

/// The values the view load at `offset` writes (its descriptor's four dwords).
pub(super) fn view_words(p: &Program, offset: usize) -> Result<HashSet<Value>, String> {
    let (_, view) =
        inst_at(p, offset).ok_or_else(|| format!("no instruction at the view load {offset:#x}"))?;
    if view.name() != "s_load_dwordx4" {
        return Err(format!(
            "the view load at {offset:#x} is not s_load_dwordx4"
        ));
    }
    Ok(view.writes.iter().map(|w| w.1).collect())
}

/// A listed load: of a structure's root, or of a field of the committed hit
/// (after X) or of the candidate (inside a body).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Listed {
    Root,
    Committed(Field),
    Candidate(Field),
}

impl Listed {
    pub(super) fn field(self) -> Option<Field> {
        match self {
            Listed::Root => None,
            Listed::Committed(f) | Listed::Candidate(f) => Some(f),
        }
    }
}

/// The listed loads of a program's sites: (offset, site, what).
pub(super) fn listed_loads(sites: &[Site]) -> Vec<(usize, usize, Listed)> {
    let mut out = Vec::new();
    for (k, site) in sites.iter().enumerate() {
        out.extend(site.roots.iter().map(|&o| (o, k, Listed::Root)));
        out.extend(
            site.loads
                .iter()
                .map(|&(o, f)| (o, k, Listed::Committed(f))),
        );
        if let Some(body) = &site.body {
            out.extend(
                body.loads
                    .iter()
                    .map(|&(o, f)| (o, k, Listed::Candidate(f))),
            );
        }
    }
    out
}

/// The value of an integer constant operand.
pub(super) fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

/// The code a substitution keeps, for following values through it: everything outside the
/// walks, and the bodies; each walk taken as its query.
pub(super) struct Kept<'a> {
    pub(super) p: &'a Program,
    pub(super) sites: &'a [Site],
    pub(super) walks: &'a [Vec<bool>],
    pub(super) ranges: &'a [Option<Range>],
    pub(super) order: Vec<usize>,
}

impl Kept<'_> {
    pub(super) fn inst(&self, b: usize, i: usize) -> bool {
        !self.walks.iter().any(|w| w[b]) || self.ranges.iter().flatten().any(|r| r.contains(b, i))
    }

    pub(super) fn phis(&self, b: usize) -> bool {
        !self.walks.iter().any(|w| w[b]) || self.ranges.iter().flatten().any(|r| r.phis(b))
    }

    /// The kept instructions, with block and index.
    pub(super) fn insts(&self) -> impl Iterator<Item = (usize, usize, &Inst)> + '_ {
        self.order.iter().flat_map(move |&b| {
            self.p.blocks[b]
                .insts
                .iter()
                .enumerate()
                .filter(move |(i, _)| self.inst(b, *i))
                .map(move |(i, inst)| (b, i, inst))
        })
    }

    /// The values a walk, taken as its query, passes on: each value entering E (from outside
    /// the walk) in a register the query does not write reaches every write of that register
    /// in the walk, and so does, where the site has a body, the value the body leaves in it at
    /// J (the query's loop takes it round to the next pass and to X). A candidate register is
    /// not passed on: the query writes it before each pass of the body, which reads the
    /// candidate there, and check 4 finds that nothing reads it after X. With each value, the
    /// lanes in which a value it passes on carries what `of` follows.
    pub(super) fn through(
        &self,
        lanes: &mut Lanes,
        of: &HashMap<Value, Bool>,
    ) -> Vec<(Value, Bool)> {
        let mut out = Vec::new();
        for (k, (site, w)) in self.sites.iter().zip(self.walks).enumerate() {
            let Some(e) = block_at(self.p, site.entry) else {
                continue;
            };
            let block = &self.p.blocks[e];
            for ph in &block.phis {
                if !site.meaning(ph.reg).is_none_or(Meaning::reads_entry) || site.candidate(ph.reg)
                {
                    continue;
                }
                let mut c = Bool::FALSE;
                for (n, (q, a)) in block.preds.iter().zip(&ph.args).enumerate() {
                    if let Some(&x) = of.get(a).filter(|_| !w[*q]) {
                        let d = lanes.defs.get(a).copied();
                        let x = lanes.carry_fwd(x, e, n, d);
                        c = lanes.or(c, x);
                    }
                }
                // (round the query's loop from J: what the body's pass said is gone)
                if let Some(range) = &self.ranges[k]
                    && let Some(v) = body_value_at_j(self.p, range, ph.reg)
                    && let Some(&x) = of.get(&v)
                {
                    let x = lanes.forget_walk(x, k, &[]);
                    c = lanes.or(c, x);
                }
                if c == Bool::FALSE {
                    continue;
                }
                // (the walk's own values: a body's are its code's, which is kept)
                for (b, wb) in self.p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
                    if !self.phis(b) {
                        out.extend(
                            wb.phis
                                .iter()
                                .filter(|q| q.reg == ph.reg)
                                .map(|q| (q.value, c)),
                        );
                    }
                    let walk = wb
                        .insts
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !self.inst(b, *i));
                    out.extend(walk.filter_map(|(_, i)| i.write(ph.reg)).map(|v| (v, c)));
                }
            }
        }
        out
    }

    /// The lanes in which each value of the kept code derives from `seeds`,
    /// followed forward until nothing changes: through phis (over each edge, the lanes
    /// that take it), the data operands of ALU instructions ([`data_sources`]), the old value
    /// of a vector register written under a guard (in the lanes outside the guard,
    /// [`Lanes::written`]) and the walks ([`Self::through`]). Each condition errs toward
    /// "derived": it is the union of what every way to the value gives.
    pub(super) fn derive(&self, lanes: &mut Lanes, seeds: &HashSet<Value>) -> HashMap<Value, Bool> {
        let mut of: HashMap<Value, Bool> = seeds.iter().map(|&v| (v, Bool::TRUE)).collect();
        let mut changed = true;
        // (past an overflow the conditions are wrong and the loop need not end: the caller
        // fails on it)
        while changed && !lanes.b.overflowed() {
            changed = false;
            for &b in &self.order {
                let block = &self.p.blocks[b];
                if self.phis(b) {
                    for ph in &block.phis {
                        let c = lanes.phi(&of, b, ph);
                        changed |= raise(lanes, &mut of, ph.value, c);
                    }
                }
                for (i, inst) in block
                    .insts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.inst(b, *i))
                {
                    let new = match data_sources(inst) {
                        Some(data) => lanes.sources(&of, inst, b, &data),
                        None => Bool::FALSE,
                    };
                    for &(r, w) in &inst.writes {
                        let c = lanes.written(&of, inst, b, i, r, new);
                        changed |= raise(lanes, &mut of, w, c);
                    }
                }
            }
            for (v, c) in self.through(lanes, &of) {
                changed |= raise(lanes, &mut of, v, c);
            }
        }
        of
    }

    /// Whether `inst` (block `b`, index `i`) reads as an operand a value `of` gives (a
    /// load's old destination value is not its address; its address register may be its
    /// destination), where some lane can run it so: in the lanes `of` gives, or in any lane
    /// for an instruction that reads other lanes' registers.
    pub(super) fn reads(
        &self,
        lanes: &mut Lanes,
        of: &HashMap<Value, Bool>,
        b: usize,
        i: usize,
    ) -> bool {
        let inst = &self.p.blocks[b].insts[i];
        let operands = crate::ir::operand_reads(self.p, inst);
        let c = lanes
            .used(of, inst, b, &operands)
            .iter()
            .fold(Bool::FALSE, |u, &(_, c)| lanes.or(u, c));
        lanes.runs(b, i, c)
    }
}

/// The value register `r` holds at a body's J where the body wrote it on the way from C
/// (the value of a write or of a phi of the body's); `None` where it holds what entered C.
/// (A block without a phi of `r` has the same value of it from each predecessor.)
pub(super) fn body_value_at_j(p: &Program, range: &Range, r: Reg) -> Option<Value> {
    let (mut b, mut end) = range.j;
    for _ in 0..p.blocks.len() {
        let from = if b == range.c.0 { range.c.1 } else { 0 };
        if let Some(v) = p.blocks[b].insts[from..end.max(from)]
            .iter()
            .rev()
            .find_map(|i| i.write(r))
        {
            return Some(v);
        }
        if !range.phis(b) {
            return None;
        }
        if let Some(ph) = p.blocks[b].phis.iter().find(|ph| ph.reg == r) {
            return Some(ph.value);
        }
        b = *p.blocks[b].preds.first()?;
        end = p.blocks[b].insts.len();
    }
    None
}

/// The values the part of a walk outside its body writes to the registers `regs`.
pub(super) fn walk_values(
    p: &Program,
    w: &[bool],
    body: Option<&Range>,
    regs: &[u8],
) -> HashSet<Value> {
    let mut out = HashSet::new();
    let ours = |r: Reg| matches!(r, Reg::V(v) if regs.contains(&v));
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if body.is_none_or(|r| !r.phis(b)) {
            out.extend(
                block
                    .phis
                    .iter()
                    .filter(|ph| ours(ph.reg))
                    .map(|ph| ph.value),
            );
        }
        for (_, inst) in block
            .insts
            .iter()
            .enumerate()
            .filter(|(i, _)| body.is_none_or(|r| !r.contains(b, *i)))
        {
            out.extend(inst.writes.iter().filter(|w| ours(w.0)).map(|w| w.1));
        }
    }
    out
}

/// Whether `inst` reads one of `values` as an operand (a load's old destination value is
/// not its address; its address register may be its destination).
pub(super) fn reads_any(p: &Program, inst: &Inst, values: &HashSet<Value>) -> bool {
    let operands = crate::ir::operand_reads(p, inst);
    inst.reads
        .iter()
        .any(|&(r, v)| values.contains(&v) && operands.contains(&r))
}
