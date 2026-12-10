use super::check1::*;
use super::lookup::*;
use super::types::*;
use super::*;

/// What a synthetic instruction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The query, at E: writes the outputs (lanes in EXEC).
    Query,
    /// At the program's start (a site with a candidate body): the spare registers 0 in
    /// every lane.
    Init,
    /// A site with a candidate body, at E: allocates the query and traces the ray in the
    /// lanes in EXEC whose ray is valid; writes nothing.
    Trace,
    /// At the loop head P: the proceed flag ([`PROCEED`]) 1 where the query has a
    /// candidate (only in lanes that traced), else 0, in every lane.
    Proceed,
    /// At P', the edge into the body: the candidate registers and the candidate's field
    /// registers ([`CANDIDATE_FIELDS`]).
    Candidate,
    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard.
    Commit,
    /// At X', the edge out of the loop to X: the committed outputs and the committed
    /// field registers (from [`Synthetic::fields`]).
    Committed,
}

/// The `v_nop` word and the mark after it: an instruction of ours, never decoded from code.
pub(super) const VNOP: u32 = 0x7E00_0000;
pub(super) const MARK: u32 = 0x5254_4851;

/// A site with a candidate body, among its spare registers: the proceed flag, then the
/// candidate's field registers, then the committed hit's ([`Field::slot`] order).
pub(crate) const PROCEED: u8 = 0;
pub(crate) const CANDIDATE_FIELDS: u8 = 1;
pub(crate) const COMMITTED_FIELDS: u8 = CANDIDATE_FIELDS + FIELD_REGS;

/// A synthetic instruction ([`Kind`]) of site `site` (ordinal), with the first of its spare
/// registers ([`Synthetic::spares`]) and the first of the committed field registers it
/// writes (its own, or for the second site of a pair the first site's).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Synthetic {
    pub kind: Kind,
    pub site: u32,
    pub spare: u8,
    pub fields: u8,
}

pub(super) const KINDS: [Kind; 7] = [
    Kind::Query,
    Kind::Init,
    Kind::Trace,
    Kind::Proceed,
    Kind::Candidate,
    Kind::Commit,
    Kind::Committed,
];

impl Synthetic {
    /// The synthetic instruction `inst` is, if it is one.
    pub(crate) fn of(inst: &Instruction) -> Option<Synthetic> {
        let w = &inst.words;
        if w.len() != 6 || w[0] != VNOP || w[1] != MARK {
            return None;
        }
        let kind = *KINDS.get(w[2] as usize)?;
        Some(Synthetic {
            kind,
            site: w[3],
            spare: w[4] as u8,
            fields: w[5] as u8,
        })
    }

    pub(super) fn machine(self, offset: usize) -> Instruction {
        let kind = KINDS.iter().position(|&k| k == self.kind).expect("listed") as u32;
        Instruction {
            offset,
            encoding: Encoding::Vop1,
            opcode: 0,
            words: vec![
                VNOP,
                MARK,
                kind,
                self.site,
                u32::from(self.spare),
                u32::from(self.fields),
            ],
        }
    }

    /// The proceed flag of a site with a candidate body.
    pub(crate) fn proceed(self) -> Reg {
        Reg::V(self.spare + PROCEED)
    }

    /// The candidate's field registers.
    pub(crate) fn candidate_fields(self) -> Vec<Reg> {
        (0..FIELD_REGS)
            .map(|k| Reg::V(self.spare + CANDIDATE_FIELDS + k))
            .collect()
    }

    /// The committed hit's field registers.
    pub(crate) fn committed_fields(self) -> Vec<Reg> {
        (0..FIELD_REGS).map(|k| Reg::V(self.fields + k)).collect()
    }

    /// The spare registers ([`SPARES`] from [`Self::spare`]): the proceed flag and the
    /// candidate's fields ([`PROCEED`], [`CANDIDATE_FIELDS`]), then the committed hit's.
    pub(super) fn spares(self) -> Vec<Reg> {
        (0..SPARES).map(|k| Reg::V(self.spare + k)).collect()
    }

    /// Registers read and written (the IR's effects; a VGPR written is read too, for the
    /// lanes that keep it).
    pub(crate) fn effects(self, lanes: u8) -> (Vec<Reg>, Vec<Reg>) {
        let Some(site) = site(self.site) else {
            return (Vec::new(), Vec::new());
        };
        let outputs: Vec<Reg> = site.outputs.iter().map(|o| Reg::V(o.0)).collect();
        let spares = self.spares();
        let candidates: Vec<Reg> = site
            .body
            .iter()
            .flat_map(|b| b.candidates.iter().map(|c| Reg::V(c.0)))
            .chain(self.candidate_fields())
            .collect();
        let committed: Vec<Reg> = outputs
            .iter()
            .copied()
            .chain(self.committed_fields())
            .collect();
        let reads_and = |w: &[Reg]| -> Vec<Reg> {
            self.operand_reads(lanes)
                .into_iter()
                .chain(w.iter().copied())
                .collect()
        };
        let (reads, writes) = match self.kind {
            Kind::Query => (
                self.operand_reads(lanes)
                    .into_iter()
                    .chain(outputs.clone())
                    .collect(),
                outputs,
            ),
            // (at the program's start, in every lane: nothing to keep)
            Kind::Init => (Vec::new(), spares),
            Kind::Trace | Kind::Commit => (self.operand_reads(lanes), Vec::new()),
            Kind::Proceed => (reads_and(&[self.proceed()]), vec![self.proceed()]),
            Kind::Candidate => (reads_and(&candidates), candidates),
            Kind::Committed => (reads_and(&committed), committed),
        };
        (dedup(reads), writes)
    }

    /// [`crate::ir::operand_reads`]: its reads without the old value of a register it
    /// only writes.
    pub(crate) fn operand_reads(self, lanes: u8) -> Vec<Reg> {
        let Some(site) = site(self.site) else {
            return Vec::new();
        };
        let exec = (0..lanes).map(|i| Reg::S(EXEC + i));
        match self.kind {
            Kind::Query => dedup(site.inputs().into_iter().chain(exec).collect()),
            Kind::Init => Vec::new(),
            Kind::Trace => dedup(site.ray_inputs().into_iter().chain(exec).collect()),
            Kind::Proceed | Kind::Candidate => exec.collect(),
            Kind::Commit => {
                let decision = site.body.as_ref().map(|b| Reg::V(b.decision));
                dedup(decision.into_iter().chain(exec).collect())
            }
            Kind::Committed => dedup(site.entry_outputs().into_iter().chain(exec).collect()),
        }
    }

    pub(super) fn inst(self, offset: usize, wave64: bool) -> Inst {
        let machine = self.machine(offset);
        let fields = machine.fields(wave64);
        let (reads, writes) = self.effects(1 + u8::from(wave64));
        Inst {
            machine,
            fields,
            reads: reads.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
            writes: writes.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
        }
    }
}

/// One site as [`plan`] verified it.
#[derive(Debug)]
pub(super) struct Planned {
    pub(super) ordinal: u32,
    pub(super) site: &'static Site,
    /// The first of its spare registers.
    pub(super) spare: u8,
    /// The first committed field register it writes: its own, or for the second site of a
    /// pair the first site's.
    pub(super) fields: u8,
    /// Its E and X blocks and its body, in the program as decoded.
    pub(super) e: usize,
    pub(super) x: usize,
    pub(super) body: Option<Range>,
    /// The scalar register that keeps VCC from E to X' ([`vcc_keeper`]).
    pub(super) vcc: Option<u8>,
}

impl Planned {
    pub(super) fn synthetic(&self, kind: Kind) -> Synthetic {
        Synthetic {
            kind,
            site: self.ordinal,
            spare: self.spare,
            fields: self.fields,
        }
    }
}

/// What [`plan`] verified: the sites to substitute.
#[derive(Debug)]
pub(crate) struct Plan {
    pub(super) sites: Vec<Planned>,
}

impl Plan {
    /// Sites substituted.
    pub(crate) fn len(&self) -> usize {
        self.sites.len()
    }

    /// How the sites are substituted, for the log line.
    pub(super) fn mode(&self) -> &'static str {
        if counted() && self.sites.iter().any(|s| s.site.body.is_some()) {
            "in place of the walks (with candidate bodies; counted)"
        } else {
            "in place of the walks"
        }
    }
}

/// The sites of the program with this hash, checked against `p` (the program as decoded,
/// without substitution, whose resources `native` describes): `None` when the program is not
/// listed; otherwise the plan, or the name of the first check that failed.
pub(crate) fn plan(
    hash: u64,
    native: &crate::NativeProgram,
    p: &Program,
) -> Option<Result<Plan, String>> {
    let entry = TABLE.iter().find(|e| e.hash == hash)?;
    Some(check_all(entry, native, p))
}

/// A body's instructions in the program as built: from C (block, index) up to J, which is
/// not one of them.
#[derive(Debug, Clone)]
pub(super) struct Range {
    pub(super) c: (usize, usize),
    pub(super) j: (usize, usize),
    /// The blocks holding body instructions (C's and J's among them).
    pub(super) blocks: Vec<bool>,
}

impl Range {
    pub(super) fn contains(&self, b: usize, i: usize) -> bool {
        self.blocks[b] && (b != self.c.0 || i >= self.c.1) && (b != self.j.0 || i < self.j.1)
    }

    /// Whether the phis of block `b` are the body's: C's block is entered from the walk.
    pub(super) fn phis(&self, b: usize) -> bool {
        self.blocks[b] && b != self.c.0
    }
}

/// A site in the program as built: its E and X blocks, and its body's instructions.
pub(super) struct End<'a> {
    pub(super) e: usize,
    pub(super) x: usize,
    pub(super) site: &'a Site,
    pub(super) body: Option<Range>,
    /// The substitution keeps VCC around the loop ([`vcc_keeper`]).
    pub(super) vcc_kept: bool,
}
