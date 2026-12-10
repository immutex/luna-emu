use super::bools::*;
use super::checkred::*;
use super::hash::*;
use super::structured::*;
use super::*;

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_wide(program, &HashSet::new())
}

/// [`structure`], with the branches that close the blocks of `wide` kept as the console has
/// them: one decision for the whole wave (`s_cbranch_execz` and `vccz`: taken when no lane's
/// bit is set; `execnz` and `vccnz`: when some lane's is; SCC of a mask operation likewise,
/// [`Structured::wave_any`]), which every lane follows. A lane
/// then learns nothing about its own bit from the way it went, so past such a branch EXEC
/// stays a guard on every vector instruction, as it is on the console. For a console wave
/// run as two host waves, which exchange that decision and can then meet (a group barrier)
/// inside the branch.
pub fn structure_wide(program: &Program, wide: &HashSet<usize>) -> Result<Structured, ShaderError> {
    let _zone = luna_tracy::zone!("shader: structurise");
    let mut l = Lanes::new(program)?;
    l.wide = wide.clone();
    for &b in wide {
        if let Some(slot) = l.wide_bits.get_mut(b) {
            *slot = true;
        }
    }
    loop {
        let execs = l.masks_in_order();
        let cond = l.paths()?;
        let (wrong, new_derived) = l.check_joins(&cond);
        if l.b.overflow {
            return Err(TOO_LARGE);
        }
        if wrong.is_empty() && new_derived.is_empty() {
            return l.finish(&execs, &cond);
        }
        l.unresolved.extend(wrong);
        l.derived_phis.extend(new_derived);
        l.reset();
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
pub(super) type Key = (Value, Value);

pub(super) struct Lanes<'a> {
    pub(super) p: &'a Program,
    pub(super) order: Vec<usize>,
    /// Reverse-postorder index per block.
    pub(super) index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    pub(super) incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    pub(super) defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    pub(super) phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    pub(super) unresolved: HashSet<Value>,
    /// Phi ids whose joins depend on EXEC or VALU results (including along
    /// back edges), carried across resets so their joins stay in `masks`.
    pub(super) derived_phis: HashSet<Value>,
    pub(super) b: Bools,
    /// Masks derived from EXEC and VALU results.
    pub(super) masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    pub(super) other: Map<Key, Bool>,
    /// Pairs read as masks that `mask` does not see: carry-ins, and pairs
    /// joins take over back edges.
    pub(super) seen: Vec<Key>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    pub(super) scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    pub(super) joins: Vec<Join>,
    /// [`Atom::Phi`] joins created in the current pass, resolved in
    /// `check_joins` and exported in `finish`.
    pub(super) phi_joins: Vec<PhiJoin>,
    pub(super) phi_join_ids: HashSet<Value>,
    /// Per block: what a lane knows on entry, over forward edges only.
    pub(super) first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    pub(super) when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    pub(super) active: HashSet<Value>,
    /// See [`Structured::wide`].
    pub(super) wide: HashSet<usize>,
    /// Dense O(1) lookup mirror of [`Self::wide`] for [`Self::edge`].
    pub(super) wide_bits: Vec<bool>,
    /// SCC values of [`Self::scc_lane`] that are set when EVERY lane's bit is (`s_cmp_eq` of
    /// two masks: "no lane differs"); the others are set when some lane's is.
    pub(super) scc_every: HashSet<Value>,
    /// See [`Structured::wave_any`].
    pub(super) wave_any: Vec<Option<bool>>,
    /// See [`Structured::left`].
    pub(super) left: Vec<Option<Bool>>,
    /// [`live_quad_sources`]; empty inside [`without_live_quads`].
    pub(super) quad_sources: HashSet<Value>,
    /// For branches: SCC of a kill ([`Atom::QuadLive`]), in place of [`Self::scc_lane`]'s.
    pub(super) scc_quad: Map<Value, Bool>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
pub(super) struct Join {
    pub(super) block: usize,
    /// The phi value naming the join.
    pub(super) id: Value,
    pub(super) value: bool,
    pub(super) derived: bool,
    pub(super) args: Vec<Key>,
}

/// A mask join represented as [`Atom::Phi`], whose incoming edge masks are
/// resolved once every block (including loop back edges) has been visited.
pub(super) struct PhiJoin {
    pub(super) block: usize,
    pub(super) id: Value,
    pub(super) derived: bool,
    pub(super) args: Vec<Key>,
}

pub(super) struct SopMasks {
    pub(super) dst: Option<(Key, Bool)>,
    pub(super) exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    pub(super) derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    pub(super) scc: Option<Bool>,
}

pub(super) const MAX_ROUNDS: usize = 256;
