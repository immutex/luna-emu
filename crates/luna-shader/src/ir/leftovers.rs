use super::types::*;

/// An `s_cbranch_execz` that [`without_early_outs`] or [`without_skips`] left out: the
/// instruction is still the last of its block, which now only goes on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Left {
    /// The block the branch closed.
    pub block: usize,
    /// The blocks the console runs only when some lane of the wave is left at the branch:
    /// what is reachable from the block without passing the branch's target.
    pub region: Vec<bool>,
    /// The branch went to the end of the program (an early-out); else to where the region
    /// ends up anyway (a skip).
    pub ends: bool,
    /// The block the branch went to.
    pub to: Option<usize>,
}

/// The branches a stripped form of the program left out ([`Left`]), in block order. A block
/// that ends in `s_cbranch_execz` and only goes on is such a branch: [`build`] gives every
/// conditional branch two ways out.
pub(crate) fn left(p: &Program) -> Vec<Left> {
    let n = p.blocks.len();
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        let (Exit::Jump(first), Some(last)) = (block.exit, block.insts.last()) else {
            continue;
        };
        if last.name() != "s_cbranch_execz" {
            continue;
        }
        let next = last.machine.offset as i64 + 4 * last.machine.words.len() as i64;
        let target = next + 4 * i64::from(last.machine.words[0] as u16 as i16);
        let at_target = |x: usize| p.blocks[x].offset as i64 == target;
        let mut region = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if at_target(x) || region[x] {
                continue;
            }
            region[x] = true;
            stack.extend(p.blocks[x].exit.successors());
        }
        let ends = (0..n).any(|x| at_target(x) && p.blocks[x].exit == Exit::End);
        let to = (0..n).find(|&x| at_target(x));
        out.push(Left {
            block: b,
            region,
            ends,
            to,
        });
    }
    out
}

/// The value `v` is a copy of, followed to the end of `copy`'s chains.
pub(super) fn follow(copy: &std::collections::HashMap<Value, Value>, mut v: Value) -> Value {
    while let Some(&c) = copy.get(&v) {
        v = c;
    }
    v
}

/// The one value every argument of the scalar `phi` comes to (the phi's own value left
/// aside, as a loop's back edge brings it), if there is one.
pub(super) fn single_source(
    copy: &std::collections::HashMap<Value, Value>,
    phi: &Phi,
) -> Option<Value> {
    let mut one = None;
    for x in phi
        .args
        .iter()
        .map(|&a| follow(copy, a))
        .filter(|&x| x != phi.value)
    {
        if *one.get_or_insert(x) != x {
            return None;
        }
    }
    one
}

/// Adds to `copy` the scalar phis that pass one value through (a join of branches none of
/// which changed it, one after the other, as the console's compiler leaves them): such a phi
/// is a copy of that value. A phi that merges a real change is not. Repeats until no phi is
/// added, for a phi may pass through the ones before it. Ported from our VIctory commit 077f9da
/// (Bruno MagalhÃ£es).
pub(super) fn copy_through_phis(p: &Program, copy: &mut std::collections::HashMap<Value, Value>) {
    let mut added = true;
    while added {
        added = false;
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            if copy.contains_key(&phi.value) || !matches!(phi.reg, Reg::S(_) | Reg::Scc) {
                continue;
            }
            if let Some(one) = single_source(copy, phi) {
                copy.insert(phi.value, one);
                added = true;
            }
        }
    }
}
