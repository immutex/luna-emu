use super::bools::*;
use super::hash::*;

/// The lane booleans of a [`Bools`] in the opposite variable order, the latest atom at
/// the root: the form they are lowered to code from.
///
/// The structurisation creates a branch's condition after the conditions it is nested
/// in, and its table puts a later atom further from the root. A nested guard (its
/// parent's and one atom more) then tests that atom at the bottom of every path: it
/// shares no node with its parent's guard, and code made node by node repeats the whole
/// parent for each nested guard and each test of one. In this order the nested guard is
/// a node on the new atom whose other branch is the parent's guard itself, and its code
/// is the parent's and one instruction. A reduced ordered decision diagram is the
/// function under any variable order, so a guard imported here holds in the same lanes
/// (in diagnostics builds, [`Self::import`] imports each result back and checks that it
/// is the node it came from).
pub(crate) struct Reordered {
    pub(super) b: Bools,
    /// The nodes of the structurisation's table imported so far, and theirs here.
    pub(super) from: Map<Bool, Bool>,
    /// Nodes of `of` whose reversed BDD exceeded the per-call node budget (mapped to
    /// the budget tried), so repeated calls abort in O(1) without wasting nodes or
    /// poisoning `self.b.overflow`.
    pub(super) rejected: Map<Bool, usize>,
    /// Diagnostics builds: a table with the structurisation's nodes, and the nodes of
    /// this one imported back into it.
    pub(super) back: Option<(Bools, Map<Bool, Bool>)>,
}

impl Reordered {
    /// An empty table over the atoms of `of`.
    pub(crate) fn new(of: &Bools) -> Self {
        Reordered {
            b: of.reversed(),
            from: Map::default(),
            rejected: Map::default(),
            back: None,
        }
    }

    /// `x`, a node of `of` (the table this was made for), as a node here; `None` if
    /// importing `x` exceeds its per-call node budget or the table is full.
    pub(crate) fn import(&mut self, of: &Bools, x: Bool) -> Option<Bool> {
        if x == Bool::TRUE || x == Bool::FALSE {
            return Some(x);
        }
        if let Some(&r) = self.from.get(&x) {
            return Some(r);
        }
        if self.b.overflowed() {
            return None;
        }
        let orig_nodes = of.uncached_ops(x, 512, |_| false);
        let budget = 64usize.max(orig_nodes.saturating_mul(4));
        if self.rejected.get(&x).is_some_and(|&tried| budget <= tried) {
            return None;
        }
        let limit = self.b.nodes.len().saturating_add(budget).min(MAX_NODES);
        let Some(r) = self.b.import_bounded(of, x, &mut self.from, limit) else {
            if !self.b.overflowed() {
                self.rejected.insert(x, budget);
            }
            return None;
        };
        if self.b.overflowed() {
            return None;
        }
        if cfg!(feature = "diagnostics") {
            let (back, memo) = self
                .back
                .get_or_insert_with(|| (of.same_nodes(), Map::default()));
            let again = back.import(&self.b, r, memo);
            // (a copy too full to finish proves nothing either way)
            assert!(
                back.overflowed() || again == x,
                "a lane boolean reordered for lowering is another function"
            );
        }
        Some(r)
    }

    /// [`Bools::node`] of a node of this table.
    pub(crate) fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        self.b.node(b)
    }

    /// [`Bools::uncached_ops`] of a node of this table.
    pub(crate) fn uncached_ops(
        &self,
        b: Bool,
        cap: usize,
        is_cached: impl FnMut(Bool) -> bool,
    ) -> usize {
        self.b.uncached_ops(b, cap, is_cached)
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}
