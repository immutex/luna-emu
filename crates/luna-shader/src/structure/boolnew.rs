use super::bools::*;
use super::hash::*;

impl super::Bools {
    pub(super) fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            unique: vec![0; UNIQUE_MIN],
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
        }
    }

    /// `Bools::new()` in place, keeping the capacity of every table (never iterated, so
    /// their room changes no result).
    pub(super) fn clear(&mut self) {
        self.nodes.truncate(2);
        self.unique.fill(0);
        self.memo.fill([u32::MAX; 4]);
        self.memo_stored = 0;
        self.atoms.clear();
        self.born.clear();
        self.ids.clear();
        self.overflow = false;
    }

    /// An empty table that has a variable for each atom of `self`, a later atom nearer
    /// the root (here, it is the other way round).
    pub(super) fn reversed(&self) -> Self {
        let mut b = Bools::new();
        b.atoms = self.atoms.iter().rev().copied().collect();
        b.born = self.born.iter().rev().copied().collect();
        b.ids = b
            .atoms
            .iter()
            .enumerate()
            .map(|(v, &a)| (a, v as u32))
            .collect();
        b
    }

    /// A table with the nodes and variables of `self`, without its memo of results.
    pub(super) fn same_nodes(&self) -> Self {
        Bools {
            nodes: self.nodes.clone(),
            unique: self.unique.clone(),
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            atoms: self.atoms.clone(),
            born: self.born.clone(),
            ids: self.ids.clone(),
            overflow: self.overflow,
        }
    }

    /// `x`, a node of `other`, as a node here: its Shannon expansion rebuilt in this
    /// table's order, so the same function. `memo` holds the nodes of `other` this
    /// made before. Every atom of `other` has a variable here.
    pub(super) fn import(&mut self, other: &Bools, x: Bool, memo: &mut Map<Bool, Bool>) -> Bool {
        self.import_bounded(other, x, memo, MAX_NODES)
            .unwrap_or(Bool::FALSE)
    }

    /// Bounded [`Self::import`]: aborts and returns `None` if building `x` would grow
    /// `self.nodes` past `limit`, without poisoning `self.overflow` (unless `MAX_NODES`
    /// itself is reached) or inserting partial results into `memo`.
    pub(super) fn import_bounded(
        &mut self,
        other: &Bools,
        x: Bool,
        memo: &mut Map<Bool, Bool>,
        limit: usize,
    ) -> Option<Bool> {
        if x == Bool::TRUE || x == Bool::FALSE {
            return Some(x);
        }
        if let Some(&r) = memo.get(&x) {
            return Some(r);
        }
        let (v, lo, hi) = other.nodes[x.0 as usize];
        let lo = self.import_bounded(other, lo, memo, limit)?;
        let hi = self.import_bounded(other, hi, memo, limit)?;
        let var = self.ids[&other.atoms[v as usize]];
        let var = self.mk_bounded(var, Bool::FALSE, Bool::TRUE, limit)?;
        let r = self.ite_bounded(var, hi, lo, limit)?;
        memo.insert(x, r);
        Some(r)
    }

    /// Number of non-constant BDD nodes reachable from `b` (stopping at nodes
    /// where `is_cached(n)` holds), capped at `cap`.
    pub(crate) fn uncached_ops(
        &self,
        b: Bool,
        cap: usize,
        mut is_cached: impl FnMut(Bool) -> bool,
    ) -> usize {
        if cap == 0 || b == Bool::FALSE || b == Bool::TRUE || is_cached(b) {
            return 0;
        }
        let mut seen: Set<Bool> = Set::default();
        let mut stack = vec![b];
        let mut count = 0usize;
        while let Some(cur) = stack.pop() {
            if cur == Bool::FALSE || cur == Bool::TRUE || is_cached(cur) || !seen.insert(cur) {
                continue;
            }
            count += 1;
            if count >= cap {
                return cap;
            }
            let (v, lo, hi) = self.nodes[cur.0 as usize];
            if v != TERMINAL {
                stack.push(lo);
                stack.push(hi);
            }
        }
        count
    }

    /// Probes `self.unique` for `(v, lo, hi)` from its hash: the node if
    /// present, and the slot probing stopped at (the entry's, or the
    /// empty slot a new node takes).
    fn find_unique(&self, v: u32, lo: Bool, hi: Bool) -> (Option<Bool>, usize) {
        let h = unique_hash(v, lo, hi);
        let tag = unique_slot(h, Bool::FALSE);
        let mask = self.unique.len() - 1;
        let mut at = h as usize & mask;
        loop {
            let slot = self.unique[at];
            if slot == 0 {
                return (None, at);
            }
            let b = Bool(slot & ((1 << NODE_BITS) - 1));
            if slot ^ b.0 == tag && self.nodes[b.0 as usize] == (v, lo, hi) {
                return (Some(b), at);
            }
            at = (at + 1) & mask;
        }
    }

    /// Looks up `(v, lo, hi)` in `self.unique` without creating any node.
    pub(super) fn lookup_mk(&self, v: u32, lo: Bool, hi: Bool) -> Option<Bool> {
        if lo == hi {
            return Some(lo);
        }
        self.find_unique(v, lo, hi).0
    }

    /// Returns the existing node for `!b` if already present in this table,
    /// without mutating the table.
    pub(crate) fn lookup_not(&self, b: Bool) -> Option<Bool> {
        fn go(s: &Bools, b: Bool, memo: &mut Map<Bool, Bool>, budget: &mut usize) -> Option<Bool> {
            if b == Bool::FALSE {
                return Some(Bool::TRUE);
            }
            if b == Bool::TRUE {
                return Some(Bool::FALSE);
            }
            if let Some(&r) = memo.get(&b) {
                return Some(r);
            }
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let (v, lo, hi) = s.nodes[b.0 as usize];
            let nlo = go(s, lo, memo, budget)?;
            let nhi = go(s, hi, memo, budget)?;
            let r = s.lookup_mk(v, nlo, nhi)?;
            memo.insert(b, r);
            Some(r)
        }
        let mut budget = 256usize;
        go(self, b, &mut Map::default(), &mut budget)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_new() -> Self {
        Bools::new()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_atom(&mut self, atom: Atom, born: usize) -> Bool {
        self.atom(atom, born)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn test_ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        self.ite(f, g, h)
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        vars.into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    pub(super) fn vars(&self, b: Bool) -> Vec<u32> {
        let mut seen: Set<Bool> = Set::default();
        let mut have: Set<u32> = Set::default();
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if have.insert(v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    pub(super) fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    pub(super) fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        self.mk_bounded(v, lo, hi, MAX_NODES).unwrap_or(Bool::FALSE)
    }

    pub(super) fn mk_bounded(&mut self, v: u32, lo: Bool, hi: Bool, limit: usize) -> Option<Bool> {
        if lo == hi {
            return Some(lo);
        }
        let (found, at) = self.find_unique(v, lo, hi);
        if let Some(b) = found {
            return Some(b);
        }
        let h = unique_hash(v, lo, hi);
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return None;
        }
        if self.nodes.len() >= limit {
            // Per-call budget exhausted: abort without poisoning `self.overflow`.
            return None;
        }
        let b = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        if 2 * (self.nodes.len() - 2) > self.unique.len() {
            self.remake_unique(2 * self.unique.len());
        } else {
            self.unique[at] = unique_slot(h, b);
        }
        Some(b)
    }
}
