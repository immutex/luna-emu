use super::bools::*;
use super::hash::*;

impl super::Bools {
    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    pub(super) fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    pub(super) fn restrict(
        &mut self,
        b: Bool,
        v: u32,
        value: bool,
        memo: &mut Map<Bool, Bool>,
    ) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || bv > v {
            return b;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let l = self.restrict(lo, v, value, memo);
        let h = self.restrict(hi, v, value, memo);
        let r = self.mk(bv, l, h);
        memo.insert(b, r);
        r
    }

    /// Whether more nodes were asked for than the table holds: every result since is wrong.
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// The variable of `atom` as a boolean, if any function so far depends on it.
    pub(crate) fn var(&mut self, atom: Atom) -> Option<Bool> {
        let v = *self.ids.get(&atom)?;
        Some(self.mk(v, Bool::FALSE, Bool::TRUE))
    }

    /// `b` with the variable `var` (a [`Self::var`]) replaced by the function `f`.
    pub(crate) fn compose(&mut self, b: Bool, var: Bool, f: Bool) -> Bool {
        let v = self.nodes[var.0 as usize].0;
        if v == TERMINAL {
            return b;
        }
        let hi = self.restrict(b, v, true, &mut Map::default());
        let lo = self.restrict(b, v, false, &mut Map::default());
        self.ite(f, hi, lo)
    }

    /// `b` with every atom born at a reverse-postorder index for which `gone` holds
    /// existentially quantified: what still holds for some value of those atoms.
    pub(crate) fn forget_where(&mut self, b: Bool, gone: &dyn Fn(usize) -> bool) -> Bool {
        pub(super) fn go(
            s: &mut Bools,
            b: Bool,
            gone: &dyn Fn(usize) -> bool,
            memo: &mut Map<Bool, Bool>,
        ) -> Bool {
            let (v, lo, hi) = s.nodes[b.0 as usize];
            if v == TERMINAL {
                return b;
            }
            if let Some(&r) = memo.get(&b) {
                return r;
            }
            let lo = go(s, lo, gone, memo);
            let hi = go(s, hi, gone, memo);
            let r = if gone(s.born[v as usize]) {
                s.or(lo, hi)
            } else {
                s.mk(v, lo, hi)
            };
            memo.insert(b, r);
            r
        }
        go(self, b, gone, &mut Map::default())
    }

    /// Variables forced by `known` on every satisfying assignment: `1` = forced false,
    /// `2` = forced true, `0` = not forced. Returns `None` when `known == Bool::FALSE`
    /// (every variable is implied true by `FALSE`) or empty vec when `known == Bool::TRUE`.
    pub(super) fn forced_vars(&self, known: Bool) -> Option<Vec<u8>> {
        if known == Bool::FALSE {
            return None;
        }
        if known == Bool::TRUE {
            return Some(Vec::new());
        }
        let n = self.atoms.len();
        if n == 0 {
            return Some(Vec::new());
        }
        let root_v = self.nodes[known.0 as usize].0 as usize;
        let mut branch_seen = vec![0u8; n];
        let mut diff = vec![0i32; n + 1];
        if root_v > 0 {
            diff[0] += 1;
            diff[root_v] -= 1;
        }
        let mut visited: Set<Bool> = Set::default();
        let mut stack = vec![known];
        visited.insert(known);
        while let Some(u) = stack.pop() {
            let (v, lo, hi) = self.nodes[u.0 as usize];
            if v == TERMINAL {
                continue;
            }
            let vu = v as usize;
            for (child, bit) in [(lo, 1u8), (hi, 2u8)] {
                if child == Bool::FALSE {
                    continue;
                }
                branch_seen[vu] |= bit;
                let cv = if child == Bool::TRUE {
                    n
                } else {
                    if visited.insert(child) {
                        stack.push(child);
                    }
                    self.nodes[child.0 as usize].0 as usize
                };
                if vu + 1 < cv {
                    diff[vu + 1] += 1;
                    diff[cv] -= 1;
                }
            }
        }
        let mut forced = vec![0u8; n];
        let mut skipped = 0i32;
        let mut any = false;
        for v in 0..n {
            skipped += diff[v];
            if skipped == 0 {
                let s = branch_seen[v];
                if s == 1 || s == 2 {
                    forced[v] = s;
                    any = true;
                }
            }
        }
        if any { Some(forced) } else { Some(Vec::new()) }
    }

    pub(super) fn restrict_many(
        &mut self,
        b: Bool,
        forced: &[u8],
        memo: &mut Map<Bool, Bool>,
    ) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let r = match forced.get(bv as usize).copied().unwrap_or(0) {
            1 => self.restrict_many(lo, forced, memo),
            2 => self.restrict_many(hi, forced, memo),
            _ => {
                let l = self.restrict_many(lo, forced, memo);
                let h = self.restrict_many(hi, forced, memo);
                self.mk(bv, l, h)
            }
        };
        memo.insert(b, r);
        r
    }

    pub(super) fn given_with(&mut self, b: Bool, forced: Option<&[u8]>) -> Bool {
        match forced {
            None => {
                // `known == FALSE` implies every variable is true: follow `hi` to terminal.
                let mut cur = b;
                loop {
                    let (v, _, hi) = self.nodes[cur.0 as usize];
                    if v == TERMINAL {
                        return cur;
                    }
                    cur = hi;
                }
            }
            Some([]) => b,
            Some(f) => {
                let mut memo: Map<Bool, Bool> = Map::default();
                self.restrict_many(b, f, &mut memo)
            }
        }
    }

    /// `b` with each atom that `known` decides replaced by its value.
    pub(super) fn given(&mut self, b: Bool, known: Bool) -> Bool {
        let forced = self.forced_vars(known);
        self.given_with(b, forced.as_deref())
    }
}
