use super::bools::*;
use super::hash::*;

impl super::Bools {
    /// `unique` made again, with `slots` slots, from `nodes`.
    pub(super) fn remake_unique(&mut self, slots: usize) {
        self.unique.clear();
        self.unique.resize(slots, 0);
        let mask = slots - 1;
        for (b, &(v, lo, hi)) in self.nodes.iter().enumerate().skip(2) {
            let h = unique_hash(v, lo, hi);
            let mut at = h as usize & mask;
            while self.unique[at] != 0 {
                at = (at + 1) & mask;
            }
            self.unique[at] = unique_slot(h, Bool(b as u32));
        }
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    pub(super) fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    pub(super) fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        self.ite_bounded(f, g, h, MAX_NODES).unwrap_or(Bool::FALSE)
    }

    pub(super) fn ite_bounded(
        &mut self,
        mut f: Bool,
        mut g: Bool,
        mut h: Bool,
        limit: usize,
    ) -> Option<Bool> {
        if f == g {
            g = Bool::TRUE;
        }
        if f == h {
            h = Bool::FALSE;
        }
        if f == Bool::TRUE || g == h {
            return Some(g);
        }
        if f == Bool::FALSE {
            return Some(h);
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return Some(f);
        }
        if h == Bool::FALSE && g.0 < f.0 {
            std::mem::swap(&mut f, &mut g);
        } else if g == Bool::TRUE && h.0 < f.0 {
            std::mem::swap(&mut f, &mut h);
        }
        let slot = memo_slot(f, g, h, self.memo.len());
        let e = self.memo[slot];
        if e[0] == f.0 && e[1] == g.0 && e[2] == h.0 {
            return Some(Bool(e[3]));
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite_bounded(f0, g0, h0, limit)?;
        let hi = self.ite_bounded(f1, g1, h1, limit)?;
        let r = self.mk_bounded(v, lo, hi, limit)?;
        self.memo_put(f, g, h, r);
        Some(r)
    }

    pub(crate) fn and(&mut self, mut a: Bool, mut b: Bool) -> Bool {
        if a == Bool::FALSE || b == Bool::FALSE {
            return Bool::FALSE;
        }
        if a == Bool::TRUE {
            return b;
        }
        if b == Bool::TRUE || a == b {
            return a;
        }
        if b.0 < a.0 {
            std::mem::swap(&mut a, &mut b);
        }
        let slot = memo_slot(a, b, Bool::FALSE, self.memo.len());
        let e = self.memo[slot];
        if e[0] == a.0 && e[1] == b.0 && e[2] == Bool::FALSE.0 {
            return Bool(e[3]);
        }
        let (va, a0, a1) = self.nodes[a.0 as usize];
        let (vb, b0, b1) = self.nodes[b.0 as usize];
        let (v, lo, hi) = match va.cmp(&vb) {
            std::cmp::Ordering::Less => (va, self.and(a0, b), self.and(a1, b)),
            std::cmp::Ordering::Greater => (vb, self.and(a, b0), self.and(a, b1)),
            std::cmp::Ordering::Equal => (va, self.and(a0, b0), self.and(a1, b1)),
        };
        let r = self.mk(v, lo, hi);
        self.memo_put(a, b, Bool::FALSE, r);
        r
    }

    pub(crate) fn or(&mut self, mut a: Bool, mut b: Bool) -> Bool {
        if a == Bool::TRUE || b == Bool::TRUE {
            return Bool::TRUE;
        }
        if a == Bool::FALSE {
            return b;
        }
        if b == Bool::FALSE || a == b {
            return a;
        }
        if b.0 < a.0 {
            std::mem::swap(&mut a, &mut b);
        }
        let slot = memo_slot(a, Bool::TRUE, b, self.memo.len());
        let e = self.memo[slot];
        if e[0] == a.0 && e[1] == Bool::TRUE.0 && e[2] == b.0 {
            return Bool(e[3]);
        }
        let (va, a0, a1) = self.nodes[a.0 as usize];
        let (vb, b0, b1) = self.nodes[b.0 as usize];
        let (v, lo, hi) = match va.cmp(&vb) {
            std::cmp::Ordering::Less => (va, self.or(a0, b), self.or(a1, b)),
            std::cmp::Ordering::Greater => (vb, self.or(a, b0), self.or(a, b1)),
            std::cmp::Ordering::Equal => (va, self.or(a0, b0), self.or(a1, b1)),
        };
        let r = self.mk(v, lo, hi);
        self.memo_put(a, Bool::TRUE, b, r);
        r
    }

    pub(crate) fn not(&mut self, a: Bool) -> Bool {
        if a == Bool::FALSE {
            return Bool::TRUE;
        }
        if a == Bool::TRUE {
            return Bool::FALSE;
        }
        let slot = memo_slot(a, Bool::FALSE, Bool::TRUE, self.memo.len());
        let e = self.memo[slot];
        if e[0] == a.0 && e[1] == Bool::FALSE.0 && e[2] == Bool::TRUE.0 {
            return Bool(e[3]);
        }
        let (va, a0, a1) = self.nodes[a.0 as usize];
        let lo = self.not(a0);
        let hi = self.not(a1);
        let r = self.mk(va, lo, hi);
        self.memo_put(a, Bool::FALSE, Bool::TRUE, r);
        r
    }

    #[inline]
    pub(super) fn memo_put(&mut self, f: Bool, g: Bool, h: Bool, r: Bool) {
        self.memo_stored += 1;
        if self.memo_stored * 8 > self.memo.len() && self.memo.len() < MEMO_MAX {
            let grown = (self.memo.len() * 4).min(MEMO_MAX);
            let old = std::mem::replace(&mut self.memo, vec![[u32::MAX; 4]; grown]);
            for e in old.into_iter().filter(|e| e[0] != u32::MAX) {
                let at = memo_slot(Bool(e[0]), Bool(e[1]), Bool(e[2]), self.memo.len());
                self.memo[at] = e;
            }
            self.memo_stored = 0;
        }
        let slot = memo_slot(f, g, h, self.memo.len());
        self.memo[slot] = [f.0, g.0, h.0, r.0];
    }

    pub(crate) fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }
}
