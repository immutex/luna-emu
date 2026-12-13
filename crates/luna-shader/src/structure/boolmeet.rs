use super::bools::*;
use super::hash::*;

/// Which two-function question [`Bools::pair_in`] asks of a pair: whether the
/// first implies the second, or whether the two are disjoint. Only the
/// disjoint question swaps the pair into one order for its `seen` set (the
/// relation is symmetric); implication's direction is the question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PairMode {
    Implies,
    Disjoint,
}

impl super::Bools {
    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// [`Self::meet`], which looks up in `seen` what earlier calls on these
    /// `Bools` found out and adds what it finds. Where `meet` answers that no
    /// lane satisfies them, so does this; it can also answer so where `meet`
    /// gives up.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    /// [`Self::meet_seen`] with `budget` case splits.
    pub(super) fn meet_within(
        &self,
        all: &[(Bool, bool)],
        mut budget: usize,
        seen: &mut Meets,
    ) -> bool {
        let mut work = all
            .iter()
            .map(|&(b, holds)| b.0 << 1 | u32::from(holds))
            .collect();
        self.meet_in(0, &mut work, &mut budget, seen)
    }

    /// The search of [`Self::meet`] for the conditions `work[at..]` (a node
    /// doubled, plus one where it must hold), which it takes off `work`.
    ///
    /// The search is a case split on the top variable, and the cofactors of
    /// a few large functions come down to the same conditions over and over
    /// (a block's reach under a mask and under its negation share most of
    /// their nodes), so splitting each anew is exponential where the
    /// distinct conditions are few. `seen` keeps the conditions that no lane
    /// satisfies, and meeting one of them again costs nothing: the budget
    /// counts the splits this search makes, and it gives up only when the
    /// distinct conditions are that many. A search that splitting everything
    /// anew gives up for the paths through one large condition (a block's
    /// reach beside two small masks that exclude each other) finishes; and
    /// where splitting anew finds that no lane satisfies the conditions,
    /// this one finds the same.
    pub(super) fn meet_in(
        &self,
        at: usize,
        work: &mut Vec<u32>,
        budget: &mut usize,
        seen: &mut Meets,
    ) -> bool {
        // Constants either fail or say nothing.
        let mut kept = at;
        for i in at..work.len() {
            let (b, holds) = (work[i] >> 1, work[i] & 1 != 0);
            if b > Bool::TRUE.0 {
                work[kept] = work[i];
                kept += 1;
            } else if (b == Bool::TRUE.0) != holds {
                work.truncate(at);
                return false;
            }
        }
        work.truncate(kept);
        if kept == at || *budget == 0 {
            work.truncate(at);
            return true;
        }
        // As a set: neither order nor repeats change the search.
        work[at..].sort_unstable();
        let mut end = at + 1;
        for i in at + 1..kept {
            if work[i] != work[end - 1] {
                work[end] = work[i];
                end += 1;
            }
        }
        work.truncate(end);
        if seen.none.contains(&work[at..]) {
            work.truncate(at);
            return false;
        }
        *budget -= 1;
        let top = |code: u32| self.nodes[(code >> 1) as usize].0;
        let v = work[at..].iter().map(|&c| top(c)).min().expect("not empty");
        let mut found = false;
        for value in [false, true] {
            for i in at..end {
                let (lo, hi) = self.split(Bool(work[i] >> 1), v);
                work.push((if value { hi } else { lo }).0 << 1 | work[i] & 1);
            }
            if self.meet_in(end, work, budget, seen) {
                found = true;
                break;
            }
        }
        if !found && seen.none.len() < MAX_MEETS {
            seen.none.insert(work[at..end].into());
        }
        work.truncate(at);
        found
    }

    pub(crate) fn implies(&self, a: Bool, b: Bool) -> bool {
        if a == Bool::FALSE || b == Bool::TRUE || a == b {
            return true;
        }
        if a == Bool::TRUE || b == Bool::FALSE {
            return false;
        }
        let mut seen: Set<(Bool, Bool)> = Set::default();
        self.implies_with(a, b, &mut seen)
    }

    pub(super) fn implies_with(&self, a: Bool, b: Bool, seen: &mut Set<(Bool, Bool)>) -> bool {
        if a == Bool::FALSE || b == Bool::TRUE || a == b {
            return true;
        }
        if a == Bool::TRUE || b == Bool::FALSE {
            return false;
        }
        seen.clear();
        self.implies_in(a, b, seen)
    }

    pub(super) fn implies_in(&self, a: Bool, b: Bool, seen: &mut Set<(Bool, Bool)>) -> bool {
        self.pair_in(PairMode::Implies, a, b, seen)
    }

    /// The shared search of [`Self::implies_in`] and [`Self::disjoint_in`]: split
    /// both functions at their top variable and ask the question of both cofactors.
    fn pair_in(
        &self,
        mode: PairMode,
        mut a: Bool,
        mut b: Bool,
        seen: &mut Set<(Bool, Bool)>,
    ) -> bool {
        match mode {
            PairMode::Implies => {
                if a == Bool::FALSE || b == Bool::TRUE || a == b {
                    return true;
                }
                if a == Bool::TRUE || b == Bool::FALSE {
                    return false;
                }
            }
            PairMode::Disjoint => {
                if a == Bool::FALSE || b == Bool::FALSE {
                    return true;
                }
                if a == Bool::TRUE || b == Bool::TRUE || a == b {
                    return false;
                }
                if b.0 < a.0 {
                    std::mem::swap(&mut a, &mut b);
                }
            }
        }
        if !seen.insert((a, b)) {
            return true;
        }
        let v = self.nodes[a.0 as usize].0.min(self.nodes[b.0 as usize].0);
        let (a0, a1) = self.split(a, v);
        let (b0, b1) = self.split(b, v);
        self.pair_in(mode, a0, b0, seen) && self.pair_in(mode, a1, b1, seen)
    }

    pub(super) fn disjoint_with(&self, a: Bool, b: Bool, seen: &mut Set<(Bool, Bool)>) -> bool {
        if a == Bool::FALSE || b == Bool::FALSE {
            return true;
        }
        if a == Bool::TRUE || b == Bool::TRUE || a == b {
            return false;
        }
        seen.clear();
        self.disjoint_in(a, b, seen)
    }

    pub(super) fn disjoint_in(
        &self,
        a: Bool,
        b: Bool,
        seen: &mut Set<(Bool, Bool)>,
    ) -> bool {
        self.pair_in(PairMode::Disjoint, a, b, seen)
    }
}
