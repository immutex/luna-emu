use super::bools::*;
use super::checkred::*;
use super::hash::*;
use super::reordered::*;
use super::structfn::*;
use super::structured::*;
use super::*;

impl<'a> super::Lanes<'a> {
    pub(super) fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let phi_joins = std::mem::take(&mut self.phi_joins);
        let mut phi_masks = HashMap::with_capacity(phi_joins.len());
        // (per joined mask: its block, and what each edge brings where the edge is taken;
        // only where a stripped form left a branch out)
        let sites = crate::ir::left(self.p);
        let mut joined: Vec<(Value, usize, Vec<Bool>)> = Vec::new();
        for pj in phi_joins {
            let mut brought = Vec::new();
            let incoming: Vec<Bool> = pj
                .args
                .into_iter()
                .enumerate()
                .map(|(n, a)| {
                    let (q, taken) = self.incoming[pj.block][n];
                    let e = self.edge(cond[q], q, taken);
                    let m = self.mask(a).0;
                    if !sites.is_empty() {
                        brought.push(self.b.and(m, e));
                    }
                    self.b.given(m, e)
                })
                .collect();
            if !sites.is_empty() {
                joined.push((pj.id, pj.block, brought));
            }
            phi_masks.insert(pj.id, incoming);
        }
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let mut forced_cache: Map<Bool, Option<Vec<u8>>> = Map::default();
        let mut gcache: Map<(Bool, Bool), Option<Bool>> = Map::default();
        let mut bdd_seen: Set<(Bool, Bool)> = Set::default();
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                let cn = cond[n];
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), _) => *gcache.entry((e, cn)).or_insert_with(|| {
                            if b.implies_with(cn, e, &mut bdd_seen) {
                                None
                            } else {
                                let f = forced_cache.entry(cn).or_insert_with(|| b.forced_vars(cn));
                                Some(b.given_with(e, f.as_deref()))
                            }
                        }),
                    })
                    .collect()
            })
            .collect();
        let mut when_cache: Map<(Bool, Bool), Bool> = Map::default();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => {
                    let w = self.when[n].unwrap_or(Bool::FALSE);
                    let cn = cond[n];
                    let when = *when_cache.entry((w, cn)).or_insert_with(|| {
                        let f = forced_cache.entry(cn).or_insert_with(|| b.forced_vars(cn));
                        b.given_with(w, f.as_deref())
                    });
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    }
                }
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        // Exports go by low dword. A low dword read with two high dwords
        // (one rewritten alone) names no one mask: it is left out, so
        // lowering refuses what reads it instead of taking the other
        // pair's lanes 32-63. Not where the low dword holds a number: see
        // the shortcut in `mask`.
        let (mut high, mut split) = (Map::default(), HashSet::new());
        let keys = self.masks.keys().chain(self.other.keys());
        for &(lo, hi) in keys.chain(&self.seen) {
            if *high.entry(lo).or_insert(hi) != hi {
                split.insert(lo);
            }
        }
        self.masks.retain(|k, _| !split.contains(&k.0));
        self.active.retain(|lo| !split.contains(lo));
        let (left, revived, leaks) = self.finish_sites(&sites, &joined, cond, execs);
        if !sites.is_empty() && self.b.overflow {
            return Err(TOO_LARGE);
        }
        Ok(Structured {
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 {
                self.masks
            } else {
                Map::default()
            },
            active: self.active,
            wide: self.wide,
            wave_any: self.wave_any,
            scc_some: self
                .scc_lane
                .iter()
                .filter(|(scc, _)| !self.scc_every.contains(scc))
                .map(|(&scc, &m)| (scc, m))
                .collect(),
            phi_masks,
            left,
            revived,
            leaks,
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
        })
    }

    /// The `left`/`revived`/`leaks` of the stripped-form sites: what each site's
    /// region hands on, in site order (the same BDD operations in the same order).
    fn finish_sites(
        &mut self,
        sites: &[crate::ir::Left],
        joined: &[(Value, usize, Vec<Bool>)],
        cond: &[Bool],
        execs: &[Vec<Option<Bool>>],
    ) -> (
        HashMap<usize, Bool>,
        HashSet<(usize, usize)>,
        HashSet<usize>,
    ) {
        let blocks = &self.p.blocks;
        let mut left = HashMap::new();
        let mut revived = HashSet::new();
        let mut leaks = HashSet::new();
        for site in sites {
            let Some(gone) = self.left[site.block] else {
                continue;
            };
            let stayed = self.b.not(gone);
            // Masks joined inside the region (the lanes still in a loop, the lanes of
            // either arm of a branch) hold only lanes that stayed if every edge brings
            // only such lanes, taking the same of the other joins: the largest set of
            // joins for which that holds, found by dropping the ones that fail.
            let mut tame: Vec<usize> = (0..joined.len())
                .filter(|&j| site.region[joined[j].1])
                .collect();
            let mut known;
            loop {
                known = Bool::TRUE;
                for &j in &tame {
                    let born = self.index[joined[j].1];
                    let phi = self.b.atom(Atom::Phi(joined[j].0), born);
                    let not = self.b.not(phi);
                    let within = self.b.or(not, stayed);
                    known = self.b.and(known, within);
                }
                let before = tame.len();
                tame.retain(|&j| {
                    joined[j].2.iter().all(|&m| {
                        let m = self.b.and(m, known);
                        self.b.implies(m, stayed)
                    })
                });
                if tame.len() == before {
                    break;
                }
            }
            for x in (0..blocks.len()).filter(|&x| site.region[x]) {
                for (i, e) in execs[x].iter().enumerate() {
                    let &Some(e) = e else { continue };
                    let e = self.b.and(e, cond[x]);
                    let e = self.b.and(e, known);
                    if !self.b.implies(e, stayed) {
                        revived.insert((x, i));
                    }
                }
            }
            // EXEC as the region leaves it: joined after the region from one of its blocks, or
            // written in it and read after it. (A pair no instruction reads as a mask is no
            // one's EXEC.)
            let wave64 = self.p.wave64;
            let mut handed: Vec<(Key, Bool)> = Vec::new();
            for (t, block) in blocks.iter().enumerate().filter(|(t, _)| !site.region[*t]) {
                let arg = |reg: Reg, n: usize| {
                    block.phis.iter().find(|f| f.reg == reg).map(|f| f.args[n])
                };
                for n in 0..self.incoming[t].len() {
                    let (q, taken) = self.incoming[t][n];
                    if !site.region[q] {
                        continue;
                    }
                    let Some(lo) = arg(Reg::S(EXEC), n) else {
                        continue;
                    };
                    let hi = if wave64 {
                        arg(Reg::S(EXEC + 1), n).unwrap_or(lo)
                    } else {
                        lo
                    };
                    let e = self.edge(cond[q], q, taken);
                    handed.push(((lo, hi), e));
                }
                for inst in &block.insts {
                    let Some(k) = self.key(|r| inst.read(r), EXEC) else {
                        continue;
                    };
                    let made = self.defs.get(&k.0).or(self.phis.get(&k.0)).map(|d| d.0);
                    if made.is_some_and(|x| site.region[x]) {
                        handed.push((k, Bool::TRUE));
                    }
                }
            }
            for (k, e) in handed {
                let Some(&m) = self.masks.get(&k).or(self.other.get(&k)) else {
                    continue;
                };
                let m = self.b.and(m, e);
                let m = self.b.and(m, known);
                if !self.b.implies(m, stayed) {
                    leaks.insert(site.block);
                }
            }
            left.insert(site.block, self.b.given(gone, cond[site.block]));
        }
        (left, revived, leaks)
    }

    pub(super) fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    pub(super) fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    pub(super) fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    pub(super) fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let (m, derived) = match self.join(k) {
            Some(join) => join,
            None => {
                let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write the pass does not follow leaves there.
                let exec_write = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    })
                };
                let derived = exec_write(lo, k.0) || exec_write(hi, k.1);
                // The atom holds both dwords as read here, so each lane
                // tests its own half however the two were written.
                let m = m.unwrap_or_else(|| {
                    let born = self.born(k.0).max(self.born(k.1));
                    self.b.atom(Atom::Opaque(k.0, k.1), born)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    pub(super) fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let block = match (lo, hi) {
            (Some((a, _)), Some((b, _))) if a != b => return None,
            (Some((b, _)), _) | (_, Some((b, _))) => b,
            _ => return None,
        };
        let target = &p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)))
            .collect();
        let id = lo.map_or(k.1, |_| k.0);
        let mut derived = self.derived_phis.contains(&id);
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            } else {
                self.seen.push(a);
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            let mut bdd_seen: Set<(Bool, Bool)> = Set::default();
            for value in [true, false] {
                let b = &mut self.b;
                let holds = forward.iter().all(|&(e, m)| {
                    if value {
                        b.implies_with(e, m, &mut bdd_seen)
                    } else {
                        b.disjoint_with(e, m, &mut bdd_seen)
                    }
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        derived,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        if self.phi_join_ids.insert(id) {
            self.phi_joins.push(PhiJoin {
                block,
                id,
                derived,
                args,
            });
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }
}
