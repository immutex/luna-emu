use super::*;

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let effects = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DEAD | COALESCE) != 0)
            .then(|| self.effects());
        let facts = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | COALESCE) != 0)
            .then(|| self.func_facts());
        let mut dead_clean = false;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            let effects = effects.as_deref().expect("effects computed");
            let facts = facts.as_ref().expect("facts computed");
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            // `merge`, `retype_float_phis`, and `drop_dead_insts` change no
            // branch target, so the dominator tree holds until `prune` or
            // `simplify_cfg` changes the CFG.
            let mut tree = None;
            for _ in 0..4 {
                let mut changed = false;
                if passes & FOLD != 0 {
                    changed |= self.factor_select_i1();
                }
                changed |= self.merge(passes, effects, facts, &mut tree);
                let mut reached = None;
                if passes & FOLD != 0 {
                    changed |= self.split_i64_pair_eq();
                    changed |= self.retype_float_phis();
                    changed |= self.simplify_guarded_uses(effects);
                    let pruned = self.prune();
                    changed |= pruned;
                    if changed {
                        dead_clean = false;
                    }
                    if passes & DEAD != 0 && !dead_clean {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        reached = Some(self.drop_dead_insts(effects));
                        dead_clean = true;
                    }
                    let simplified = self.simplify_cfg(reached);
                    if simplified {
                        dead_clean = false;
                    }
                    if pruned || simplified {
                        tree = None;
                    }
                    changed |= simplified;
                } else if changed {
                    dead_clean = false;
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & COALESCE != 0 {
            let effects = effects.as_deref().expect("effects computed");
            let facts = facts.as_ref().expect("facts computed");
            if self.coalesce_raw_loads(effects, facts) {
                dead_clean = false;
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    self.merge(passes, effects, facts, &mut None);
                }
            }
            if self.coalesce_raw_loads_i32(effects, facts) {
                dead_clean = false;
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    self.merge(passes, effects, facts, &mut None);
                }
            }
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                let effects = effects.as_deref().expect("effects computed");
                self.drop_dead_insts(effects);
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
    }
}
