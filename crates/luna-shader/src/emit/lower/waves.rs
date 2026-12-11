use super::*;

impl<'a> Lower<'a> {
    /// The code of `b`, a node of [`Self::reordered`] (`reordered`) or of the
    /// structurisation's table, node by node: a node's code is made once per block.
    pub(super) fn lowered(&mut self, b: Bool, reordered: bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, reordered, b)) {
            return Ok(v);
        }
        let node = if reordered {
            self.reordered.node(b)
        } else {
            self.x.st.bools.node(b)
        };
        let (atom, lo, hi) = node.expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.lowered(h, reordered, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.lowered(l, reordered, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.lowered(l, reordered, at)?;
                let h = self.lowered(h, reordered, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, reordered, b), v);
        Ok(v)
    }

    pub(super) fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            Atom::QuadLive(v) => self.quad_live(v),
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit, lanes 32-63 in the high dword the
            // use reads. A dword with no number refuses the program.
            Atom::Opaque(lo, hi) if self.console_lanes => {
                let word = |l: &mut Self, v: Value| match l.get(v)? {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(self, lo)?;
                let hi = if self.x.native.wave64 {
                    Some(word(self, hi)?)
                } else {
                    None
                };
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            Atom::Opaque(..) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// A console wave64 program in host waves of 32: the first console thread of this host wave
    /// (0, 32, 64, ...). A GPU need not give a host wave consecutive thread indices (NVIDIA's
    /// 8 x 8 groups), so each wave takes the next 32 from an LDS counter instead: every thread
    /// zeroes it, the group meets, each wave's first lane adds 32 and the wave takes what it
    /// found. Branch-free, in the entry block, which every thread runs.
    pub(super) fn wave_base(&mut self) -> Option<V> {
        let slot = self.halves?;
        if let Some(v) = self.wave_base {
            return Some(v);
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, ptr, zero);
        self.group_sync(e);
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let first = self.s.m.cmp(e, pred::EQ, lane, zero);
        let k32 = self.s.m.i32(32);
        let add = self.s.m.select(e, first, k32, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        let base = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[old],
        );
        self.s.flags |= flags::WAVE_OPS;
        self.wave_base = Some(base);
        Some(base)
    }

    /// The console thread index of this thread in the group: `wave_base` plus the host lane
    /// (host waves of 32), else the wave's first thread index rounded down plus the lane.
    pub(super) fn console_thread(&mut self) -> V {
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        if let Some(base) = self.wave_base() {
            return self.s.m.bin(e, Bin::Add, base, lane);
        }
        let flat = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let first = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[flat],
        );
        let wave = self.s.wave_size.unwrap_or(32);
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        self.s.m.bin(e, Bin::Add, base, lane)
    }

    /// This thread's console lane (0..63): its relabelled thread index (`thread_id`), whose host
    /// wave holds a 32-aligned run of console lanes. Without `exchange`: the host lane.
    pub(super) fn console_lane(&mut self) -> V {
        if self.exchange.is_none() {
            return self.lane_index();
        }
        if let Some(v) = self.clane {
            return v;
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let f = self.console_thread();
        let _ = i32t;
        let k63 = self.s.m.i32(63);
        let cl = self.s.m.bin(e, Bin::And, f, k63);
        self.s.flags |= flags::WAVE_OPS;
        self.clane = Some(cl);
        cl
    }

    /// A group barrier with an LDS fence in `block`.
    pub(super) fn group_sync(&mut self, block: usize) {
        self.meets.push(self.ir_block(block));
        let mode = self.s.m.i32(MEETING_MODE);
        let void = self.s.t.void;
        self.s
            .op(block, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// The IR block whose lowering made DXIL block `block`: the block being lowered, or an
    /// earlier one whose last DXIL block it is (a mask exchanged where it was written).
    pub(super) fn ir_block(&self, block: usize) -> usize {
        if block == self.cur {
            return self.cur_ir;
        }
        (0..self.tail.len())
            .find(|&b| self.tail[b] == Some(block) || self.block[b] == Some(block))
            .unwrap_or(self.cur_ir)
    }

    /// Exchanges wave-uniform `vals` between the halves at `bases` (one
    /// 2-dword slot per value, [`Self::exchange_pair`]): store each at its
    /// half's dword, one group barrier, load both halves of each, and the
    /// barrier again (the slots are written again only after every thread
    /// read them). Returns (lower half's, upper half's) per value.
    pub(super) fn exchange_vals(&mut self, at: usize, bases: &[V], vals: &[V]) -> Vec<(V, V)> {
        debug_assert_eq!(bases.len(), vals.len());
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let lds = self.s.lds();
        for (&base, &val) in bases.iter().zip(vals) {
            let index = self.s.m.bin(at, Bin::Add, base, half);
            let ptr = self.s.m.element(at, lds, index);
            self.s.m.store(at, ptr, val);
        }
        self.group_sync(at);
        let one = self.s.m.i32(1);
        let mut out = Vec::with_capacity(bases.len());
        for &base in bases {
            let k1 = self.s.m.bin(at, Bin::Add, base, one);
            let p0 = self.s.m.element(at, lds, base);
            let p1 = self.s.m.element(at, lds, k1);
            out.push((self.s.m.load(at, p0), self.s.m.load(at, p1)));
        }
        self.group_sync(at);
        out
    }

    /// `exchange`: each host wave gives `mine` (the same in all its lanes) for its half; both get
    /// (lower half's, upper half's). A group with no upper half gets 0 for it.
    pub(super) fn exchange_halves(&mut self, at: usize, mine: V) -> (V, V) {
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(a, b, _)| (*a, *b, ())) else {
            let z = self.s.m.i32(0);
            return (mine, z);
        };
        if small {
            let z = self.s.m.i32(0);
            return (mine, z);
        }
        if self.local {
            // each host wave on its own: its half holds `mine`, the other nothing
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            let lo = self.s.m.select(at, upper, z, mine);
            let hi = self.s.m.select(at, upper, mine, z);
            return (lo, hi);
        }
        // the pair of dwords of this thread's console wave, exchanged for both halves
        let pair = self.exchange_pair(slot);
        self.exchange_vals(at, &[pair], &[mine])[0]
    }

    /// The first of the two exchange dwords of this thread's console wave (made in the entry
    /// block): a group of several console waves has a pair for each.
    pub(super) fn exchange_pair(&mut self, slot: u32) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let one = self.s.m.i32(1);
        let twice = self.s.m.bin(e, Bin::Shl, wave, one);
        let base = self.s.m.i32(slot);
        let v = self.s.m.bin(e, Bin::Add, base, twice);
        self.pair = Some(v);
        v
    }

    /// The first dword of the second exchange slot (`exchange_extra`) for this thread's
    /// console wave, computed once in the entry block.
    pub(super) fn exchange_pair_extra(&mut self, slot: u32, extra: u32) -> V {
        if let Some(v) = self.pair_extra {
            return v;
        }
        let pair = self.exchange_pair(slot);
        let e = self.s.entry;
        let delta = self.s.m.i32(extra - slot);
        let v = self.s.m.bin(e, Bin::Add, pair, delta);
        self.pair_extra = Some(v);
        v
    }

    /// P4-4 (4.1): exchanges two wave-uniform dwords `(a, b)` between the two 32-lane
    /// halves of a console wave64 in a single pair of group barriers (4 -> 2 barriers)
    /// when `exchange_extra` fits within the 32 KiB LDS budget; otherwise falls back
    /// cleanly to two `exchange_halves` calls.
    pub(super) fn exchange_halves_pair(&mut self, at: usize, a: V, b: V) -> ((V, V), (V, V)) {
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(a, b, _)| (*a, *b, ())) else {
            let z = self.s.m.i32(0);
            return ((a, z), (b, z));
        };
        if small || self.local {
            return (self.exchange_halves(at, a), self.exchange_halves(at, b));
        }
        let Some(extra) = self.exchange_extra else {
            return (self.exchange_halves(at, a), self.exchange_halves(at, b));
        };
        let pair_a = self.exchange_pair(slot);
        let pair_b = self.exchange_pair_extra(slot, extra);
        let r = self.exchange_vals(at, &[pair_a, pair_b], &[a, b]);
        (r[0], r[1])
    }

    /// P4-4 (4.4): unified Wave64-emulated ballot of `m` (or `!m` when `negated` is true)
    /// returning `(lo_u32, hi_u32)` and caching per `(ir_blk, m, negated)` when `can_cache`
    /// holds (unguarded top-level spine or finished `tail[b]` / `entry`).
    pub(super) fn wave64_ballot(
        &mut self,
        ir_blk: Option<usize>,
        at: usize,
        m: Bool,
        negated: bool,
        can_cache: bool,
    ) -> Result<(V, V), Why> {
        let key = (ir_blk, m, negated);
        if can_cache && let Some(&xy) = self.wave64_ballots.get(&key) {
            return Ok(xy);
        }
        let mut bit = self.boolean(m, at)?;
        if negated {
            let t = self.s.m.bool(true);
            bit = self.s.m.bin(at, Bin::Xor, bit, t);
        }
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self
            .s
            .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let half = self.s.m.extract(at, r, 0);
        let xy = self.exchange_halves(at, half);
        if can_cache {
            self.wave64_ballots.insert(key, xy);
        }
        Ok(xy)
    }

    /// The DXIL block a ballot of a value made in `made` runs in: the entry
    /// block for a program input, the current block for this block's own,
    /// else the tail of the block that made it.
    pub(super) fn ballot_at(&self, made: Option<usize>) -> Result<usize, Why> {
        match made {
            None => Ok(self.s.entry),
            Some(b) if b == self.cur_ir => Ok(self.cur),
            Some(b) => self.tail[b].ok_or("a lane mask written after its use"),
        }
    }

    /// Whether a ballot made in `made` (run at [`Self::ballot_at`]) may be
    /// cached: a finished block's ballot, or this block's own taken
    /// unguarded and unspanned.
    pub(super) fn ballot_can_cache(&self, made: Option<usize>) -> bool {
        made != Some(self.cur_ir) || (self.span.is_none() && self.guard_depth == 0)
    }

    /// [`Self::wave64_ballot`] compared against 0 as `any` requires: some
    /// lane holds (or, negated by the caller, every lane does: the negated
    /// ballot is empty).
    pub(super) fn wave64_test(
        &mut self,
        ir_blk: Option<usize>,
        at: usize,
        m: Bool,
        negated: bool,
        can_cache: bool,
        any: bool,
    ) -> Result<V, Why> {
        let (lo, hi) = self.wave64_ballot(ir_blk, at, m, negated, can_cache)?;
        let both = self.s.m.bin(at, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self
            .s
            .m
            .cmp(at, if any { pred::NE } else { pred::EQ }, both, z))
    }

    /// `v_readfirstlane_b32` across the two host waves of a console wave64
    /// ([`Self::first_lane`]). On a cache hit the guard's ballot for this
    /// block (keyed by its guard boolean) is already known and only the
    /// lane value crosses; on a miss the ballot dword and the value cross
    /// in one paired exchange, and the ballot is cached when `can_cache`
    /// — which needs a DPP-free instruction (a DPP-modified guard ballots
    /// a different predicate than the block guard the cache is keyed by)
    /// in an unguarded, unspanned, non-inner position.
    pub(super) fn readfirstlane_exchanged(
        &mut self,
        a: V,
        guard: Option<V>,
        g_bool: Option<Bool>,
        dpp_free: bool,
    ) -> V {
        let c = self.cur;
        let can_cache = dpp_free
            && guard.is_some()
            && g_bool.is_some()
            && self.span.is_none()
            && self.guard_depth == 0
            && self.inner.get(self.cur_ir).copied().flatten().is_none();
        let hit = can_cache
            .then(|| {
                self.wave64_ballots
                    .get(&(Some(self.cur_ir), g_bool.expect("checked"), false))
                    .copied()
            })
            .flatten();
        let ((lo_has, hi_has), (lo, hi)) = match hit {
            Some((lo_b, hi_b)) => {
                let cl = self.console_lane();
                let k32 = self.s.m.i32(32);
                let is_lo = self.s.m.cmp(c, pred::IULT, cl, k32);
                let my_half = self.s.m.select(c, is_lo, lo_b, hi_b);
                let mine = self.first_lane_from_half_ballot(a, my_half);
                ((lo_b, hi_b), self.exchange_halves(c, mine))
            }
            None => {
                let fl = self.first_lane(a, guard);
                let i32t = self.s.t.i32;
                let has_or_ballot = match fl.ballot_lo {
                    Some(w) => w,
                    None => self.s.m.cast(c, Cast::ZExt, fl.any, i32t),
                };
                let ((lo_has, hi_has), (lo, hi)) =
                    self.exchange_halves_pair(c, has_or_ballot, fl.value);
                if can_cache && fl.ballot_lo.is_some() {
                    self.wave64_ballots.insert(
                        (Some(self.cur_ir), g_bool.expect("checked"), false),
                        (lo_has, hi_has),
                    );
                }
                ((lo_has, hi_has), (lo, hi))
            }
        };
        let z = self.s.m.i32(0);
        let in_lo = self.s.m.cmp(c, pred::NE, lo_has, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi_has, z);
        // neither half has a lane in EXEC: the console reads lane 0
        let hi = self.s.m.select(c, in_hi, hi, lo);
        self.s.m.select(c, in_lo, lo, hi)
    }

    /// The console's decision of the branch closing IR block `b`, which the wave takes
    /// together ([`Structured::wide`]): `when` is the lane's own bit, and the branch is taken
    /// when some lane's `when` holds (`execnz`, `vccnz`, SCC of a mask operation set) or
    /// when every lane's does (`execz`, `vccz`, that SCC clear), [`Structured::wave_any`].
    /// Each host wave asks its lanes and the halves exchange the answers, so both go the
    /// same way and can meet again inside the branch.
    /// SCC of a mask operation as data ([`Structured::scc_some`]): whether some lane of the
    /// console wave has its bit of the result, asked where the operation stands. The lanes
    /// that are elsewhere have no bit (the result is ANDed with EXEC or is EXEC), so with
    /// the console's waves the host wave's answer is the console's; two host waves of 32
    /// exchange theirs, which needs every lane there.
    pub(super) fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        // (not for a console wave cut into host waves that do not exchange)
        if !self.console_lanes || self.local || self.exchange.is_none() && self.halves.is_some() {
            return Err(LANE_MASK);
        }
        let made = self.def_block.get(&scc).copied();
        let at = self.ballot_at(made)?;
        if !self.exchange.as_ref().is_some_and(|e| !e.1) {
            let bit = self.boolean(m, at)?;
            let i1t = self.s.t.i1;
            let some = self
                .s
                .op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[bit]);
            self.s.flags |= flags::WAVE_OPS;
            return Ok(some);
        }
        if !made.is_none_or(|b| self.all_lanes(b)) {
            need(made.unwrap_or(0));
            return Err("a lane mask exchanged where not every lane runs");
        }
        let can_cache = self.ballot_can_cache(made);
        self.wave64_test(made, at, m, false, can_cache, true)
    }

    pub(super) fn wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        const WHY: Why = "a wave-wide branch where not every lane runs";
        let any = self
            .x
            .st
            .wave_any
            .get(b)
            .copied()
            .flatten()
            .ok_or("a wave-wide branch on a scalar condition")?;
        if self.exchange.is_none()
            && self.halves.is_none()
            && self.console_lanes
            && self.mask_data == MaskData::Console
        {
            // The host's waves are the console's: the wave's own answer. The lanes that are
            // elsewhere have no bit set, as on the console, so "some lane" needs no one but
            // the lanes here, and "every lane's bit is clear" is true of the others anyway.
            let c = self.cur;
            let mine = self.boolean(when, c)?;
            let i1t = self.s.t.i1;
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any {
                ("waveAnyTrue", 113)
            } else {
                ("waveAllTrue", 114)
            };
            return Ok(self.s.op(c, name, Attr::NoUnwind, i1t, code, &[mine]));
        }
        if self.local || !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Err(WHY);
        }
        if !self.all_lanes(b) {
            need(b);
            return Err(WHY);
        }
        let c = self.cur;
        let can_cache = self.span.is_none() && self.guard_depth == 0;
        // For `any == false` (every lane satisfies `when`), ballot `!when` and test
        // `(lo_not | hi_not) == 0` so partial waves (`group % 64 != 0`) are exact.
        let (target_b, negated) = if any {
            (when, false)
        } else if let Some(not_when) = self.x.st.bools.lookup_not(when) {
            (not_when, false)
        } else {
            (when, true)
        };
        self.wave64_test(Some(b), c, target_b, negated, can_cache, any)
    }

    /// Whether every lane runs IR block `b` (always true without `exchange`).
    pub(super) fn all_lanes(&self, b: usize) -> bool {
        self.exchange
            .as_ref()
            .is_none_or(|(_, _, all)| all.get(b).copied().unwrap_or(false))
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64), by its console lane: with a console
    /// wave cut into host waves of 32 (`halves`), a host wave's lanes are 32 of the console's
    /// (`console_thread`), not 0..31.
    pub(super) fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let lane = if self.exchange.is_some() {
            self.console_lane()
        } else if self.halves.is_some() {
            let f = self.console_thread();
            let k63 = self.s.m.i32(63);
            self.s.m.bin(self.s.entry, Bin::And, f, k63)
        } else {
            self.s.op(
                at,
                "waveGetLaneIndex",
                Attr::ReadOnly,
                self.s.t.i32,
                111,
                &[],
            )
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    pub(super) fn guard(&mut self, b: usize, i: usize) -> Result<Option<V>, Why> {
        if self.unguarded {
            return Ok(None);
        }
        let g = match self.x.st.guards[b][i] {
            None => None,
            Some(g) => Some(self.boolean(g, self.cur)?),
        };
        // Behind a branch a stripped form left out, a lane that was not in EXEC there
        // writes and stores nothing, whatever the guard says: no instruction of the region
        // runs such a lane on the console (`settle_left`), and here it may have come by a
        // way (`ir::ways`, the scalars of a wave that skipped its loads) that the guard's
        // path conditions do not describe.
        let Some(Gone { stays, .. }) = self.gone(b)? else {
            return Ok(g);
        };
        let Some(g) = g else { return Ok(Some(stays)) };
        if let Some(&both) = self.live_guards.get(&(self.cur, g)) {
            return Ok(Some(both));
        }
        let both = self.s.m.bin(self.cur, Bin::And, g, stays);
        self.live_guards.insert((self.cur, g), both);
        Ok(Some(both))
    }

    /// Whether this thread's wave is gone in IR block `b`, and its lane ([`Gone`]): `None`
    /// where no branch left out by a stripped form lies before `b` ([`crate::ir::left`]).
    ///
    /// The console's wave takes such a branch when none of its lanes is left in EXEC and
    /// then runs nothing of the region behind it. Here every lane goes on, so that the
    /// group's barriers in the region are reached by all of its threads; and what the
    /// console does not run must not happen. At an early-out a gone wave ends where every
    /// lane of its host wave stands at the branch together ([`Gone::ended`]). Else it walks
    /// the region inert: its memory loads are skipped ([`Span`]), its writes and stores
    /// are held off lane by lane ([`Self::guard`]), and its loops are left at their next
    /// test ([`Self::exit`]). The wave's scalars are then not the console's (the loads give
    /// zero), which nothing sees: no instruction of the region runs a lane that was not in
    /// EXEC at the branch, and none after it reads a scalar the region wrote
    /// ([`Self::settle_left`], `ir::without_skips`).
    ///
    /// Who answers "no lane is left":
    /// - the host wave, by a ballot of its lanes, where the region holds no meeting of the
    ///   group. Nothing the wave does or leaves undone there reaches another wave, and its
    ///   own lanes are all masked, so it may go its own way through the region whether or
    ///   not the other half of its console wave has lanes.
    /// - where the region holds a meeting (an exchange between the halves of a console
    ///   wave, a barrier before an LDS access, the title's own barrier), each host wave puts
    ///   its ballot in its dword of group memory, the group meets, and every thread reads
    ///   back; the group meets again before the dwords are written anew. In a group of one
    ///   console wave that answer is the console's own test. In a group of several, each
    ///   console wave reads its own two dwords where it ends at the branch (the threads that
    ///   have not ended meet without it, as on the console) or where every meeting of the
    ///   region lies on every way through it and in none of its loops (an inert wave meets
    ///   as often as a live one); elsewhere every thread reads all of them, and a console
    ///   wave with no lane left walks the region as before while another wave of its group
    ///   has one: that case is not exact.
    ///
    /// A branch nested in the region of another is gone where its own answer says so or
    /// the outer one's did.
    pub(super) fn gone(&mut self, b: usize) -> Result<Option<Gone>, Why> {
        let Some(k) = self.inner.get(b).copied().flatten() else {
            return Ok(None);
        };
        self.gone_site(k)
    }

    /// [`Self::gone`] behind branch `k` of `left`.
    pub(super) fn gone_site(&mut self, k: usize) -> Result<Option<Gone>, Why> {
        if let Some(&r) = self.gone.get(&k) {
            return Ok(Some(r));
        }
        let site = self.left[k].block;
        let around = self.gone(site)?;
        let at = self.tail[site].ok_or("a branch left out that is lowered after its region")?;
        let &left = self
            .x
            .st
            .left
            .get(&site)
            .ok_or("a branch left out without its lane mask")?;
        let mut leaves = self.boolean(left, at)?;
        if let Some(around) = around {
            leaves = self.s.m.bin(at, Bin::Or, leaves, around.leaves);
        }
        let t = self.s.m.bool(true);
        let stays = self.s.m.bin(at, Bin::Xor, leaves, t);
        let i1t = self.s.t.i1;
        let mut some = self
            .s
            .op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[stays]);
        self.s.flags |= flags::WAVE_OPS;
        // At an early-out a gone wave ends, as the console's does, and walks nothing of the
        // region. Every lane of the host wave must be at the branch together for its answer
        // to speak for all of them. (A branch whose block closes a loop keeps its iteration
        // test: no end there.)
        let whole = self.every.as_ref().is_some_and(|e| e[site]);
        let ends = self.left[k].ends
            && whole
            && !self.s.pixel
            && matches!(self.s.m.term(at), Some(Term::Br(_)));
        if self.ask.contains(&site)
            && let Some(slot) = self.gone_slot
        {
            if !whole {
                need(site);
                return Err("a branch left out before a meeting where not every lane runs");
            }
            let group = self.s.threads.map_or(0, |t| t.iter().product::<u32>());
            // Each console wave answers for itself (its two host waves' dwords) where its
            // going differs from the group's in nothing another wave meets: it ends there,
            // or the region's meetings are on every way through it ([`Self::settle_left`]).
            // Else every host wave of the group answers together.
            let console =
                group > 64 && group.is_multiple_of(64) && (ends || self.wavewise.contains(&site));
            let own = match self.gone_own {
                Some(v) => v,
                None => {
                    // (host waves of 32 hold threads 32k..32k+31 of the group, `wave_base`)
                    let e = self.s.entry;
                    let thread = self.console_thread();
                    let five = self.s.m.i32(5);
                    let wave = self.s.m.bin(e, Bin::LShr, thread, five);
                    let base = self.s.m.i32(slot);
                    let v = self.s.m.bin(e, Bin::Add, base, wave);
                    self.gone_own = Some(v);
                    v
                }
            };
            let i32t = self.s.t.i32;
            let lds = self.s.lds();
            let mine = self.s.m.cast(at, Cast::ZExt, some, i32t);
            let ptr = self.s.m.element(at, lds, own);
            self.s.m.store(at, ptr, mine);
            self.group_sync(at);
            let mut all = self.s.m.i32(0);
            if console {
                // (the console wave's host waves are 2c and 2c + 1)
                let base = self.s.m.i32(slot);
                let wave = self.s.m.bin(at, Bin::Sub, own, base);
                let one = self.s.m.i32(1);
                let other = self.s.m.bin(at, Bin::Xor, wave, one);
                let other = self.s.m.bin(at, Bin::Add, base, other);
                for k in [own, other] {
                    let ptr = self.s.m.element(at, lds, k);
                    let x = self.s.m.load(at, ptr);
                    all = self.s.m.bin(at, Bin::Or, all, x);
                }
            } else {
                for w in 0..group.div_ceil(32) {
                    let k = self.s.m.i32(slot + w);
                    let ptr = self.s.m.element(at, lds, k);
                    let x = self.s.m.load(at, ptr);
                    all = self.s.m.bin(at, Bin::Or, all, x);
                }
            }
            // the dwords are written again only after every thread read them
            self.group_sync(at);
            let z = self.s.m.i32(0);
            some = self.s.m.cmp(at, pred::NE, all, z);
        }
        let mut gone = self.s.m.bin(at, Bin::Xor, some, t);
        // A wave gone at a branch around this one is gone here, whoever answered there.
        if let Some(around) = around
            && !around.ended
        {
            gone = self.s.m.bin(at, Bin::Or, gone, around.gone);
        }
        let live = self.s.m.bin(at, Bin::Xor, gone, t);
        // The end: it misses no meeting where the host wave answered (its region holds
        // none, and an early-out's region runs to the end of the program), where the group
        // did (every thread of the group ends) or where a console wave did (the threads of
        // the group that have not ended meet without it, as on the console).
        if ends && let Some(Term::Br(next)) = self.s.m.term(at) {
            let end = self.s.m.new_block();
            self.s.m.terminate(end, Term::Ret);
            self.s.m.terminate(at, Term::CondBr(gone, end, next));
            let f = self.s.m.bool(false);
            let r = Gone {
                gone: f,
                live: t,
                leaves,
                stays,
                ended: true,
            };
            self.gone.insert(k, r);
            return Ok(Some(r));
        }
        let r = Gone {
            gone,
            live,
            leaves,
            stays,
            ended: false,
        };
        self.gone.insert(k, r);
        Ok(Some(r))
    }

    /// Opens a [`Span`] at the current block unless one is open: `live` is "the wave is
    /// not gone".
    pub(super) fn open_span(&mut self, live: V) {
        if self.span.is_some() {
            return;
        }
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(live, then, join));
        self.span = Some(Span {
            head: self.cur,
            join,
            written: Vec::new(),
        });
        self.cur = then;
    }

    /// Ends the open [`Span`], if any: what its loads wrote is, from here on, what they
    /// loaded or what a wave that skipped them holds.
    pub(super) fn close_span(&mut self) {
        let Some(span) = self.span.take() else { return };
        let tail = self.cur;
        self.s.m.terminate(tail, Term::Br(span.join));
        self.cur = span.join;
        for (v, other) in span.written {
            let inside = match self.vals.get(&v) {
                Some(&Val::I32(x)) | Some(&Val::Bit(x)) => x,
                _ => continue,
            };
            let ty = self.s.m.type_of(inside);
            let phi = self.s.m.phi(span.join, ty);
            self.s
                .m
                .set_phi(phi, vec![(inside, tail), (other, span.head)]);
            let val = match self.vals[&v] {
                Val::Bit(_) => Val::Bit(phi),
                _ => Val::I32(phi),
            };
            self.vals.insert(v, val);
            // (a float made of it inside the span is not there on the other way)
            self.floats.remove(&v);
        }
    }

    /// One memory load behind [`Self::gone`], lowered by `lower` inside the open [`Span`].
    pub(super) fn spanned(
        &mut self,
        inst: &Inst,
        live: V,
        lower: impl FnOnce(&mut Self) -> Result<(), Why>,
    ) -> Result<(), Why> {
        self.open_span(live);
        // What a wave that skips the load holds in each register it writes.
        let mut others = Vec::new();
        for &(reg, new) in &inst.writes {
            let old = match reg {
                Reg::V(_) => inst.read(reg),
                _ => None,
            };
            let span = self.span.as_ref().expect("open");
            let kept = old.and_then(|old| {
                span.written.iter().find(|w| w.0 == old).map(|w| w.1).or(
                    match self.vals.get(&old) {
                        Some(&Val::I32(x)) => Some(x),
                        _ => None,
                    },
                )
            });
            others.push((new, reg, kept));
        }
        let meets = self.meets.len();
        let r = lower(self);
        if self.meets.len() != meets {
            return Err("a meeting inside a load that a wave with no lane left skips");
        }
        for (new, reg, kept) in others {
            let other = match (self.vals.get(&new), reg) {
                (Some(Val::Bit(_)), _) => self.s.m.bool(false),
                (Some(Val::I32(_)), _) => kept.unwrap_or_else(|| self.s.m.i32(0)),
                _ => continue,
            };
            if let Some(span) = self.span.as_mut() {
                span.written.push((new, other));
            }
        }
        r
    }
}
