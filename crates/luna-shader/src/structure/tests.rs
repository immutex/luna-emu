use super::boolmeet::*;
use super::boolnew::*;
use super::boolops::*;
use super::boolrestrict::*;
use super::bools::*;
use super::checkred::*;
use super::hash::*;
use super::laneinit::*;
use super::lanejoin::*;
use super::laneops::*;
use super::lanestep::*;
use super::reordered::*;
use super::structfn::*;
use super::structured::*;
use super::*;

/// A small xorshift generator: the same operations on every run.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// The table as a map for each of its parts, the memo forgetting nothing. [`Bools`] must
/// number its nodes as this does: the numbers name the conditions every later pass reads,
/// so a translation follows them byte for byte.
struct Reference {
    nodes: Vec<(u32, u32, u32)>,
    unique: HashMap<(u32, u32, u32), u32>,
    memo: HashMap<(u32, u32, u32), u32>,
}

impl Reference {
    fn new() -> Self {
        Reference {
            nodes: vec![(TERMINAL, 0, 0), (TERMINAL, 1, 1)],
            unique: HashMap::new(),
            memo: HashMap::new(),
        }
    }

    fn mk(&mut self, v: u32, lo: u32, hi: u32) -> u32 {
        if lo == hi {
            return lo;
        }
        if let Some(&b) = self.unique.get(&(v, lo, hi)) {
            return b;
        }
        let b = self.nodes.len() as u32;
        self.nodes.push((v, lo, hi));
        self.unique.insert((v, lo, hi), b);
        b
    }

    fn ite(&mut self, f: u32, g: u32, h: u32) -> u32 {
        if f == 1 || g == h {
            return g;
        }
        if f == 0 {
            return h;
        }
        if (g, h) == (1, 0) {
            return f;
        }
        if let Some(&r) = self.memo.get(&(f, g, h)) {
            return r;
        }
        let top = |b: u32| self.nodes[b as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let split = |s: &Self, b: u32| match s.nodes[b as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        };
        let ((f0, f1), (g0, g1), (h0, h1)) = (split(self, f), split(self, g), split(self, h));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        self.memo.insert((f, g, h), r);
        r
    }
}

/// Random functions over `atoms` variables made in both tables, `steps` operations or
/// until there are `MAX_NODES / 8` nodes; each result must be the same node in both.
/// Every `wipe` steps `ite`'s memo forgets all it holds, the worst a lossy memo can do.
fn same_as_reference(b: &mut Bools, seed: u64, atoms: u32, steps: usize, wipe: usize) {
    let mut state = seed;
    let mut r = Reference::new();
    let mut pool: Vec<Bool> = vec![Bool::FALSE, Bool::TRUE];
    for a in 0..atoms {
        let x = b.atom(Atom::Lane(Value(a)), a as usize);
        assert_eq!(x.0, r.mk(a, 0, 1));
        pool.push(x);
    }
    for step in 1..=steps {
        let mut pick = || pool[next(&mut state) as usize % pool.len()];
        let (f, g, h) = (pick(), pick(), pick());
        let (got, want) = match next(&mut state) % 4 {
            0 => (b.and(f, g), r.ite(f.0, g.0, 0)),
            1 => (b.or(f, g), r.ite(f.0, 1, g.0)),
            2 => {
                let ng = r.ite(g.0, 0, 1);
                (b.xor(f, g), r.ite(f.0, ng, g.0))
            }
            _ => (b.ite(f, g, h), r.ite(f.0, g.0, h.0)),
        };
        assert_eq!(got.0, want, "step {step}");
        pool.push(got);
        if step % wipe == 0 {
            b.memo.fill([u32::MAX; 4]);
        }
        if r.nodes.len() > MAX_NODES / 8 {
            break;
        }
    }
    let nodes: Vec<(u32, u32, u32)> = b.nodes.iter().map(|&(v, lo, hi)| (v, lo.0, hi.0)).collect();
    assert_eq!(nodes, r.nodes);
    assert!(!b.overflowed());
}

/// Every node is found again by its (variable, low, high), and `unique` holds each one
/// but the constants once, at most half full.
fn unique_holds_every_node(b: &mut Bools) {
    let count = b.nodes.len();
    for n in 2..count {
        let (v, lo, hi) = b.nodes[n];
        assert_eq!(b.mk(v, lo, hi), Bool(n as u32));
    }
    assert_eq!(b.nodes.len(), count, "a node made again");
    let mut held = vec![false; count];
    for &slot in b.unique.iter().filter(|&&s| s != 0) {
        let n = (slot & ((1 << NODE_BITS) - 1)) as usize;
        let (v, lo, hi) = b.nodes[n];
        let want = unique_slot(unique_hash(v, lo, hi), Bool(n as u32));
        assert_eq!(slot, want, "node {n} mistagged");
        let again = std::mem::replace(&mut held[n], true);
        assert!(!again, "node {n} held twice");
    }
    assert!(!held[0] && !held[1], "a constant held");
    assert!(held[2..].iter().all(|&h| h), "a node not held");
    let (used, slots) = (count - 2, b.unique.len());
    assert!(2 * used <= slots, "{used} nodes in {slots} slots");
}

#[test]
fn nodes_are_numbered_as_with_maps() {
    let mut b = Bools::new();
    same_as_reference(&mut b, 0x9E37_79B9_7F4A_7C15, 12, 20_000, usize::MAX);
    // (far past the first table of each kind)
    assert!(b.nodes.len() > 16 * UNIQUE_MIN, "{} nodes", b.nodes.len());
    assert!(b.memo.len() > MEMO_MIN);
    unique_holds_every_node(&mut b);
}

#[test]
fn a_memo_that_forgets_makes_no_other_node() {
    let mut b = Bools::new();
    same_as_reference(&mut b, 0xD1B5_4A32_D192_ED03, 10, 5_000, 7);
    unique_holds_every_node(&mut b);
}

#[test]
fn cleared_is_new() {
    let mut b = Bools::new();
    same_as_reference(&mut b, 0xA076_1D64_78BD_642F, 12, 10_000, usize::MAX);
    b.clear();
    assert_eq!(b.nodes.len(), 2);
    assert!(b.unique.iter().all(|&s| s == 0) && b.memo.iter().all(|e| e[0] == u32::MAX));
    // (again from nothing, in tables already grown)
    same_as_reference(&mut b, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
    unique_holds_every_node(&mut b);
    let mut fresh = Bools::new();
    same_as_reference(&mut fresh, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
    assert_eq!(b.nodes, fresh.nodes);
}

#[test]
fn same_nodes_keeps_the_numbering() {
    let mut b = Bools::new();
    same_as_reference(&mut b, 0x8EBC_6AF0_9C88_C6E3, 8, 3_000, usize::MAX);
    let mut c = b.same_nodes();
    unique_holds_every_node(&mut c);
    let n = b.nodes.len() as u32;
    let (x, y) = (Bool(n - 1), Bool(n - 2));
    assert_eq!(b.xor(x, y), c.xor(x, y));
    assert_eq!(b.nodes, c.nodes);
}

#[test]
fn implies_and_disjoint_match_bdd_operations() {
    let mut b = Bools::new();
    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut pool = vec![Bool::FALSE, Bool::TRUE];
    for i in 0..8u32 {
        pool.push(b.atom(Atom::Uniform(Value(i)), i as usize));
    }
    for _ in 0..120 {
        let pick = |s: &mut u64, pool: &[Bool]| pool[next(s) as usize % pool.len()];
        let (x, y) = (pick(&mut state, &pool), pick(&mut state, &pool));
        let r = match next(&mut state) % 4 {
            0 => b.and(x, y),
            1 => b.or(x, y),
            2 => b.not(x),
            _ => b.xor(x, y),
        };
        pool.push(r);
    }
    let sample = &pool[..pool.len().min(60)];
    let mut seen: Set<(Bool, Bool)> = Set::default();
    let nodes_before = b.nodes.len();
    let mut imp_results = Vec::new();
    let mut disj_results = Vec::new();
    for &a in sample {
        for &c in sample {
            imp_results.push((a, c, b.implies_with(a, c, &mut seen)));
            disj_results.push((a, c, b.disjoint_with(a, c, &mut seen)));
        }
    }
    assert_eq!(
        b.nodes.len(),
        nodes_before,
        "implies/disjoint must not allocate BDD nodes"
    );
    for (a, c, got) in imp_results {
        let nc = b.not(c);
        let want = b.and(a, nc) == Bool::FALSE;
        assert_eq!(got, want, "implies({a:?}, {c:?})");
    }
    for (a, c, got) in disj_results {
        let want = b.and(a, c) == Bool::FALSE;
        assert_eq!(got, want, "disjoint({a:?}, {c:?})");
    }
}

#[test]
fn given_matches_naive_implies_restrict() {
    let mut b = Bools::new();
    let mut state = 0x94D0_49BB_1331_11EBu64;
    let mut pool = vec![Bool::FALSE, Bool::TRUE];
    for i in 0..7u32 {
        pool.push(b.atom(Atom::Uniform(Value(i)), i as usize));
    }
    for _ in 0..100 {
        let pick = |s: &mut u64, pool: &[Bool]| pool[next(s) as usize % pool.len()];
        let (x, y) = (pick(&mut state, &pool), pick(&mut state, &pool));
        let r = match next(&mut state) % 4 {
            0 => b.and(x, y),
            1 => b.or(x, y),
            2 => b.not(x),
            _ => b.xor(x, y),
        };
        pool.push(r);
    }
    let sample = &pool[..pool.len().min(50)];
    for &known in sample {
        let forced = b.forced_vars(known);
        for &f in sample {
            let got = b.given_with(f, forced.as_deref());
            // Naive reference: restrict each variable implied true or false by `known`.
            let mut want = f;
            let mut memo: Map<Bool, Bool> = Map::default();
            for v in b.vars(f) {
                let x = b.mk(v, Bool::FALSE, Bool::TRUE);
                let nx = b.not(x);
                if b.and(known, nx) == Bool::FALSE {
                    memo.clear();
                    want = b.restrict(want, v, true, &mut memo);
                } else if b.and(known, x) == Bool::FALSE {
                    memo.clear();
                    want = b.restrict(want, v, false, &mut memo);
                }
            }
            assert_eq!(got, want, "given({f:?}, {known:?})");
            assert_eq!(b.given(f, known), want, "given wrapper({f:?}, {known:?})");
        }
    }
}
