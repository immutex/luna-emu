//! `Shader::bound` (raw-load offsets): where it puts the bound, and
//! that the value it gives is the sum's own bound wherever the
//! commit message says the two agree.
use super::super::bitcode::{Bin, Cast, V};
use super::{CONSTANTS_REACH, Shader};

const MOST: u32 = 0x7fff_ffc0;

/// A value the module cannot fold: a float constant's bits.
fn opaque(s: &mut Shader) -> V {
    let f = s.m.f32(0x3f80_0000);
    let i32t = s.t.i32;
    s.m.cast(s.entry, Cast::Bitcast, f, i32t)
}

/// What `bound` made of `base + k`: `Some((bound on the base, k))`, or
/// `None` for a bound on the sum itself.
fn hoisted(s: &mut Shader, base: V, k: u32) -> Option<(u32, u32)> {
    let kv = s.m.i32(k);
    let x = s.m.bin(s.entry, Bin::Add, base, kv);
    let v = s.bound(s.entry, x, MOST);
    let umin = |s: &Shader, v: V| {
        let (name, args) = s.m.call_of(v).expect("a call");
        assert_eq!(name, "dx.op.binary.i32");
        assert_eq!(s.m.int_value(args[0]), Some(40), "UMin");
        (
            args[1],
            s.m.int_value(args[2]).expect("a constant bound") as u32,
        )
    };
    match s.m.add_operands(v) {
        Some((m, add)) => {
            let (of, last) = umin(s, m);
            assert_eq!(of, base, "the bound is on the base");
            Some((last, s.m.int_value(add).unwrap() as u32))
        }
        None => {
            let (of, last) = umin(s, v);
            assert_eq!((of, last), (x, MOST), "the sum's own bound");
            None
        }
    }
}

#[test]
fn small_constants_bound_the_base_64_below_the_end() {
    let mut s = Shader::new(false);
    let base = opaque(&mut s);
    for k in [4, 12, 60, 63] {
        assert_eq!(hoisted(&mut s, base, k), Some((MOST - 64, k)), "k = {k}");
    }
    // 0, 64 and up, and negative constants keep the sum's bound.
    for k in [0, 64, 4096, 0xffff_fffc] {
        assert_eq!(hoisted(&mut s, base, k), None, "k = {k}");
    }
}

#[test]
fn bases_below_the_reach_keep_their_values() {
    let reach = CONSTANTS_REACH as u32;
    for set in [0, 1] {
        let mut s = Shader::new(false);
        let base = opaque(&mut s);
        if set == 0 {
            s.bounded.insert(base)
        } else {
            s.shifts.insert(base)
        };
        for k in [4, 0x5d0, 0xffc0] {
            assert_eq!(hoisted(&mut s, base, k), Some((reach, k)), "k = {k:#x}");
        }
        // Past `MOST - CONSTANTS_REACH` the sum could pass `MOST`.
        assert_eq!(hoisted(&mut s, base, 0xffc1), None);
    }
}

/// The bound's value, as the host computes it.
fn old(base: u32, k: u32) -> u32 {
    base.wrapping_add(k).min(MOST)
}
fn new(base: u32, k: u32, last: u32) -> u32 {
    base.min(last).wrapping_add(k)
}

#[test]
fn the_new_bound_agrees_with_the_old_but_at_the_stated_edges() {
    let reach = CONSTANTS_REACH as u32;
    // A bounded base (below the reach): the same everywhere.
    for k in [4, 0x100, 0xffc0] {
        for base in [0, 1, 0x1000, reach - 0x40, reach - 1, reach] {
            assert_eq!(new(base, k, reach), old(base, k), "base {base:#x} k {k:#x}");
        }
    }
    // Any other base, k below 64: the same, or both past every view
    // (the largest raw view shows CONSTANTS_REACH bytes), or a base
    // within 64 below 2^32 whose sum wraps past 0: it read the
    // buffer's first bytes and now reads past every view.
    let mut bases: Vec<u32> = vec![0, 1, 0x1000, reach - 1, reach, 0x8000_0000];
    bases.extend((MOST - 70)..=(MOST + 70));
    bases.extend((u32::MAX - 70)..=u32::MAX);
    for k in [4, 12, 60, 63] {
        for &base in &bases {
            let (n, o) = (new(base, k, MOST - 64), old(base, k));
            let wrapped = base.checked_add(k).is_none();
            assert!(
                n == o || (n >= reach && o >= reach) || (wrapped && o < k && n >= reach),
                "base {base:#x} k {k}: old {o:#x} new {n:#x}"
            );
        }
    }
}
