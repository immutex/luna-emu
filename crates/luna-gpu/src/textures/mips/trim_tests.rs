use super::store::{DROPPED_REMEMBERED, Dropped, make_free};
use super::trim::{kept_limit, trim_floor, trim_goal};
use super::types::Name;

const MB: u64 = 1 << 20;

fn name(i: u32) -> Name {
    Name {
        path: i,
        index: 7,
        first: 0,
    }
}

/// Over the target with less free space in the heaps than the ask: the
/// old ask empties the store, the capped one (the reserve, which the free
/// space already meets) drops nothing.
#[test]
fn over_the_target_the_capped_ask_keeps_the_store() {
    let f = crate::cardmem::Figures {
        budget: 8704 * MB,
        system: 10000 * MB,
        used: 9460 * MB,
    };
    let free = 800 * MB; // the long run's heaps: 0.6-1.5 GB free
    let mut kept: Vec<u64> = vec![2 * MB; 180]; // 360 MB kept
    let reached = make_free(free, f.trim_asked(true), || kept.pop());
    assert!(reached);
    assert_eq!(kept.len(), 180);
    let reached = make_free(free, f.trim_asked(false), || kept.pop());
    assert!(!reached);
    assert!(kept.is_empty());
}

/// With less free space than the reserve, the capped ask drops only
/// until the reserve is free.
#[test]
fn under_the_reserve_the_capped_ask_drops_to_it() {
    let f = crate::cardmem::Figures {
        budget: 8704 * MB,
        system: 10000 * MB,
        used: 9460 * MB,
    };
    let mut kept: Vec<u64> = vec![2 * MB; 180];
    assert!(make_free(500 * MB, f.trim_asked(true), || kept.pop()));
    assert_eq!(kept.len(), 180 - 22); // 500 + 22 * 2 = 544
}

/// `n` kept textures of 2 MB: the trim's goal at `free` with `asked`
/// and `floor`, `v2` or not; the textures dropped, whether the goal was
/// reached, and whether the ask was in reach.
fn trim(free: u64, n: usize, asked: u64, floor: u64, v2: bool) -> (usize, bool, bool) {
    let mut kept: Vec<u64> = vec![2 * MB; n];
    let (goal, in_reach) = trim_goal(free, n as u64 * 2 * MB, asked, floor, v2);
    let reached = make_free(free, goal, || kept.pop());
    (n - kept.len(), reached, in_reach)
}

/// The three states measured (bench/trimcap1.md, triage
/// cardmem-growth-20261208): the figures each budget gives.
fn at(budget: u64, used: u64) -> (u64, u64) {
    let f = crate::cardmem::Figures {
        budget: budget * MB,
        system: 10000 * MB,
        used: used * MB,
    };
    let asked = f.trim_asked(true);
    (
        asked,
        trim_floor(asked, f.reserve(), kept_limit(Some(f.target()), None)),
    )
}

#[test]
fn the_floor_is_the_reserve_less_the_kept_limit() {
    assert_eq!(at(8704, 8443), (544 * MB, 288 * MB));
    assert_eq!(at(9216, 9244), (576 * MB, 320 * MB));
    // A kept limit past the reserve (LARP_KEPT_MIPS_MB): one heap.
    assert_eq!(trim_floor(544 * MB, 544 * MB, 1024 * MB), 64 * MB);
    // Under the target the ask is less than the reserve: the ask less
    // the limit, at least one heap, never more than the ask.
    assert_eq!(trim_floor(500 * MB, 576 * MB, 360 * MB), 140 * MB);
    assert_eq!(trim_floor(300 * MB, 576 * MB, 360 * MB), 64 * MB);
    assert_eq!(trim_floor(30 * MB, 576 * MB, 360 * MB), 30 * MB);
    assert_eq!(trim_floor(0, 576 * MB, 360 * MB), 0);
}

/// The forced bench at 8704: about 420 MB free against an ask of 544.
/// With 120 MB kept the ask is out of reach: v1 empties the store and
/// falls short, v2 keeps it (the free space is over the floor).
#[test]
fn out_of_reach_v2_keeps_the_store_v1_empties_it() {
    let (asked, floor) = at(8704, 8443);
    assert_eq!(trim(420 * MB, 60, asked, floor, false), (60, false, false));
    assert_eq!(trim(420 * MB, 60, asked, floor, true), (0, true, false));
}

/// In reach (420 MB free and 140 MB kept against 544), v2 is v1: both
/// drop the 124 MB the ask needs and keep the rest.
#[test]
fn in_reach_v2_is_v1() {
    let (asked, floor) = at(8704, 8443);
    assert_eq!(trim(420 * MB, 70, asked, floor, false), (62, true, true));
    assert_eq!(trim(420 * MB, 70, asked, floor, true), (62, true, true));
}

/// Out of reach with less free space than the floor: v2 drops only up
/// to the floor (150 + 69 * 2 = 288 >= 288), and empties the store short of it
/// where even that cannot be met.
#[test]
fn out_of_reach_v2_drops_to_the_floor() {
    let (asked, floor) = at(8704, 8443);
    assert_eq!(trim(150 * MB, 100, asked, floor, true), (69, true, false));
    assert_eq!(
        trim(150 * MB, 100, asked, floor, false),
        (100, false, false)
    );
    assert_eq!(trim(150 * MB, 20, asked, floor, true), (20, false, false));
}

/// The normal budget (9216): at 560 MB free against 576, a store of
/// 10 MB is out of reach (v2 keeps it); one of 100 MB is in reach (both
/// drop 16 MB). In play (0.6-1.5 GB free) nothing is dropped either way.
#[test]
fn at_the_normal_budget_and_in_play() {
    let (asked, floor) = at(9216, 9244);
    assert_eq!(trim(560 * MB, 5, asked, floor, false), (5, false, false));
    assert_eq!(trim(560 * MB, 5, asked, floor, true), (0, true, false));
    assert_eq!(trim(560 * MB, 50, asked, floor, false), (8, true, true));
    assert_eq!(trim(560 * MB, 50, asked, floor, true), (8, true, true));
    assert_eq!(trim(600 * MB, 180, asked, floor, false), (0, true, true));
    assert_eq!(trim(600 * MB, 180, asked, floor, true), (0, true, true));
}

/// At the same look v2 never drops more than v1, and drops the same
/// where the ask is in reach.
#[test]
fn v2_never_drops_more_than_v1() {
    for asked in [0, 64, 200, 544, 576, 1844] {
        for free in [0, 50, 150, 204, 300, 420, 543, 544, 700, 2000] {
            for n in [0, 1, 10, 62, 63, 100, 170, 180] {
                let floor = trim_floor(asked * MB, 544 * MB, 340 * MB);
                let v1 = trim(free * MB, n, asked * MB, floor, false);
                let v2 = trim(free * MB, n, asked * MB, floor, true);
                assert!(
                    v2.0 <= v1.0,
                    "asked {asked} free {free} kept {n}: {v2:?} vs {v1:?}"
                );
                assert_eq!(v1.2, v2.2);
                if v1.2 {
                    assert_eq!(v1, v2, "asked {asked} free {free} kept {n}");
                }
            }
        }
    }
}

#[test]
fn a_dropped_name_found_again_counts_once() {
    let mut d = Dropped::default();
    d.push(name(1));
    d.push(name(2));
    assert!(d.take(name(1)));
    assert!(!d.take(name(1)));
    assert!(!d.take(name(3)));
    // Dropped twice, then taken: once.
    d.push(name(2));
    assert!(d.take(name(2)));
    assert!(!d.take(name(2)));
}

#[test]
fn the_dropped_names_are_bounded_oldest_forgotten_first() {
    let mut d = Dropped::default();
    let n = DROPPED_REMEMBERED as u32;
    for i in 0..n + 10 {
        d.push(name(i));
    }
    assert_eq!(d.order.len(), DROPPED_REMEMBERED);
    assert_eq!(d.at.len(), DROPPED_REMEMBERED);
    assert!(!d.take(name(9)));
    assert!(d.take(name(10)));
    assert!(d.take(name(n + 9)));
    // A name dropped again stays remembered past its first drop's turn.
    let mut d = Dropped::default();
    d.push(name(0));
    for i in 1..n {
        d.push(name(i));
    }
    d.push(name(0));
    d.push(name(n));
    assert!(d.take(name(0)));
}
