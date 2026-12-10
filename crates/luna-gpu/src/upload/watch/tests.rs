use super::ahead::*;
use super::ask::*;
use super::guardops::*;
use super::guards::*;
use super::handler::*;
use super::journal::*;
use super::opening::*;
use super::remapping::*;
use super::spans::*;
use super::viewshort::*;
use super::writing::*;
use super::*;

fn empty_guards() -> Guards {
    Guards {
        protected: BTreeSet::new(),
        clean: BTreeSet::new(),
        absent: BTreeSet::new(),
        alias: BTreeMap::new(),
        alias_of: BTreeMap::new(),
        views: BTreeSet::new(),
        guarded_at: BTreeMap::new(),
        hot: BTreeMap::new(),
    }
}

#[test]
fn normalize_ahead_and_ahead_covers_match_page_union() {
    // Empty
    let mut ahead = Vec::new();
    normalize_ahead(&mut ahead);
    assert!(ahead.is_empty());
    assert!(!ahead_covers(&ahead, 0, 1));
    assert!(!ahead_covers(&ahead, 0, 0));

    // Unsorted, overlapping, nested, and adjacent runs normalize to disjoint sorted spans.
    let mut ahead = vec![(20, 30), (5, 10), (10, 15), (7, 12), (25, 40), (50, 55)];
    normalize_ahead(&mut ahead);
    assert_eq!(ahead, vec![(5, 15), (20, 40), (50, 55)]);

    assert!(ahead_covers(&ahead, 5, 15));
    assert!(ahead_covers(&ahead, 8, 12));
    assert!(ahead_covers(&ahead, 20, 40));
    assert!(ahead_covers(&ahead, 50, 55));
    assert!(!ahead_covers(&ahead, 4, 10));
    assert!(!ahead_covers(&ahead, 14, 16));
    assert!(!ahead_covers(&ahead, 15, 20));
    assert!(!ahead_covers(&ahead, 54, 56));
    // Explicit boundary cases: empty, reversed, spanning two adjacent runs,
    // touching an endpoint without containment, and arithmetic near usize::MAX.
    assert!(ahead_covers(&ahead, 5, 5));
    assert!(ahead_covers(&ahead, 15, 15));
    assert!(!ahead_covers(&ahead, 16, 16));
    assert!(!ahead_covers(&ahead, 0, 0));
    assert!(!ahead_covers(&ahead, 12, 8));
    assert!(!ahead_covers(&ahead, 20, 19));
    // Touching endpoints without being contained:
    assert!(!ahead_covers(&ahead, 4, 5));
    assert!(!ahead_covers(&ahead, 15, 16));
    assert!(!ahead_covers(&ahead, 4, 6));
    assert!(!ahead_covers(&ahead, 14, 16));
    assert!(!ahead_covers(&ahead, 19, 21));
    assert!(!ahead_covers(&ahead, 39, 41));
    // Spanning two adjacent runs merged by normalize_ahead ((5, 10) + (10, 15) -> (5, 15)):
    assert!(ahead_covers(&ahead, 8, 12));
    assert!(ahead_covers(&ahead, 5, 15));
    // Spanning across a 1-page gap between disjoint runs ((15, 20) gap):
    assert!(!ahead_covers(&ahead, 14, 21));

    // Arithmetic near usize::MAX:
    let max = usize::MAX;
    let mut hi = vec![(max - 20, max - 10), (max - 10, max), (max - 15, max - 5)];
    normalize_ahead(&mut hi);
    assert_eq!(hi, vec![(max - 20, max)]);
    assert!(ahead_covers(&hi, max - 20, max));
    assert!(ahead_covers(&hi, max - 1, max));
    assert!(ahead_covers(&hi, max, max));
    assert!(!ahead_covers(&hi, max - 21, max));
    assert!(!ahead_covers(&hi, max, max - 1));
    let mut hi_set: BTreeSet<usize> = (max - 4..max).collect();
    assert_eq!(first_missing(&hi_set, max - 4, max), max);
    assert_eq!(missing_runs(&hi_set, max - 4, max), Vec::new());
    hi_set.remove(&(max - 2));
    assert_eq!(first_missing(&hi_set, max - 4, max), max - 2);
    assert_eq!(
        missing_runs(&hi_set, max - 4, max),
        vec![(max - 2, max - 1)]
    );
    assert_eq!(first_missing(&hi_set, max, max), max);
    assert_eq!(missing_runs(&hi_set, max, max), Vec::new());

    // Randomized equivalence: normalize_ahead, incremental insert_ahead_run,
    // and ahead_covers vs exact page-union coverage.
    let mut seed = 0x5EED_CAFE_1234_5678u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..500 {
        let mut covered = [false; 128];
        let mut raw = Vec::new();
        let mut incremental = Vec::new();
        let count = (next() % 16) as usize;
        for _ in 0..count {
            let a = (next() % 120) as usize;
            let len = 1 + (next() % 16) as usize;
            let b = (a + len).min(128);
            raw.push((a, b));
            insert_ahead_run(&mut incremental, a, b);
            for slot in &mut covered[a..b] {
                *slot = true;
            }
        }
        let mut norm = raw;
        normalize_ahead(&mut norm);
        assert_eq!(incremental, norm);
        for w in norm.windows(2) {
            assert!(w[0].0 < w[0].1);
            assert!(w[0].1 < w[1].0);
        }
        for _ in 0..64 {
            let a = (next() % 128) as usize;
            let b = (a + 1 + (next() % 20) as usize).min(128);
            let expected = covered[a..b].iter().all(|&c| c);
            assert_eq!(
                ahead_covers(&norm, a, b),
                expected,
                "norm={norm:?} query=({a},{b})"
            );
        }
    }
}

#[test]
fn ask_once_uncovered_normalizes_incrementally_and_counts_kernel_asks() {
    let p = |page: usize| page * PAGE;

    // 1. Adjacent asks merge immediately so a later query spanning their union issues 0 extra asks.
    let mut ahead = Vec::new();
    let mut asks = 0usize;
    let added = ask_once_uncovered(
        &mut ahead,
        &[(p(10), p(20)), (p(20), p(30)), (p(15), p(25))],
        |_| false,
        |_, _| {
            asks += 1;
            true
        },
    );
    assert_eq!(ahead, vec![(10, 30)]);
    assert_eq!(asks, 2);
    assert_eq!(added, vec![(10, 20), (20, 30)]);

    // 2. Partially overlapping asks merge immediately so a third range covered by their union issues 0 asks.
    let mut ahead = Vec::new();
    let mut asks = 0usize;
    let added = ask_once_uncovered(
        &mut ahead,
        &[(p(10), p(22)), (p(18), p(30)), (p(12), p(28))],
        |_| false,
        |_, _| {
            asks += 1;
            true
        },
    );
    assert_eq!(ahead, vec![(10, 30)]);
    assert_eq!(asks, 2);
    assert_eq!(added, vec![(10, 22), (18, 30)]);

    // 3. Nested, disjoint, empty, reversed, out-of-order, pre-existing ahead, and known-view ranges.
    let mut ahead = vec![(100, 110)];
    let mut asks = 0usize;
    let mut views = 0usize;
    let added = ask_once_uncovered(
        &mut ahead,
        &[
            (p(50), p(50)),   // empty -> ignored
            (p(60), p(55)),   // reversed -> ignored
            (p(102), p(108)), // nested inside pre-existing ahead -> 0 asks
            (p(40), p(50)),   // out-of-order disjoint -> ask #1
            (p(42), p(48)),   // nested inside newly added (40, 50) -> 0 asks
            (p(10), p(20)),   // out-of-order before (40, 50) -> ask #2
            (p(70), p(75)),   // known view -> skipped without ask
            (p(110), p(120)), // adjacent to pre-existing (100, 110) -> ask #3, merges to (100, 120)
            (p(105), p(115)), // spans pre-existing + newly added -> covered, 0 asks
            (p(200), p(210)), // failed kernel ask -> not added
        ],
        |first| {
            if first == 70 {
                views += 1;
                true
            } else {
                false
            }
        },
        |first, _last| {
            asks += 1;
            first != 200
        },
    );
    assert_eq!(ahead, vec![(10, 20), (40, 50), (100, 120)]);
    assert_eq!(views, 1);
    assert_eq!(asks, 4); // (40,50), (10,20), (110,120), failed (200,210)
    assert_eq!(added, vec![(40, 50), (10, 20), (110, 120)]);

    // 4. Address arithmetic near usize::MAX (div_ceil(PAGE) must not overflow).
    let mut ahead = Vec::new();
    let mut asks = 0usize;
    let top_start = usize::MAX - 2 * PAGE + 1;
    let added = ask_once_uncovered(
        &mut ahead,
        &[(top_start, usize::MAX)],
        |_| false,
        |_, _| {
            asks += 1;
            true
        },
    );
    assert_eq!(asks, 1);
    let expected_pair = (top_start / PAGE, usize::MAX.div_ceil(PAGE));
    assert_eq!(ahead, vec![expected_pair]);
    assert_eq!(added, vec![expected_pair]);
    assert!(ahead_covers(&ahead, expected_pair.0, expected_pair.1));
}

#[test]
fn first_missing_and_missing_runs_match_reference() {
    let full: BTreeSet<usize> = (100..200).collect();
    assert_eq!(first_missing(&full, 100, 200), 200);
    let runs = missing_runs(&full, 100, 200);
    assert!(runs.is_empty());
    // All-clean fast path must perform zero heap allocation.
    assert_eq!(runs.capacity(), 0);

    // Empty or inverted ranges.
    assert_eq!(first_missing(&full, 150, 150), 150);
    assert_eq!(first_missing(&full, 160, 150), 150);
    assert_eq!(missing_runs(&full, 150, 150).capacity(), 0);
    assert_eq!(missing_runs(&full, 160, 150).capacity(), 0);

    // Randomized equivalence against element-by-element scan.
    let mut seed = 0xDEAD_BEEF_9876_5432u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..500 {
        let mut set = BTreeSet::new();
        let density = (next() % 101) as usize;
        for b in 0..128usize {
            if ((next() % 100) as usize) < density {
                set.insert(b);
            }
        }
        let first = (next() % 128) as usize;
        let last = first + (next() % (129 - first) as u64) as usize;
        let expected_first = (first..last).find(|b| !set.contains(b)).unwrap_or(last);
        assert_eq!(first_missing(&set, first, last), expected_first);

        let runs = missing_runs(&set, first, last);
        let mut expanded = Vec::new();
        for &(a, b) in &runs {
            assert!(a < b);
            expanded.extend(a..b);
        }
        for w in runs.windows(2) {
            assert!(w[0].1 < w[1].0, "runs must be non-adjacent: {runs:?}");
        }
        let expected_missing: Vec<usize> = (first..last).filter(|b| !set.contains(b)).collect();
        assert_eq!(expanded, expected_missing);
        if expected_missing.is_empty() {
            assert_eq!(runs.capacity(), 0);
        }
    }
}

#[test]
fn open_into_single_block_and_multi_block_match() {
    let mut g = empty_guards();
    // Empty guards -> fast false, no pushes.
    let mut to_open = Vec::new();
    assert!(!open_into(&mut g, 4 * BLOCK, 5 * BLOCK, &mut to_open));
    assert!(to_open.is_empty());

    // Single-block hit (no aliases).
    g.protected.extend([4, 5, 6]);
    g.clean.extend([4, 5, 6]);
    assert!(open_into(
        &mut g,
        5 * BLOCK + 128,
        5 * BLOCK + 129,
        &mut to_open
    ));
    assert_eq!(to_open, vec![5]);
    assert!(!g.protected.contains(&5));
    assert!(!g.clean.contains(&5));
    assert!(g.protected.contains(&4) && g.protected.contains(&6));

    // Single-block miss (already opened).
    to_open.clear();
    assert!(!open_into(&mut g, 5 * BLOCK, 5 * BLOCK + 1, &mut to_open));
    assert!(to_open.is_empty());

    // Alias-block write opens the shown guarded block even if alias itself is also protected
    // (protected alias skips VirtualProtect in release_aliases so this is pure state test).
    g.protected.insert(10);
    g.clean.insert(10);
    g.protected.insert(20);
    g.clean.insert(20);
    g.alias.entry(20).or_default().insert(10);
    g.alias_of.entry(10).or_default().insert(20);
    to_open.clear();
    assert!(open_into(&mut g, 20 * BLOCK, 20 * BLOCK + 1, &mut to_open));
    assert!(to_open.contains(&20));
    assert!(to_open.contains(&10));
    assert!(!g.protected.contains(&10));
    assert!(!g.protected.contains(&20));
    assert!(g.alias.is_empty());
    assert!(g.alias_of.is_empty());
}

#[test]
fn asked_any_and_writes_into_match_reference_journal() {
    static LOCK: Mutex<()> = Mutex::new(());
    let _lock = LOCK.lock_or_poison();
    let saved = {
        let mut j = journal_write();
        let prev = (
            std::mem::take(&mut j.ahead),
            j.ahead_asked,
            std::mem::take(&mut j.written),
        );
        j.ahead = vec![(10, 20)];
        j.ahead_asked = 42;
        j.written.insert(11, 5);
        j.written.insert(15, 30);
        j.written.insert(18, 42);
        prev
    };

    // Uncovered range returns None.
    assert_eq!(asked_any(0, 5 * PAGE, |_, _| true), None);

    // Covered range matches `asked` and short-circuits on first match.
    let mut visits = 0usize;
    assert_eq!(
        asked_any(10 * PAGE, 20 * PAGE, |p, w| {
            visits += 1;
            p == 15 && w > 10
        }),
        Some(true)
    );
    assert_eq!(visits, 2, "must stop as soon as page 15 matches");
    assert_eq!(asked_any(10 * PAGE, 20 * PAGE, |_, w| w > 100), Some(false));

    // `writes_into` reuses buffer capacity and returns exact journal entries.
    let mut buf = vec![(999, 999); 4];
    let now = writes_into(10 * PAGE, 20 * PAGE, &mut buf);
    assert_eq!(now, Some(42));
    assert_eq!(buf, vec![(11, 5), (15, 30), (18, 42)]);
    assert_eq!(asked(10 * PAGE, 20 * PAGE), Some((42, buf.clone())));

    let mut j = journal_write();
    j.ahead = saved.0;
    j.ahead_asked = saved.1;
    j.written = saved.2;
}
