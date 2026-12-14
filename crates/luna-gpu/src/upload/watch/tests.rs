use super::ahead::*;
use super::guardops::*;
use super::guards::*;
use super::opening::*;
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
fn ahead_groups_join_at_the_gap_and_max_edges_and_split_past_them() {
    let groups_of = |pieces: &[(usize, usize)]| {
        let mut groups = Vec::new();
        each_ahead_group(pieces, |group, first, last| {
            groups.push((group.to_vec(), first, last));
        });
        groups
    };
    // Exactly AHEAD_GAP after the last page joins; one page further splits.
    let joined = groups_of(&[(0, 10), (10 + AHEAD_GAP, 20 + AHEAD_GAP)]);
    assert_eq!(joined.len(), 1, "gap exact joins: {joined:?}");
    assert_eq!(joined[0].1, 0);
    assert_eq!(joined[0].2, 20 + AHEAD_GAP);
    let split = groups_of(&[(0, 10), (10 + AHEAD_GAP + 1, 20 + AHEAD_GAP + 1)]);
    assert_eq!(split.len(), 2, "gap + 1 splits: {split:?}");
    // A span of exactly AHEAD_MAX joins; one page more splits.
    let joined = groups_of(&[(0, 10), (10, AHEAD_MAX)]);
    assert_eq!(joined.len(), 1, "MAX exact joins: {joined:?}");
    assert_eq!(joined[0].2, AHEAD_MAX);
    let split = groups_of(&[(0, 10), (10, AHEAD_MAX + 1)]);
    assert_eq!(split.len(), 2, "over MAX splits: {split:?}");
    assert!(groups_of(&[]).is_empty());
    assert_eq!(groups_of(&[(5, 9)]).len(), 1);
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
    // Grouped: the three ranges take one merged ask.
    assert_eq!(asks, 1);
    assert_eq!(added, vec![(10, 30)]);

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
    assert_eq!(asks, 1);
    assert_eq!(added, vec![(10, 30)]);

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
        |first, last| {
            asks += 1;
            // As the kernel: an ask covering the known-view page (70)
            // or the failing page (200) fails whole.
            !(first <= 70 && 70 < last) && !(first <= 200 && 200 < last)
        },
    );
    assert_eq!(ahead, vec![(10, 20), (40, 50), (100, 120)]);
    assert_eq!(views, 1);
    // The grouped ask (10, 210) fails on the view/failed pages, then
    // per-range asks in sorted order: (10,20), (40,50), (105,115),
    // (110,120), failed (200,210) — sorted order asks the straddling
    // (105,115) before (110,120) covers it.
    assert_eq!(asks, 6);
    assert_eq!(added, vec![(10, 20), (40, 50), (105, 115), (110, 120)]);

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
fn only_committed_memory_that_is_no_view_is_other_memory() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE,
    };
    assert_eq!(piece_of(MEM_COMMIT, MEM_MAPPED), Piece::View);
    // A thread's stack, a heap.
    assert_eq!(piece_of(MEM_COMMIT, MEM_PRIVATE), Piece::Other);
    assert_eq!(piece_of(MEM_RESERVE, MEM_MAPPED), Piece::Hole);
    assert_eq!(piece_of(MEM_RESERVE, MEM_PRIVATE), Piece::Hole);
    assert_eq!(piece_of(MEM_FREE, 0), Piece::Hole);
}

#[test]
fn a_block_with_a_page_of_other_memory_in_it_is_other_memory() {
    let b = BLOCK;
    // A view, then another allocation, then a view.
    let regions = [
        (10 * b, 12 * b, Piece::View),
        (12 * b, 14 * b, Piece::Other),
        (14 * b, 16 * b, Piece::View),
    ];
    assert_eq!(
        block_runs(10, 16, &regions),
        [
            (10, 12, Piece::View),
            (12, 14, Piece::Other),
            (14, 16, Piece::View)
        ]
    );
    // Regions that meet inside a block: the block is the later kind.
    let regions = [
        (10 * b, 11 * b + 4096, Piece::View),
        (11 * b + 4096, 13 * b, Piece::Other),
    ];
    assert_eq!(
        block_runs(10, 13, &regions),
        [(10, 11, Piece::View), (11, 13, Piece::Other)]
    );
    // A view with a hole in a block stays a view for `protect_run` to
    // try, and what no region names is a hole.
    let regions = [
        (10 * b, 10 * b + 4096, Piece::Hole),
        (10 * b + 4096, 11 * b, Piece::View),
    ];
    assert_eq!(
        block_runs(10, 12, &regions),
        [(10, 11, Piece::View), (11, 12, Piece::Hole)]
    );
    // Regions that reach outside the run are cut to it.
    assert_eq!(
        block_runs(10, 12, &[(0, 100 * b, Piece::View)]),
        [(10, 12, Piece::View)]
    );
    assert_eq!(block_runs(10, 10, &[]), []);
}

/// Against real memory: a view with another allocation right behind it,
/// guarded as one run. The view's blocks are made read-only and noted;
/// the other allocation keeps its protection and is in no set.
#[test]
fn a_run_from_a_view_into_other_memory_guards_the_view_alone() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
        MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx, PAGE_READONLY,
        PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree, VirtualQuery,
    };
    let half = 4 * BLOCK;
    let protection = |at: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        info.Protect
    };
    // SAFETY: memory of this test's own, given back below.
    unsafe {
        let mapping = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            half as u32,
            std::ptr::null(),
        );
        assert!(!mapping.is_null());
        // An address with room for both: found by reserving it, then
        // given back and taken again as a view and an allocation (another
        // thread may take it in between, so a few tries).
        let mut placed = None;
        for _ in 0..64 {
            let base =
                VirtualAlloc(std::ptr::null(), 2 * half, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            let view = MapViewOfFileEx(mapping, FILE_MAP_ALL_ACCESS, 0, 0, half, base as *const _);
            if view.Value.is_null() {
                continue;
            }
            let other = VirtualAlloc(
                (base + half) as *const _,
                half,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            );
            if other.is_null() {
                UnmapViewOfFile(view);
                continue;
            }
            placed = Some(base);
            break;
        }
        let base = placed.expect("a view with an allocation right behind it");
        let first = base / BLOCK;
        assert_eq!(
            pieces(first, first + 8),
            [
                (first, first + 4, Piece::View),
                (first + 4, first + 8, Piece::Other)
            ]
        );

        let mut g = empty_guards();
        protect_views(&mut g, first, first + 8);
        assert_eq!(
            g.protected.iter().copied().collect::<Vec<_>>(),
            (first..first + 4).collect::<Vec<_>>()
        );
        assert_eq!(g.clean, g.protected);
        assert!(g.absent.is_empty());
        assert_eq!(protection(base), PAGE_READONLY);
        assert_eq!(protection(base + half), PAGE_READWRITE);
        // Still written like any memory of its owner's.
        ((base + half) as *mut u8).write_volatile(1);

        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: base as *mut _,
        });
        VirtualFree((base + half) as *mut _, 0, MEM_RELEASE);
        CloseHandle(mapping);
    }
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

#[test]
fn ask_once_uncovered_falls_back_per_range_when_run_head_is_known_view() {
    // Two close uncovered ranges (pages 10..11 and 12..13) group into one
    // run [10, 13); because the run head (page 10) is a known view, the whole
    // run falls back to per-range asks so page 10 is skipped and [12, 13) is asked.
    let mut ahead = Vec::new();
    let ranges = [(10 * PAGE, 11 * PAGE), (12 * PAGE, 13 * PAGE)];
    let mut asked = Vec::new();
    let added = super::ahead::ask_once_uncovered(
        &mut ahead,
        &ranges,
        |first| first == 10,
        |first, last| {
            asked.push((first, last));
            true
        },
    );
    assert_eq!(asked, vec![(12, 13)]);
    assert_eq!(added, vec![(12, 13)]);
    assert_eq!(ahead, vec![(12, 13)]);
}
