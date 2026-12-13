use super::joins::*;
use super::layout::*;
use super::low4g::*;
use super::physical1::*;
use super::reservations::*;
use super::*;

#[test]
fn physical_mapping_size_rejects_overflow() {
    assert_eq!(physical_mapping_size(usize::MAX), None);
    assert_eq!(physical_mapping_end(usize::MAX - PAGE + 1, 2), None);
}

#[test]
fn forget_reservation_removes_only_an_unchanged_reservation() {
    let mut physical = Physical::default();
    physical.reservations.insert(0x1_0000, 0x2_0000);
    assert_eq!(physical.wanted(0x1_0000), Some(0));
    // A different size was captured: not this reservation, kept.
    physical.forget_reservation(0x1_0000, 0x9999);
    assert_eq!(physical.wanted(0x1_0000), Some(0));
    // The recorded size: released, empty, and no longer wanted.
    physical.forget_reservation(0x1_0000, 0x2_0000);
    assert!(physical.reservations.is_empty());
    assert_eq!(physical.wanted(0x1_0000), None);
}

/// A complete walk's total.
fn walk(reservations: &mut BTreeMap<usize, usize>) -> usize {
    committed_private(reservations).expect("a complete walk")
}

/// A query that fails partway gives no total, and the reservation is
/// kept to be walked again; one that answers every region gives one.
#[test]
fn title_memory_walk_with_a_failed_query_gives_no_total() {
    use windows_sys::Win32::System::Memory::MEM_PRIVATE;
    const BASE: usize = 0x10_0000_0000;
    let region = |at: usize, size: usize| MEMORY_BASIC_INFORMATION {
        BaseAddress: at as *mut c_void,
        AllocationBase: BASE as *mut c_void,
        RegionSize: size,
        State: MEM_COMMIT,
        Type: MEM_PRIVATE,
        ..Default::default()
    };
    let mut reservations = BTreeMap::from([(BASE, 4 * MIB)]);
    // The first 1 MiB answered, then nothing.
    let mut asked = 0;
    let total = committed_private_with(&mut reservations, |at| {
        asked += 1;
        (at == BASE).then(|| region(at, MIB))
    });
    assert_eq!(total, None, "a partial total is not given");
    assert_eq!(asked, 2);
    assert!(reservations.contains_key(&BASE), "kept, to be walked again");
    // A region of no size is no answer either.
    let total = committed_private_with(&mut reservations, |at| {
        Some(region(at, if at == BASE { MIB } else { 0 }))
    });
    assert_eq!(total, None);
    // Every region answered: the whole.
    let total = committed_private_with(&mut reservations, |at| Some(region(at, MIB)));
    assert_eq!(total, Some(4 * MIB));
}

/// A reservation counts what is committed of it.
#[test]
fn title_memory_counts_committed_pages_of_its_reservations() {
    const SIZE: usize = 4 * MIB;
    // SAFETY: a fresh reservation of our own.
    let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(base, 0);
    let mut reservations = BTreeMap::from([(base, SIZE)]);
    assert_eq!(walk(&mut reservations), 0, "reserved only");
    // Two separate committed ranges: 64 KiB at the start, 1 MiB at 2 MiB.
    for (at, len) in [(base, 64 << 10), (base + 2 * MIB, MIB)] {
        // SAFETY: inside the reservation.
        assert!(
            !unsafe { VirtualAlloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }
                .is_null()
        );
    }
    assert_eq!(walk(&mut reservations), (64 << 10) + MIB);
    assert_eq!(reservations.len(), 1);
    // SAFETY: our reservation, released whole.
    assert_ne!(
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) },
        0
    );
}

/// A reservation whose base was reused by a smaller allocation, with
/// another allocation right after it, is forgotten: the walk never
/// counts memory of another allocation. (Told by a fake query, so no
/// test depends on the system giving an address back.)
#[test]
fn title_memory_forgets_a_reservation_whose_base_is_reused_smaller() {
    use windows_sys::Win32::System::Memory::MEM_PRIVATE;
    const BASE: usize = 0x11_0000_0000;
    const SIZE: usize = 4 * MIB;
    const SMALL: usize = 64 << 10;
    let mut reservations = BTreeMap::from([(BASE, SIZE)]);
    // At the base, a committed 64 KiB allocation of its own base; after
    // it, another allocation's.
    let total = committed_private_with(&mut reservations, |at| {
        Some(MEMORY_BASIC_INFORMATION {
            BaseAddress: at as *mut c_void,
            AllocationBase: (if at < BASE + SMALL {
                BASE
            } else {
                BASE + SMALL
            }) as *mut c_void,
            RegionSize: SMALL,
            State: MEM_COMMIT,
            Type: MEM_PRIVATE,
            ..Default::default()
        })
    });
    assert_eq!(total, Some(0), "nothing of another allocation is counted");
    assert!(
        reservations.is_empty(),
        "the stale reservation is forgotten"
    );
}

/// A reservation the title releases is counted until then and forgotten
/// at the release, so a later allocation of exactly the same base and
/// size (which the walk alone could not tell apart) is never counted.
#[test]
fn title_memory_forgets_a_reservation_at_its_release() {
    const SIZE: usize = 4 * MIB;
    // SAFETY: a fresh reservation of our own, committed in full.
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            SIZE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(base, 0);
    record_reservation(base, SIZE);
    assert_eq!(
        walk(&mut BTreeMap::from([(base, SIZE)])),
        SIZE,
        "counted before the release"
    );
    assert_ne!(title_virtual_free(base as *mut c_void, 0, MEM_RELEASE), 0);
    assert!(
        !reservations().contains_key(&base),
        "forgotten at the release"
    );
}

/// A release forgets only the entry it found: one recorded at the same
/// base by another thread between the release and the forgetting stays.
/// A failed release forgets nothing.
#[test]
fn a_release_forgets_only_the_reservation_it_released() {
    const SIZE: usize = 4 * MIB;
    // Addresses no test allocates; `free` stands in for the host.
    let (raced, plain, failed) = (0x7d_0000_0000, 0x7d_1000_0000, 0x7d_2000_0000);
    record_reservation(raced, SIZE);
    let first = reservations()[&raced];
    assert!(release_reservation(raced, || {
        record_reservation(raced, SIZE);
        true
    }));
    let after = reservations().get(&raced).copied();
    assert!(
        after.is_some_and(|r| r != first),
        "the new reservation stays: {after:?}"
    );
    record_reservation(plain, SIZE);
    assert!(release_reservation(plain, || true));
    assert!(!reservations().contains_key(&plain));
    record_reservation(failed, SIZE);
    assert!(!release_reservation(failed, || false));
    assert!(
        reservations().contains_key(&failed),
        "not released, not forgotten"
    );
    reservations().retain(|&at, _| at != raced && at != failed);
}

/// `XMemVirtualAlloc` records a reservation of its own but not a
/// placeholder for 64 KiB pages, and the 32-bit default allocator's
/// block is a reservation forgotten at `XMemFreeDefault`.
#[test]
fn xmem_records_its_reservations_but_not_placeholders() {
    const SIZE: usize = 4 * MIB;
    let at = XMemVirtualAlloc(
        std::ptr::null_mut(),
        SIZE,
        MEM_RESERVE | MEM_COMMIT,
        0,
        PAGE_READWRITE,
    ) as usize;
    assert_ne!(at, 0);
    assert_eq!(reservations().get(&at).map(|r| r.size), Some(SIZE));
    assert_ne!(title_virtual_free(at as *mut c_void, 0, MEM_RELEASE), 0);
    assert!(!reservations().contains_key(&at));
    assert!(records(MEM_RESERVE) && records(MEM_RESERVE | MEM_COMMIT));
    assert!(!records(MEM_COMMIT) && !records(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER));
    let placeholder = XMemVirtualAlloc(
        std::ptr::null_mut(),
        SIZE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    ) as usize;
    assert_ne!(placeholder, 0);
    assert!(
        !reservations().contains_key(&placeholder),
        "a placeholder is not recorded"
    );
    let block = XMemAllocDefault(SIZE, ALLOC_32BIT);
    assert!(!block.is_null());
    assert!(
        reservations().contains_key(&(block as usize)),
        "a 32-bit block is a reservation"
    );
    XMemFreeDefault(block, ALLOC_32BIT);
    assert!(
        !reservations().contains_key(&(block as usize)),
        "forgotten at its free"
    );
}

/// `LARP_TITLE_MEMORY` and what the title is told.
#[test]
fn the_title_is_told_its_own_memory_only_when_asked_and_known() {
    assert_eq!(title_mode(None), Some(false));
    assert_eq!(title_mode(Some("process")), Some(false));
    assert_eq!(title_mode(Some(" Title ")), Some(true));
    for unknown in ["1", "on", "titel"] {
        assert_eq!(title_mode(Some(unknown)), None, "{unknown}");
    }
    assert_eq!(told(Some(5), 9, true), 5);
    assert_eq!(told(Some(5), 9, false), 9);
    assert_eq!(told(None, 9, true), 9, "no figure yet: the process'");
}

/// The release hook serves the title's `VirtualFree` from kernel32,
/// kernelbase and the memory API set, and is listed only when asked.
#[test]
fn the_release_hook_is_listed_only_with_title_memory() {
    let hook = release_module();
    assert_eq!(
        hook.dlls,
        ["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"]
    );
    assert_eq!(
        hook.exports[0].address,
        title_virtual_free as *const () as usize
    );
    let listed = |title| {
        super::super::all_with(title)
            .iter()
            .any(|m| m.name == hook.name)
    };
    assert!(listed(true) && !listed(false));
}

/// The walk of a copy forgets a reservation found released, but not a
/// new one recorded at the same base meanwhile (another number).
#[test]
fn title_memory_walk_forgets_released_but_keeps_one_recorded_since() {
    use windows_sys::Win32::System::Memory::MEM_FREE;
    const SIZE: usize = 4 * MIB;
    // An address no test allocates; the walk is told it is free.
    let base = 0x7e_0000_0000;
    record_reservation(base, SIZE);
    let first = reservations()[&base];
    // The walk's copy, and its finding: released.
    let recorded = [(base, first)];
    let mut walked = BTreeMap::from([(base, SIZE)]);
    let free = |at: usize| {
        Some(MEMORY_BASIC_INFORMATION {
            BaseAddress: at as *mut c_void,
            RegionSize: SIZE,
            State: MEM_FREE,
            ..Default::default()
        })
    };
    assert_eq!(committed_private_with(&mut walked, free), Some(0));
    assert!(walked.is_empty(), "found released");
    // Meanwhile the title made it again.
    record_reservation(base, SIZE);
    let second = reservations()[&base];
    assert_ne!(first, second);
    forget_walked_out(&recorded, &walked);
    assert_eq!(
        reservations().get(&base),
        Some(&second),
        "the newer one stays"
    );
    // Without one made since, the released one is forgotten.
    forget_walked_out(&[(base, second)], &walked);
    assert!(!reservations().contains_key(&base));
}

/// Physical pages count from their allocation to their release, a page
/// at a time, and a page released twice counts once.
#[test]
fn title_memory_counts_physical_pages_while_they_are_held() {
    let before = PHYSICAL_BYTES.load(Ordering::Relaxed);
    let mut count = 3usize;
    let mut pages = [0usize; 3];
    assert_eq!(
        XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
        1
    );
    assert_eq!(count, 3);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + 3 * PAGE);
    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + PAGE);
    // The first again (already released) and the last: only the last counts.
    let again = [pages[0], pages[2]];
    assert_eq!(XMemFreePhysicalPages(2, again.as_ptr()), 1);
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
    // A failed allocation counts nothing.
    let mut none = 0usize;
    assert_eq!(
        XMemAllocatePhysicalPages(0, &mut none, pages.as_mut_ptr()),
        0
    );
    assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
}

/// `XMemAllocDefault` blocks count while they live.
#[test]
fn title_memory_counts_default_allocator_blocks() {
    let before = HEAP_BYTES.load(Ordering::Relaxed);
    let block = XMemAllocDefault(1000, 0);
    assert!(!block.is_null());
    assert!(HEAP_BYTES.load(Ordering::Relaxed) >= before + 1000);
    XMemFreeDefault(block, 0);
    assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), before);
}

/// A free that names no live block frees nothing: not an interior
/// pointer, not a foreign one, not a double free.
#[test]
fn a_free_that_names_no_live_block_frees_nothing() {
    let before = HEAP_BYTES.load(Ordering::Relaxed);
    let block = XMemAllocDefault(1000, 0);
    assert!(!block.is_null());
    let counted = HEAP_BYTES.load(Ordering::Relaxed);
    assert!(counted >= before + 1000);
    // Interior and foreign pointers free nothing (and read nothing).
    XMemFreeDefault((block as *const u8).wrapping_add(8) as *mut _, 0);
    XMemFreeDefault(0x1_0000usize as *mut _, 0);
    assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), counted);
    // The real free counts the block out; a second one does not again.
    XMemFreeDefault(block, 0);
    let freed = HEAP_BYTES.load(Ordering::Relaxed);
    XMemFreeDefault(block, 0);
    assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), freed);
}

/// Byte counters saturate instead of wrapping: adding past the top
/// stays there, and subtracting past zero (a second free of a block
/// already accounted) stops at zero, so usage is never read as a
/// huge figure from a wrapped counter.
#[test]
fn byte_counters_saturate_instead_of_wrapping() {
    assert_eq!(saturating_add_bytes(5, 3), 8);
    assert_eq!(saturating_add_bytes(usize::MAX - 1, 1), usize::MAX);
    assert_eq!(saturating_add_bytes(usize::MAX, 1), usize::MAX);
    assert_eq!(saturating_sub_bytes(5, 3), 2);
    assert_eq!(saturating_sub_bytes(3, 5), 0);
    assert_eq!(saturating_sub_bytes(0, 1), 0);

    let full = AtomicUsize::new(usize::MAX);
    counter_add(&full, 1);
    assert_eq!(full.load(Ordering::Relaxed), usize::MAX);

    let counter = AtomicUsize::new(1000);
    counter_sub(&counter, 1000);
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    // The second free counts nothing more: the balance stays at zero.
    counter_sub(&counter, 1000);
    assert_eq!(counter.load(Ordering::Relaxed), 0);
}

/// The figures told to the title saturate in both directions: the
/// used sum stops at the top, and a transferred figure larger than
/// the budgets (a `standard` since shrunk) leaves a limit of zero.
#[test]
fn title_figures_saturate_instead_of_wrapping() {
    assert_eq!(title_used_total(1, 2, 3), 6);
    assert_eq!(title_used_total(usize::MAX - 1, 1, 1), usize::MAX);
    assert_eq!(title_used_total(usize::MAX, 1, 1), usize::MAX);
    assert_eq!(title_limit_bytes(10, 5, 3), 12);
    assert_eq!(title_limit_bytes(10, 5, 15), 0);
    assert_eq!(title_limit_bytes(10, 5, 20), 0);
    assert_eq!(title_limit_bytes(usize::MAX, 1, 0), usize::MAX);
    assert_eq!(title_limit_bytes(usize::MAX, usize::MAX, usize::MAX), 0);
}

/// A reservation of `PAGES` placeholder pages cut at `cuts` (pages from
/// its start), with the placeholders `known` (start and length in
/// pages) believed, and a view mapped in place of the placeholder that
/// starts at page `view`: its base and the beliefs.
fn placeholders_cut(
    cuts: &[usize],
    known: &[(usize, usize)],
    view: Option<usize>,
) -> (usize, Physical) {
    // SAFETY: reserves a placeholder of our own.
    let base = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            PAGES * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    } as usize;
    assert_ne!(base, 0);
    let mut from = 0;
    for &cut in cuts {
        // SAFETY: splits `[from, cut)` out of the placeholder that is the reservation's rest.
        let split = unsafe {
            VirtualFree(
                (base + from * PAGE) as *mut c_void,
                (cut - from) * PAGE,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        };
        assert_ne!(split, 0);
        if view == Some(from) {
            let len = (cut - from) * PAGE;
            // SAFETY: a section of our own, mapped in place of the
            // placeholder just split out; the view keeps the section.
            let mapped = unsafe {
                let section = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | SEC_RESERVE,
                    0,
                    len as u32,
                    std::ptr::null(),
                );
                assert!(!section.is_null());
                let mapped = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (base + from * PAGE) as *const c_void,
                    0,
                    len,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                CloseHandle(section);
                mapped
            };
            assert_eq!(mapped.Value as usize, base + from * PAGE);
        }
        from = cut;
    }
    let mut physical = Physical::default();
    for &(at, len) in known {
        physical.placeholders.0.insert(base + at * PAGE, len * PAGE);
    }
    (base, physical)
}
const PAGES: usize = 16;

/// The placeholders (and a view in place of one) the system has over the
/// reservation at `base` (start and length in pages), which are then
/// released.
fn placeholders_there(base: usize) -> Vec<(usize, usize)> {
    let (mut there, mut at) = (Vec::new(), base);
    while at < base + PAGES * PAGE {
        // SAFETY: a plain query of our own reservation.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert_ne!(got, 0);
        assert_eq!(
            info.AllocationBase as usize, at,
            "a placeholder starts where the one before ends"
        );
        there.push(((at - base) / PAGE, info.RegionSize / PAGE));
        // SAFETY: releases a placeholder of our own, or takes our view away.
        let released = unsafe {
            if info.Type == windows_sys::Win32::System::Memory::MEM_MAPPED {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: at as *mut c_void,
                    },
                    0,
                )
            } else {
                VirtualFree(at as *mut c_void, 0, MEM_RELEASE)
            }
        };
        assert_ne!(released, 0);
        at += info.RegionSize;
    }
    there
}

/// `join` leaves what it left when it split both ends out every time
/// (`join_split` with nothing spared, which is the body it had): the same
/// answer, the same placeholders in the system and the same beliefs,
/// whether the ends are known, unknown or wrongly believed, and where
/// the range cannot be joined (it lies over a mapped view).
#[test]
fn a_join_that_spares_known_ends_leaves_what_both_splits_left() {
    type Case = (
        &'static str,
        &'static [usize],
        &'static [(usize, usize)],
        (usize, usize),
        Option<usize>,
    );
    let cases: [Case; 10] = [
        (
            "a page joins the view lifted before it",
            &[2, 6],
            &[(2, 4)],
            (2, 5),
            None,
        ),
        (
            "a page joins the view lifted after it",
            &[7, 11],
            &[(7, 4)],
            (6, 5),
            None,
        ),
        (
            "a page between two views lifted",
            &[2, 6, 7, 10],
            &[(2, 4), (7, 3)],
            (2, 8),
            None,
        ),
        ("nothing known", &[], &[], (3, 5), None),
        (
            "pages taken away one by one",
            &[4, 5, 6, 7, 8],
            &[(4, 1), (5, 1), (6, 1), (7, 1)],
            (4, 4),
            None,
        ),
        ("a start wrongly believed", &[], &[(3, 2)], (3, 5), None),
        ("an end wrongly believed", &[2], &[(2, 6)], (2, 5), None),
        (
            "both ends wrongly believed",
            &[],
            &[(3, 2), (6, 2)],
            (3, 5),
            None,
        ),
        (
            "a view after the view lifted",
            &[2, 6, 8],
            &[(2, 4)],
            (2, 5),
            Some(6),
        ),
        (
            "a view in a range with nothing known",
            &[4, 6],
            &[],
            (3, 5),
            Some(4),
        ),
    ];
    for (what, cuts, known, (at, len), view) in cases {
        let after = |spare: bool| {
            let (base, mut physical) = placeholders_cut(cuts, known, view);
            let joined = if spare {
                join(&mut physical, base + at * PAGE, len * PAGE)
            } else {
                join_split(&mut physical, base + at * PAGE, len * PAGE, [false; 2])
            };
            let believed: Vec<(usize, usize)> = physical
                .placeholders
                .0
                .iter()
                .map(|(&start, &len)| ((start - base) / PAGE, len / PAGE))
                .collect();
            (joined, placeholders_there(base), believed)
        };
        let (spared, both) = (after(true), after(false));
        assert_eq!(spared, both, "{what}");
        assert_eq!(spared.0, view.is_none(), "{what}");
        // Joined: one placeholder of exactly the range, and known to be.
        assert_eq!(
            spared.1.contains(&(at, len)),
            spared.0,
            "{what}: the system's, {:?}",
            spared.1
        );
        assert_eq!(
            spared.2.contains(&(at, len)),
            spared.0,
            "{what}: believed, {:?}",
            spared.2
        );
    }
}

/// What `Placeholders::starts` and `ends` say of the placeholders known.
#[test]
fn placeholders_known_to_start_and_end() {
    let mut known = Placeholders::default();
    known.one(4 * PAGE, 2 * PAGE);
    assert!(known.starts(4 * PAGE) && known.ends(6 * PAGE));
    assert!(!known.starts(5 * PAGE) && !known.starts(6 * PAGE));
    assert!(!known.ends(4 * PAGE) && !known.ends(5 * PAGE) && !known.ends(7 * PAGE));
    known.one(6 * PAGE, PAGE);
    assert!(known.starts(6 * PAGE) && known.ends(6 * PAGE) && known.ends(7 * PAGE));
}
