use super::joins::*;
use super::physical1::*;
use super::reservations::*;
use super::*;

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
pub(super) const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        if physical.pages.remove(&unsafe { *pages.add(i) }).is_some() {
            PHYSICAL_BYTES.fetch_sub(PAGE, Ordering::Relaxed);
        }
    }
    1
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    let Some(end) = physical_mapping_end(base, n) else {
        return std::ptr::null_mut();
    };
    let size = end - base;
    #[cfg(feature = "diagnostics")]
    count_change(n, !pages.is_null());
    let mut physical = physical();
    // Pages already shown where the title maps them are left as they are.
    // Each change of mapping takes whole views away and maps them again,
    // and under Wine each of those holds the lock over the process's memory
    // map across wineserver requests, which every write-watch asking and
    // protection change of ours waits for. Pages that stay where they are
    // show the same bytes: nothing is told to the GPU side either.
    if !pages.is_null() && n > 0 {
        // SAFETY: the title passes `n` page numbers.
        let wanted = unsafe { std::slice::from_raw_parts(pages, n) };
        if shown_already(&physical, base, wanted) {
            luna_gpu::mapping_note(3, n as u64);
            return address;
        }
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`luna_gpu::title_memory_remapping`); reads of other
    // bytes go on.
    //
    // The table is held across that wait, so a change that waits for a
    // reader in place stops every other mapping call (and `mapped_pages`
    // gives nothing) until the read ends. What that costs is the log's
    // "ms of them waiting for reads in place" on the line of changes of
    // title memory's mapping. No exception handler needs the table
    // (`alias_pool_pages`), so a fault never waits on it. When
    // that figure is no longer zero, the steps that lift it: under the table,
    // compute the range and whether it is shown already; let the table go;
    // wait for the readers holding nothing; take the table again and compute
    // the range again; go on if it lies inside the range waited for, else
    // wait again over the union of the two. The lock order is then the
    // spans' wait before the table, never the table and then the wait.
    let (from, to) = reach(&physical, base, end - base);
    let (from, to) = if pages.is_null() {
        (from, to)
    } else {
        joins(&physical, from, to)
    };
    let _changing = luna_gpu::title_memory_remapping(from, to - from);
    unmap(&mut physical, base, size);
    if pages.is_null() {
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    // Pages mapped for the first time take their places by their
    // addresses (`Physical::slice`).
    let wanted = physical.wanted(base);
    for (k, page) in pages.iter().enumerate() {
        physical.slice(*page, wanted.map(|w| w + k));
    }
    let mut i = 0;
    while i < n {
        let Some(first) = physical.placed(pages[i]) else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.placed(*page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if let Some(next) = pages.get(i + run).and_then(|page| physical.placed(*page)) {
            let why = if Arc::ptr_eq(&next.section, &first.section) {
                luna_gpu::ViewShort::Place
            } else {
                luna_gpu::ViewShort::Section
            };
            luna_gpu::title_memory_view_short(why, 1);
        }
        if !map_joined(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Whether the thread is in `XMemMapPhysicalPagesScatter`.
    static IN_SCATTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics: an `XMemMapPhysicalPages` call of `n` pages, mapping them
/// (`map`) or clearing them, counted by who called: the scattered mapping,
/// or the title from where it returns to (taken from the stack; first frame
/// skipped is this function, the second `XMemMapPhysicalPages`).
#[cfg(feature = "diagnostics")]
#[inline(never)]
pub(super) fn count_change(n: usize, map: bool) {
    let origin = if IN_SCATTER.get() {
        luna_gpu::MappingOrigin::Scatter
    } else {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame.
        let found =
            unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1;
        luna_gpu::MappingOrigin::Title {
            at: if found { frame as usize } else { 0 },
            image: crate::runtime::main_image().unwrap_or(0),
        }
    };
    luna_gpu::mapping_change(origin, map, n as u64);
}

/// For the alias pool's layout on the host and its diagnostics line
/// (`luna_gpu::regions::pool_pages`, `log_pool`): each 64 KiB page of `[from, to)` a view shows now, as its address and
/// the physical page it shows, named by its section and its place there
/// ([`Physical::slice`]: one place for each page, kept while the page
/// lives). The views are what is mapped, so nothing more is kept for it.
/// `false`, with nothing listed, while a mapping call holds the table: the
/// askers hold locks of `luna_gpu`'s and do not wait for one (a mapping
/// call waits for the title memory's readers under the table's lock).
pub(super) fn mapped_pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
    let physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let first = physical
        .views
        .range(..=from)
        .next_back()
        .filter(|(base, (len, _))| **base + len > from)
        .map_or(from, |(&base, _)| base);
    for (&base, (len, slice)) in physical.views.range(first..to) {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut at = if base < from {
            base + (from - base).next_multiple_of(PAGE)
        } else {
            base
        };
        while at < (base + len).min(to) {
            out.push((at, [section, slice.index + (at - base) / PAGE]));
            at += PAGE;
        }
    }
    true
}

/// Whether every page of `pages` is shown at `base` on, page after page, by
/// the views mapped now: mapping them there again changes nothing.
pub(super) fn shown_already(physical: &Physical, base: usize, pages: &[usize]) -> bool {
    pages.iter().enumerate().all(|(k, page)| {
        let at = base + k * PAGE;
        let Some(want) = physical.placed(*page) else {
            return false;
        };
        physical
            .views
            .range(..=at)
            .next_back()
            .filter(|(start, (size, _))| at < *start + size)
            .is_some_and(|(start, (_, slice))| {
                Arc::ptr_eq(&slice.section, &want.section)
                    && slice.index + (at - start) / PAGE == want.index
            })
    })
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // Addresses that follow one another and are all mapped or all cleared
    // go to `XMemMapPhysicalPages` as one run: one view for the pages that
    // also follow one another in their section, one call to take a run
    // away. A view per page made tens of thousands of views, and under
    // Wine every view mapped or taken away costs a walk of the server's
    // list of them all, under the lock over the process's memory map (0.3
    // to 0.4 ms each with the world loaded). Windows cannot cut
    // a mapped view, so a later change of one page of a run takes its view
    // away whole and maps the rest again; a title thread touching the rest
    // in that moment faults, waits and goes on
    // (`luna_gpu::title_memory_remapping`'s handler).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (addresses, pages) = unsafe {
            (
                std::slice::from_raw_parts(addresses, n),
                (!pages.is_null()).then(|| std::slice::from_raw_parts(pages, n)),
            )
        };
        let clear = |i: usize| pages.is_none_or(|p| p[i] == 0);
        let runs = (0..n)
            .filter(|&i| {
                i == 0
                    || physical_mapping_end(addresses[i - 1] as usize, 1)
                        != Some(addresses[i] as usize)
                    || clear(i) != clear(i - 1)
            })
            .count();
        luna_gpu::mapping_note(0, 1);
        luna_gpu::mapping_note(1, n as u64);
        luna_gpu::mapping_note(2, runs as u64);
    }
    // The runs' calls below are counted as the scattered mapping's.
    #[cfg(feature = "diagnostics")]
    let _scattering = {
        struct Scattering;
        impl Drop for Scattering {
            fn drop(&mut self) {
                IN_SCATTER.set(false);
            }
        }
        IN_SCATTER.set(true);
        Scattering
    };
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let address = |i: usize| unsafe { *addresses.add(i) };
    // SAFETY: as above.
    let clear = |i: usize| pages.is_null() || unsafe { *pages.add(i) } == 0;
    // Pages shown already where the title maps them stay out of the runs
    // (a run with one of them inside would be taken away and mapped again
    // whole, a gap over a page that does not change).
    let shown: Vec<bool> = {
        let physical = physical();
        (0..n)
            .map(|i| {
                // SAFETY: inside the title's `n` pages.
                !clear(i)
                    && shown_already(&physical, address(i) as usize, unsafe {
                        std::slice::from_raw_parts(pages.add(i), 1)
                    })
            })
            .collect()
    };
    let mut i = 0;
    while i < n {
        if shown[i] {
            luna_gpu::mapping_note(3, 1);
            i += 1;
            continue;
        }
        let mut run = 1;
        while i + run < n
            && !shown[i + run]
            && physical_mapping_end(address(i) as usize, run) == Some(address(i + run) as usize)
            && clear(i + run) == clear(i)
        {
            run += 1;
        }
        // SAFETY: inside the title's `n` pages.
        let page = if clear(i) {
            std::ptr::null()
        } else {
            unsafe { pages.add(i) }
        };
        if XMemMapPhysicalPages(address(i), run, page).is_null() {
            return 0;
        }
        i += run;
    }
    1
}

/// The most a view grows to by joining its neighbours ([`map_joined`]). A
/// view is taken away and mapped again whole for every page that joins it
/// and for every page of it the title changes, and for that moment none of
/// it is mapped.
pub(super) const VIEW_MOST: usize = 64 * PAGE;
