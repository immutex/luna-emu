use super::ahead::*;
use super::guardops::*;
use super::guards::*;
use super::journal::*;
use super::*;

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if !kept() || len == 0 {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.written.insert(page, now);
    }
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
pub(super) fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
pub(super) fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    let _zone = luna_tracy::zone!("write watch: GetWriteWatch over the asked run");
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = crate::vmcalls::timed(
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        },
        |r| {
            if *r == 0 {
                crate::vmcalls::Vm::Watch
            } else {
                crate::vmcalls::Vm::WatchFailed
            }
        },
    ) != 0;
    #[cfg(feature = "diagnostics")]
    calls::note(0, first, last, failed);
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    let Journal { found, written, .. } = j;
    let mut last_page = usize::MAX;
    for &at in &found[..count] {
        let page = at / PAGE;
        if page != last_page {
            last_page = page;
            written.insert(page, now);
        }
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// Like [`asked`], but scans the covered journal range in place with zero heap
/// allocation and short-circuits on the first matching page.
pub(crate) fn asked_any(
    start: usize,
    end: usize,
    mut pred: impl FnMut(usize, u64) -> bool,
) -> Option<bool> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal_read();
    ahead_covers(&j.ahead, first, last)
        .then(|| j.written.range(first..last).any(|(&p, &w)| pred(p, w)))
}

/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
#[cfg(test)]
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal_read();
    ahead_covers(&j.ahead, first, last).then(|| {
        (
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        )
    })
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is neither write-watched nor
/// view memory, which is guarded.
pub(crate) fn writes(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let mut out = Vec::new();
    let now = writes_into(start, end, &mut out)?;
    Some((now, out))
}

/// Like [`writes`], reusing `out` to avoid per-refresh heap allocations across
/// parallel refresh workers.
pub(crate) fn writes_into(start: usize, end: usize, out: &mut Vec<(usize, u64)>) -> Option<u64> {
    let _zone = luna_tracy::zone_fine!("write watch: writes in a range");
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    out.clear();
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Fast read-only path: when asked ahead for the submission, parallel
    // refresh threads share the journal without serializing on a mutex.
    {
        let j = journal_read();
        if ahead_covers(&j.ahead, first, last) {
            out.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
            return Some(j.ahead_asked);
        }
    }
    let mut j = journal_write();
    let j = &mut *j;
    // Re-check after acquiring the write lock.
    if ahead_covers(&j.ahead, first, last) {
        out.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
        return Some(j.ahead_asked);
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // A known view: the asking would fail.
    let view = known_view(&guards(), first);
    if view {
        crate::vmcalls::spared();
    }
    // SAFETY: the answer buffer holds `count` entries.
    let failed = view
        || crate::vmcalls::timed(
            || unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    (first * PAGE) as *const _,
                    (last - first) * PAGE,
                    j.found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            },
            |r| {
                if *r == 0 {
                    crate::vmcalls::Vm::Watch
                } else {
                    crate::vmcalls::Vm::WatchFailed
                }
            },
        ) != 0;
    #[cfg(feature = "diagnostics")]
    if !view {
        calls::note(1, first, last, failed);
        calls::covered(first, last, start, end);
    }
    let guarded = if failed {
        count = 0;
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::GuardUs,
            guarding.elapsed().as_micros() as u64,
        );
        written?
    } else {
        Vec::new()
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    j.asked += 1;
    let now = j.asked;
    let Journal { found, written, .. } = j;
    let mut last_page = usize::MAX;
    for &at in &found[..count] {
        let page = at / PAGE;
        if page != last_page {
            last_page = page;
            written.insert(page, now);
        }
    }
    for page in guarded {
        written.insert(page, now);
    }
    out.extend(written.range(first..last).map(|(&p, &w)| (p, w)));
    Some(now)
}
