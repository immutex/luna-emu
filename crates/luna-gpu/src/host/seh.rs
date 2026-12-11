//! Fault-tolerant SEH title-memory copy/read/write routines and flight wait diagnostics.

use super::*;

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
#[track_caller]
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _zone = luna_tracy::zone_fine!("copy of title memory");
    // A title copy to or from a piece's address (`crate::pieces`) is made
    // on the card (`crate::list` `copy_owned`); here it is refused.
    if title_dst
        && (crate::pieces::holds(dst as u64, len as u64)
            || crate::pieces::holds(src as u64, len as u64))
    {
        crate::pieces::refused(crate::pieces::Refused::TitleCopy, dst as u64, len as u64);
        return;
    }
    // Into a live piece's system copy: the piece does not see it (counted).
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::pieces::ours(dst as usize, len, crate::pieces::Ours::TitleCopy);
    }
    // A source in a buffer the GPU owns (`crate::wcheap`): its bytes there
    // are not the GPU's; counted by reader.
    if crate::regions::touches_taken(src as usize, len) {
        crate::regions::stale_read(src as usize, len, std::panic::Location::caller());
    }
    if len == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, len);
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::regions::into(dst as usize, len);
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (one run: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // The kernel writes the destination: it must not be guarded. Its
    // consumers are told when this is dropped, at the function's end,
    // whichever way below the bytes went in.
    let _written = title_dst.then(|| {
        // A title copy carried out in title memory: buffer objects of
        // `crate::bufobj`'s class there leave it.
        crate::bufobj::layer_writes(dst as usize, len);
        crate::watch::writing(dst as usize, len)
    });
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    // Into title memory: through the kernel (its protection is the
    // title's, or ours just given back; `crate::safecopy` reads in place
    // only into memory of ours).
    let whole = read_to(src, dst, len, !title_dst);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::MoveUs,
        moved.elapsed().as_micros() as u64,
    );
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len, !title_dst);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::SparseUs,
        sparse.elapsed().as_micros() as u64,
    );
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
pub(super) fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    let _zone = luna_tracy::zone!("read around unmapped pages");
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .saturating_sub(at as usize)
            .min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, true);
            break;
        }
        // Diagnostics: a guard page in a copy's range (a thread's stack
        // beside title memory), said once per region.
        #[cfg(feature = "diagnostics")]
        if info.State == MEM_COMMIT
            && info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0
        {
            static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut said = SAID.lock_or_poison();
            if said.len() < 64 && !said.contains(&(info.AllocationBase as usize)) {
                said.push(info.AllocationBase as usize);
                tracing::debug!(
                    copy = format_args!("{:#x}+{:#x}", src as usize, len),
                    region =
                        format_args!("{:#x}+{:#x}", info.BaseAddress as usize, info.RegionSize),
                    allocation = format_args!("{:#x}", info.AllocationBase as usize),
                    "title memory copies: a copy spans a guard page, read as zeros (said once per region, the first 64)"
                );
            }
        }
        // A guard page (a thread's stack beside title memory)
        // holds nothing of the title's GPU data: zeros, without touching it
        // (reading it takes the guard off, or overflows a stack). Two runs
        // found copies of title memory reaching ten guard pages at
        // the bottom of thread stacks (a window at 0, windows in the low
        // heaps), each read through the kernel.
        let guard = info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0;
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS || guard {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, true);
        }
        offset += n;
    }
}

pub(super) fn read_pieces(src: *const u8, dst: *mut u8, len: usize, in_place: bool) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read_to(at as *const u8, to, n, in_place) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read_to(at as *const u8, to, n, in_place) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// The flights in `line`, oldest first.
pub(super) fn flights_of(line: &Line) -> Vec<&Flight> {
    line.line
        .iter()
        .filter_map(|l| match l {
            Late::Run(flight) => Some(flight),
            _ => None,
        })
        .collect()
}

/// Says `flights` (oldest first, the order they land in; each host queue
/// runs its own in that order): their numbers, then each one's lists in
/// the order they run, each with its
/// pipelines (the title's programs it binds, and of the layer's own passes
/// the host ray-tracing builds and position copies) and, for the
/// first `noted` flights in a diagnostics build, the commands it noted
/// (`LARP_D3D12_DRED`). `what` heads every line; `error` says them as
/// errors, else as warnings.
pub(super) fn say_flights(flights: &[&Flight], what: &str, noted: usize, error: bool) {
    macro_rules! say {
        ($($t:tt)*) => {
            if error { tracing::error!($($t)*) } else { tracing::warn!($($t)*) }
        };
    }
    let numbers: Vec<u64> = flights.iter().map(|f| f.number).collect();
    say!(
        "{what}: {} flights, oldest first (the order they land in): submissions {numbers:?}",
        flights.len()
    );
    for (i, f) in flights.iter().enumerate() {
        #[cfg(not(feature = "diagnostics"))]
        let _ = (i, noted);
        for (k, &n) in f.order.iter().enumerate() {
            let Some(list) = f.lists.get(n).map(crate::list::Detached::host) else {
                continue;
            };
            let pipelines = list.pipelines.lock_or_poison().clone();
            #[cfg(feature = "diagnostics")]
            let notes = list.notes.lock_or_poison();
            #[cfg(feature = "diagnostics")]
            let count = format!("{} commands noted, ", notes.len());
            #[cfg(not(feature = "diagnostics"))]
            let count = "";
            say!(
                "{what}, submission {} ({} queue, fence {}), list {n} ({} of {} as they run): {count}pipelines {pipelines:?}",
                f.number,
                crate::queues::name(f.queue),
                f.fence,
                k + 1,
                f.order.len()
            );
            #[cfg(feature = "diagnostics")]
            if i < noted {
                for note in notes.iter().take(400) {
                    say!(
                        "{what}, submission {}, list {n} command: {}",
                        f.number,
                        note.0.chars().take(6000).collect::<String>()
                    );
                }
            }
        }
    }
}

/// Diagnostics: the flights the card has not finished, as the line holds
/// them now, each with its lists' pipelines and host queue, and the first
/// one's noted commands (each host queue runs its flights in order, so the
/// card stands in that one or in the first of the other queue's). Said
/// when a wait for the card does not end ([`wait_card`]).
#[cfg(feature = "diagnostics")]
pub(super) fn unfinished_flights() {
    let line = line();
    let flights = flights_of(&line);
    if flights.is_empty() {
        tracing::warn!("unfinished: no flight in the line");
        return;
    }
    say_flights(&flights, "unfinished", 1, false);
}

/// One slice of a bounded wait for the card, as `WaitForSingleObject`
/// reported it: signalled, timed out, or failed (never read as signalled).
#[derive(Clone, Copy, PartialEq, Eq)]
enum WaitSlice {
    Signaled,
    TimedOut,
    Failed(u32),
}

impl WaitSlice {
    fn from_win32(status: windows::Win32::Foundation::WAIT_EVENT) -> Self {
        use windows::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
        if status == WAIT_OBJECT_0 {
            Self::Signaled
        } else if status == WAIT_TIMEOUT {
            Self::TimedOut
        } else {
            Self::Failed(status.0)
        }
    }
}

/// How a bounded wait for the card ended.
#[derive(Debug, PartialEq, Eq)]
enum CardWaitOutcome {
    Signaled,
    DeviceRemoved,
    /// The slice budget elapsed while the device is still present: the
    /// caller keeps waiting and says so, instead of killing a healthy run.
    LongWait,
    /// The wait itself failed (e.g. `WAIT_FAILED`): never mistaken for
    /// signalled.
    WaitFailed(u32),
}

/// Polls `wait_slice` in bounded 1-second slices (up to `max_slices`),
/// checking `is_device_removed` after each timed-out (or failed) slice so
/// a removed or hung GPU never deadlocks a release build in
/// `WaitForSingleObject(..., INFINITE)` (upstream #3372).
fn wait_card_bounded(
    max_slices: u32,
    mut wait_slice: impl FnMut(u32) -> WaitSlice,
    mut is_device_removed: impl FnMut() -> bool,
) -> CardWaitOutcome {
    for slice in 0..max_slices {
        match wait_slice(slice) {
            WaitSlice::Signaled => return CardWaitOutcome::Signaled,
            WaitSlice::Failed(code) => {
                if is_device_removed() {
                    return CardWaitOutcome::DeviceRemoved;
                }
                return CardWaitOutcome::WaitFailed(code);
            }
            WaitSlice::TimedOut => {
                if is_device_removed() {
                    return CardWaitOutcome::DeviceRemoved;
                }
            }
        }
    }
    CardWaitOutcome::LongWait
}

/// The rest of a wait for the card that already took long, in 1 s slices
/// (60 s per round, said each round); a removed host device ends the run
/// here. With vkd3d-proton's fault report or breadcrumbs on
/// (`VKD3D_CONFIG=fault`, `breadcrumbs`) a removed device's fences stay
/// where they were (its `command.c`,
/// `d3d12_device_removed_unblocks_fences`), so the wait would never end.
/// Called from `host/submit.rs`'s diagnostics path today; its release
/// submission wait is `INFINITE` there still (out of this lane's files:
/// the bounded replacement is `wait_card` above).
#[allow(dead_code)]
pub(super) fn wait_long(event: HANDLE, what: &str) {
    loop {
        match wait_card_bounded(
            60,
            |_| WaitSlice::from_win32(unsafe { WaitForSingleObject(event, 1_000) }),
            || {
                host_if_initialized()
                    .is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err())
            },
        ) {
            CardWaitOutcome::Signaled => return,
            CardWaitOutcome::DeviceRemoved => {
                fail(format_args!(
                    "host GPU device removed while {what} waited for the card"
                ));
            }
            CardWaitOutcome::WaitFailed(code) => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                fail(format_args!(
                    "WaitForSingleObject failed (status {code:#x}) while {what} waited for the card"
                ));
            }
            CardWaitOutcome::LongWait => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                tracing::warn!(what, "card wait: still not ended after another 60 s");
            }
        }
    }
}

/// Waits for `event`, which the card sets at a fence value. Polls in
/// 1-second slices in every build so a removed device is found promptly
/// and no wait is `INFINITE` (#3372); a wait of more than 10 s is said
/// once when reached (with the unfinished flights, in a diagnostics
/// build), then every 60 s while the device is still present, and again
/// when it ends: a title that stops making frames with no other line
/// then shows whether the card is what it waits for (a shader that does
/// not end, a fence nothing signals) or not.
pub(super) fn wait_card(event: HANDLE, what: &'static str) {
    let _noted = crate::stall::doing(crate::stall::Doing::CardWait, 0);
    let started = std::time::Instant::now();
    let mut warned = false;
    loop {
        let outcome = wait_card_bounded(
            60,
            |slice| {
                // SAFETY: an event of ours.
                let res = WaitSlice::from_win32(unsafe { WaitForSingleObject(event, 1_000) });
                if res == WaitSlice::TimedOut && slice == 9 && !warned {
                    warned = true;
                    tracing::warn!(what, "card wait: not ended after 10 s");
                    #[cfg(feature = "diagnostics")]
                    unfinished_flights();
                }
                res
            },
            || {
                // SAFETY: a plain query.
                host_if_initialized()
                    .is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err())
            },
        );
        match outcome {
            CardWaitOutcome::Signaled => {
                if warned {
                    tracing::warn!(
                        what,
                        ms = started.elapsed().as_millis() as u64,
                        "card wait: ended after all"
                    );
                }
                return;
            }
            CardWaitOutcome::DeviceRemoved => {
                fail(format_args!(
                    "host GPU device removed while {what} waited for the card"
                ));
            }
            CardWaitOutcome::WaitFailed(code) => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                fail(format_args!(
                    "WaitForSingleObject failed (status {code:#x}) while {what} waited for the card"
                ));
            }
            CardWaitOutcome::LongWait => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                tracing::warn!(
                    what,
                    secs = started.elapsed().as_secs(),
                    "card wait: still not ended; the device is still present, waiting on"
                );
            }
        }
    }
}

#[cfg(test)]
mod card_wait_tests {
    use super::{CardWaitOutcome, WaitSlice, wait_card_bounded};

    #[test]
    fn signals_without_checking_device_removal() {
        let mut checks = 0;
        let out = wait_card_bounded(
            60,
            |_| WaitSlice::Signaled,
            || {
                checks += 1;
                true
            },
        );
        assert_eq!(out, CardWaitOutcome::Signaled);
        assert_eq!(checks, 0);
    }

    #[test]
    fn device_removal_after_a_timeout_ends_the_wait() {
        let out = wait_card_bounded(
            60,
            |slice| {
                if slice < 3 {
                    WaitSlice::TimedOut
                } else {
                    WaitSlice::Signaled
                }
            },
            || true,
        );
        assert_eq!(out, CardWaitOutcome::DeviceRemoved);
    }

    #[test]
    fn device_removal_is_checked_after_every_timeout() {
        let mut checks = 0;
        let out = wait_card_bounded(
            3,
            |_| WaitSlice::TimedOut,
            || {
                checks += 1;
                checks == 2
            },
        );
        assert_eq!(out, CardWaitOutcome::DeviceRemoved);
        assert_eq!(checks, 2);
    }

    #[test]
    fn a_full_budget_without_removal_is_a_long_wait() {
        let out = wait_card_bounded(4, |_| WaitSlice::TimedOut, || false);
        assert_eq!(out, CardWaitOutcome::LongWait);
    }

    #[test]
    fn a_failed_slice_is_never_read_as_signaled() {
        let out = wait_card_bounded(60, |_| WaitSlice::Failed(0x102), || false);
        assert_eq!(out, CardWaitOutcome::WaitFailed(0x102));
        // ...unless the device went away under it.
        let out = wait_card_bounded(60, |_| WaitSlice::Failed(0x102), || true);
        assert_eq!(out, CardWaitOutcome::DeviceRemoved);
    }
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    // In a buffer the GPU owns (`crate::wcheap`): counted by reader.
    if crate::regions::touches_taken(src as usize, dst.len()) {
        crate::regions::stale_read(src as usize, dst.len(), std::panic::Location::caller());
    }
    read_title(src, dst)
}

/// [`read_into`] with no count of reads inside buffers the GPU owns: for
/// the one reader that is meant to read them, the upload of a taken
/// buffer's bytes to its copy on the card (`crate::shadow`).
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, dst.len());
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
pub(super) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_to(src, dst, len, true)
}

/// [`read`]; in place ([`crate::safecopy`]) only with `in_place` (the
/// destination is memory of ours) and where the source is known readable.
pub(super) fn read_to(src: *const u8, dst: *mut u8, len: usize, in_place: bool) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // In place, with no call into the system (`crate::safecopy`), where
    // the source is known readable; else the kernel, as before.
    if in_place && crate::safecopy::read(src, dst, len) {
        return true;
    }
    if !in_place {
        crate::safecopy::not_in_place(0, len);
        crate::safecopy::step_read(crate::safecopy::how::TITLE_DST);
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    // (timed with `crate::vmcalls` in diagnostics builds)
    crate::vmcalls::timed(
        || unsafe {
            ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done)
        },
        |_| crate::vmcalls::Vm::Read,
    ) != 0
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether we run under Wine (ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone. Whether every byte was
/// written: if not, a 4 KiB piece or more was not (others may have been).
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // Under Wine, writes into our own process (`NtWriteVirtualMemory`,
    // `WriteProcessMemory`) are wineserver requests, thousands a second
    // in gameplay behind one busy server thread; a read of our own process
    // is copied in place, and checks that its destination is writable
    // first. So there the write is a read from the host copy into the
    // title page.
    let wine = on_wine();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        if wine {
            // SAFETY: the source is our mapped host copy; Wine checks the
            // destination before it copies.
            return unsafe {
                ReadProcessMemory(GetCurrentProcess(), from.cast(), at as _, n, &mut done) != 0
            };
        }
        // Elsewhere with the kernel's own call (`NtWriteVirtualMemory`) and
        // not `WriteProcessMemory`, which first asks what the pages are (as
        // `VirtualQuery` does: about 2 ms a call in the title's big pools,
        // see [`copy_mapped`]): putting back what shaders wrote cost
        // 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their
        // size.
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination and writes nothing it cannot (the caller opened its
        // guards: `crate::watch::writing`).
        unsafe {
            NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
        }
    };
    // (timed with `crate::vmcalls` in diagnostics builds)
    let write =
        |at: usize, n: usize| crate::vmcalls::timed(|| write(at, n), |_| crate::vmcalls::Vm::Write);
    if len == 0 || write(dst as usize, len) {
        return true;
    }
    let mut all = true;
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if !write(at, n) {
                    all = false;
                    crate::shadow::race(7, || {
                        format!("our write into title memory at {at:#x}+{n:#x} failed")
                    });
                }
            });
        }
    });
    all
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
pub(super) fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}
