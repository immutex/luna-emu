use super::mapped::*;
use super::nullpage::*;
use super::*;

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied):
/// 803 windows held 3.3 GB in one run's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB; of one run's 3,236 MB of windows,
/// 1,988 MB were ever copied, and 513 of its 782 windows (2,052 MB) were
/// asked for without a length, a root view that reads from its address to
/// the window's end. Cut on a 256 KiB grid, windows of draws that
/// bound different ranges of the same memory each copied their range: 350
/// MB copied per frame against 120 MB, 7,087 write-watch askings against
/// 2,600, and 5,263 windows (4.5 GB) let go in two minutes against 393 in
/// a whole run.
pub(super) const WINDOW: u64 = 4 << 20;

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
pub(super) fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.lock_or_poison();
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Copies of title memory outside buffers, by (start, length).
pub(super) static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());
/// Number of entries in [`LOOSE`], maintained under [`LOOSE`] so
/// [`let_go_idle`] can short-circuit lock-free before querying RAM/VRAM.
pub(super) static LOOSE_LEN: AtomicUsize = AtomicUsize::new(0);

/// The title memory an ask through a window reads, as (address, bytes):
/// its own range `[address, end)`, or, for an ask without a length (a root
/// view, which reads on to its copy's end), from its address to the
/// window's end.
pub(super) fn window_reach(
    address: u64,
    end: u64,
    window_end: u64,
    unsized_ask: bool,
) -> (u64, u64) {
    let until = if unsized_ask { window_end } else { end };
    (address, until.max(address.saturating_add(1)) - address)
}

#[track_caller]
pub(super) fn loose(address: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    let mut map = LOOSE.lock_or_poison();
    let (start, len) = window_of(address, end, WINDOW);
    // A window that would begin in the first 64 KiB, for an ask above it
    // ([`NULL_PAGE`]): none either. One run refused every ask below
    // 0x10000 and still had the window at 0 (1.3 refreshes a frame, 5.6 MB,
    // 4.6 ms): an ask at 0x10000 or a little above, outside every buffer,
    // makes the 4 MiB window from 0 all the same. Such asks come from the
    // directory of title memory by address (`crate::memory`), which makes
    // a copy for a 64 KiB page a shader reached by a raw address (the
    // structure builder's stages reached page 0x10000) and asks for the page's start
    // without a length; on Wine 0x10000 holds a thread's stack ("a copy of
    // title memory spans a guard page ... copy=0x0+0x400000 region=0x11000").
    if start < NULL_PAGE {
        drop(map);
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, end - address, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        crate::host::note_used(&shadow.used);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    if let Some(shadow) = map.get(&(start, len)) {
        // Every ask is checked here as when a window is made: a buffer
        // taken since the window was made may lie in its reach (an ask
        // without a length reads on to the window's end; a sized ask may
        // start below the buffer and run into it).
        let (at, bytes) = window_reach(address, end, start + len, unsized_ask);
        if crate::regions::touches_taken(at as usize, bytes as usize) {
            crate::regions::ask_reaches_taken(
                address as usize,
                bytes as usize,
                start as usize,
                len as usize,
                std::panic::Location::caller(),
            );
            // The window's bytes over a taken buffer are title memory's, not
            // the GPU's: serving them builds views from stale descriptor
            // words (at a DLSS level change, taken buffers land inside live
            // descriptor-table ranges and every such view drove ~180 ms of
            // garbage GPU work a frame). Refuse the ask instead: the view
            // goes null and the frame flows. The window goes too, its whole
            // range told changed (`crate::shadow::registry` on a take), so
            // views made over it earlier are made again instead of reading
            // its stale bytes over the taken buffer forever; asks that do
            // not cross the taken buffer remake it fresh.
            map.remove(&(start, len));
            LOOSE_LEN.store(map.len(), Ordering::Release);
            drop(map);
            crate::descriptor::stage::changed(start, start + len);
            return None;
        }
        note(shadow);
        return Some(shadow.clone());
    }
    // Memory the GPU owns: a window of its own in the card's memory, kept
    // for the run. Outside buffers there it shows bytes no buffer's copy
    // shares (said once: no such ask is expected, the title's pool holds
    // buffer and texture objects only).
    if crate::regions::owned(start as usize, len as usize) {
        crate::regions::refused(
            crate::regions::Refused::Window,
            address as usize,
            (end - address) as usize,
        );
        let (shadow, needs_zero_size) = Shadow::owned_copy(start, len, true)?;
        let shadow = Arc::new(shadow);
        if needs_zero_size > 0 {
            crate::ownedslab::queue_zero_range(&shadow.buffer, 0, needs_zero_size);
        }
        note(&shadow);
        map.insert((start, len), shadow.clone());
        LOOSE_LEN.store(map.len(), Ordering::Release);
        crate::descriptor::stage::changed(start, start + len);
        return Some(shadow);
    }
    // Partly over a taken buffer (`crate::wcheap`): mirrored as any window,
    // its bytes there title memory's (counted). That is wrong for an ask
    // that reads them: an ask inside a buffer gets the buffer's copy
    // (`lookup`), and a view through the window reads its own range alone,
    // so an ask whose reach meets the taken buffer is refused (null view)
    // rather than served the window's stale bytes there.
    if crate::regions::touches_taken(start as usize, len as usize) {
        crate::regions::window_over_taken(
            address as usize,
            (end - address) as usize,
            start as usize,
            len as usize,
            std::panic::Location::caller(),
        );
        let (at, bytes) = window_reach(address, end, start + len, unsized_ask);
        if crate::regions::touches_taken(at as usize, bytes as usize) {
            crate::regions::ask_reaches_taken(
                address as usize,
                bytes as usize,
                start as usize,
                len as usize,
                std::panic::Location::caller(),
            );
            return None;
        }
    }
    // Mapped in the card's memory, with room (`WINDOW_MAPPED_MOST`).
    let mapped = window_mapped_for(len);
    let is_mapped = mapped.is_some();
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host()?.shared_buffer(crate::hostmem::Pool::Copies, len)?,
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::trace!(
        start = format_args!("{start:#x}"),
        len,
        "host copy: of loose memory, made"
    );
    #[cfg(feature = "diagnostics")]
    if crate::bufobj::counts_miss(address as usize) {
        padded::window_made();
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.mapped = is_mapped;
    let shadow = Arc::new(shadow);
    note(&shadow);
    map.insert((start, len), shadow.clone());
    LOOSE_LEN.store(map.len(), Ordering::Release);
    crate::descriptor::stage::changed(start, start + len);
    Some(shadow)
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .lock_or_poison()
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}
