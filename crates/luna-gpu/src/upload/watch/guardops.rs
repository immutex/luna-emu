use super::guards::*;
use super::handler::*;
use super::*;

/// First block in `[first, last)` absent from `set`, or `last` if every block
/// in `[first, last)` is present. Allocates nothing and stops at the first gap.
#[inline]
pub(super) fn first_missing(set: &BTreeSet<usize>, first: usize, last: usize) -> usize {
    if first >= last {
        return last;
    }
    let mut expected = first;
    for &b in set.range(first..last) {
        if b != expected {
            break;
        }
        expected += 1;
    }
    expected
}

/// Maximal contiguous runs `[d_start, d_end)` of blocks in `[first, last)`
/// that are absent from `set`. Returns an empty `Vec` (zero heap allocation)
/// when every block in `[first, last)` is present.
pub(super) fn missing_runs(
    set: &BTreeSet<usize>,
    first: usize,
    last: usize,
) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    if first >= last {
        return runs;
    }
    let mut expected = first;
    for &b in set.range(first..last) {
        if b > expected {
            runs.push((expected, b));
        }
        expected = b + 1;
    }
    if expected < last {
        runs.push((expected, last));
    }
    runs
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
pub(super) fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    let _zone = luna_tracy::zone_fine!("guards: guard a range");
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards".
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut g = guards();
    let mut in_views = g.views.contains(&first);
    if !in_views && !g.protected.contains(&first) && !g.absent.contains(&first) {
        drop(g);
        if !is_view(start, end) {
            return None;
        }
        install();
        g = guards();
        in_views = g.views.contains(&first);
    } else if !HANDLER_INSTALLED.load(Ordering::Acquire) {
        // Never invoke AddVectoredExceptionHandler while holding GUARDS
        // (on_write acquires GUARDS inside RtlDispatchException).
        drop(g);
        install();
        g = guards();
        in_views = g.views.contains(&first);
    }
    if !in_views {
        g.views.extend(first..last);
    }
    Some(guard_view_locked(&mut g, first, last))
}

/// [`guard`] for memory known to be a view, with `GUARDS` already held.
pub(super) fn guard_view_locked(g: &mut Guards, first: usize, last: usize) -> Vec<usize> {
    let _zone = luna_tracy::zone_fine!("guards: guard a view");
    let mut written = Vec::new();
    // Nearly all blocks queried per frame (~150,000) are clean: extract only
    // the missing (dirty) runs in one sequential BTree leaf scan — zero heap
    // allocation when all blocks are clean, and O(dirty runs) space & work
    // instead of cloning every clean block when a few blocks are dirty.
    let dirty_runs = missing_runs(&g.clean, first, last);
    if dirty_runs.is_empty() {
        // Nothing written, mapped or new since the range was last taken.
        return written;
    }
    let mut uncommitted_until = first;
    for (d_start, d_end) in dirty_runs {
        let mut run: Option<usize> = None;
        for block in d_start..d_end {
            let mut open = true;
            if g.absent.contains(&block) {
                // Ordinary commits need no runtime mapping notification. Reuse
                // this asking's query for the following blocks in the same region.
                if block >= uncommitted_until {
                    uncommitted_until = uncommitted_end(block);
                }
                open = block >= uncommitted_until;
                if open {
                    g.absent.remove(&block);
                }
            }
            if open {
                written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
                if g.protected.contains(&block) {
                    // Written through the runtime, still read-only.
                    g.clean.insert(block);
                    // A view of its bytes mapped since ([`views_mapped`]) is
                    // guarded now (none changes if all are read-only already).
                    protect_aliases(g, block, block + 1);
                } else if !g.hot.is_empty() && still_hot(g, block) {
                    // Resting unguarded ([`hot`]): reported written above, not
                    // made read-only.
                } else {
                    run.get_or_insert(block);
                    continue;
                }
            }
            if let Some(from) = run.take() {
                protect(g, from, block);
            }
        }
        if let Some(from) = run.take() {
            protect(g, from, d_end);
        }
    }
    written
}

/// Whether `block` rests unguarded ([`hot`]) now; a rest that ended is
/// forgotten.
pub(super) fn still_hot(g: &mut Guards, block: usize) -> bool {
    match g.hot.get(&block) {
        Some(&until) if std::time::Instant::now() < until => true,
        Some(_) => {
            g.hot.remove(&block);
            false
        }
        None => false,
    }
}

/// A title write fault opened `block` ([`install`]'s handler): if it was
/// guarded less than [`hot`]'s time ago, it rests unguarded that long.
pub(super) fn faulted(g: &mut Guards, block: usize) {
    let Some(keep) = hot() else { return };
    if let Some(at) = g.guarded_at.remove(&block) {
        let now = std::time::Instant::now();
        if now.duration_since(at) < keep {
            g.hot.insert(block, now + keep);
        }
    }
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (one run: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
pub(super) fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = crate::vmcalls::timed(
            || unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) },
            |_| crate::vmcalls::Vm::Query,
        );
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours).
        if info.State == MEM_COMMIT {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// What a piece of a run to guard is, as the system tells it. In order: of
/// two that share a block, the later one here names the block.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Piece {
    /// Nothing committed there. [`protect_run`] notes it absent.
    Hole,
    /// A mapped view: ours to guard.
    View,
    /// Committed and no view: other memory's (a thread's stack, a heap).
    Other,
}

/// What a region with this state and type is to the guards.
pub(super) fn piece_of(state: u32, kind: u32) -> Piece {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED};
    if state != MEM_COMMIT {
        Piece::Hole
    } else if kind == MEM_MAPPED {
        Piece::View
    } else {
        Piece::Other
    }
}

/// Blocks `[from, to)` in runs of one kind, in order, from the system's
/// `regions` there (first byte, end, kind). Regions end on 4 KiB pages and
/// blocks are 64 KiB: a block two regions share is the kind that is later
/// in [`Piece`], so a block with any page of other memory in it is not
/// touched. Blocks no region names are holes.
pub(super) fn block_runs(
    from: usize,
    to: usize,
    regions: &[(usize, usize, Piece)],
) -> Vec<(usize, usize, Piece)> {
    let mut kinds = vec![Piece::Hole; to.saturating_sub(from)];
    for &(start, end, kind) in regions {
        let (a, b) = ((start / BLOCK).max(from), end.div_ceil(BLOCK).min(to));
        for block in a..b {
            kinds[block - from] = kinds[block - from].max(kind);
        }
    }
    let mut out: Vec<(usize, usize, Piece)> = Vec::new();
    for (i, &kind) in kinds.iter().enumerate() {
        match out.last_mut() {
            Some(last) if last.2 == kind => last.1 = from + i + 1,
            _ => out.push((from + i, from + i + 1, kind)),
        }
    }
    out
}

/// Blocks `[from, to)` in runs of one kind ([`block_runs`]): one question
/// to the system for each of its regions there. Where it gives no answer
/// the rest counts as other memory: left alone.
pub(super) fn pieces(from: usize, to: usize) -> Vec<(usize, usize, Piece)> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut regions: Vec<(usize, usize, Piece)> = Vec::new();
    let (mut at, end) = (from * BLOCK, to * BLOCK);
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = crate::vmcalls::timed(
            || unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) },
            |_| crate::vmcalls::Vm::Query,
        );
        let next = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .min(end);
        if n == 0 || next <= at {
            regions.push((at, end, Piece::Other));
            break;
        }
        regions.push((at, next, piece_of(info.State, info.Type)));
        at = next;
    }
    block_runs(from, to, &regions)
}

/// [`protect_run`] for the blocks of `[from, to)` that are a view or a
/// hole; committed memory that is no view is left as it is.
///
/// [`guard`] asks whether a range is a view once, about its first pages
/// that are there, and not at all of a range whose first block the guards
/// hold. Every block of the range is then made read-only where the call
/// succeeds, and it succeeds on a thread's stack or a heap as well. Such a
/// block is in no set of the guards', so each asking reports it written
/// and asks about it again.
pub(super) fn protect_views(g: &mut Guards, from: usize, to: usize) {
    for (a, b, kind) in pieces(from, to) {
        if kind == Piece::Other {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    "write watch: {:#x}..{:#x} is committed and no view, left unguarded (in a run to guard {:#x}..{:#x}; said 4 times)",
                    a * BLOCK,
                    b * BLOCK,
                    from * BLOCK,
                    to * BLOCK,
                );
            }
            continue;
        }
        protect_run(g, a, b);
    }
}

/// Makes blocks `[from, to)` read-only ([`protect_run`]). Under Wine the
/// system is asked first what is there ([`protect_views`]): an address the
/// title gave back can be another allocation's by the time its range is
/// guarded again (a thread's stack was seen there), and a read-only stack
/// ends the process at the thread's next push.
fn protect(g: &mut Guards, from: usize, to: usize) {
    if crate::host::on_wine() {
        protect_views(g, from, to);
    } else {
        protect_run(g, from, to);
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent.
fn protect_run(g: &mut Guards, from: usize, to: usize) {
    let _zone = luna_tracy::zone!("guards: protect blocks");
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        crate::vmcalls::timed(
            || unsafe {
                VirtualProtect(
                    (from * BLOCK) as *const _,
                    (to - from) * BLOCK,
                    PAGE_READONLY,
                    &mut old,
                )
            },
            |_| crate::vmcalls::Vm::Protect,
        ) != 0
    };
    let now = hot().map(|_| std::time::Instant::now());
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        if let Some(now) = now {
            g.guarded_at.extend((from..to).map(|b| (b, now)));
        }
    };
    if set(from, to) {
        note(g, from, to);
    } else {
        for block in from..to {
            if set(block, block + 1) {
                note(g, block, block + 1);
            } else if block < uncommitted_end(block) {
                g.absent.insert(block);
            }
        }
    }
    protect_aliases(g, from, to);
}

/// The runtime mapped a view at `[at, at + len)` of bytes that other views
/// show (`crate::titleviews::title_memory_view`): it is read-write, so a guarded
/// block at another address of the same bytes can be written through it
/// unseen. Such blocks are noted written (no protection changes: they stay
/// read-only, and their next check reports them and guards the new view).
pub(crate) fn views_mapped(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    // The guards' lock, then the views' (the order `protect_aliases`
    // takes them in). With no block noted clean there is none to note
    // written: a frame reset maps some 28,000 views, of 5 to 33 or more
    // blocks each, whose aliases are not looked up then.
    let mut g = guards();
    if g.clean.is_empty() {
        return;
    }
    let g = &mut *g;
    crate::titleviews::aliases_of_range(at, len, MANY_VIEWS, |a| {
        let block = a / BLOCK;
        if g.protected.contains(&block) && g.clean.remove(&block) {
            ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Whether every block of `[at, at + len)` is one we made read-only
/// ourselves ([`protect`]: a `VirtualProtect` to `PAGE_READONLY` that
/// succeeded, so all its pages were committed, and no guard page or other
/// protection of the title's is left on them) and that has not been
/// remapped since: [`title_memory_remapped`] takes a block off before the
/// runtime changes its mapping, under a [`title_memory_remapping`] that a
/// caller holding [`title_memory_reading_now`] over the range excludes.
/// Opening a block ([`open_into`]) takes it off before making it
/// read-write. So while the caller holds that reading, the bytes can be
/// read in place with no fault and no side effect (`crate::safecopy`).
///
/// What it assumes, as the guards do: the title changes the protection of
/// view memory only through the runtime (no protection call of the title's
/// on a guarded block: one would already break the guards).
///
/// Not if the guards' lock is held (by this thread, or another): the
/// caller reads through the kernel.
///
/// 0 if it is; else why not: 1 the guards'
/// lock is held, 2 some block is view memory the guards know but not
/// read-only by us now (open for writing, absent, an alias), 3 some block
/// is memory the guards do not keep (write-watched heaps, windows outside
/// title memory, anything else).
pub(crate) fn read_only_why(at: usize, len: usize) -> u8 {
    if len == 0 {
        return 3;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let g = match GUARDS.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return 1,
    };
    if first_missing(&g.protected, first, last) == last {
        return 0;
    }
    let known = |b: &usize| {
        g.protected.contains(b)
            || g.absent.contains(b)
            || g.views.contains(b)
            || g.alias.contains_key(b)
            || g.alias_of.contains_key(b)
    };
    if (first..last).all(|b| known(&b)) {
        2
    } else {
        3
    }
}

/// Sets one block's protection; true if it was set.
pub(super) fn set_block(block: usize, protection: u32) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    crate::vmcalls::timed(
        || unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, protection, &mut old) },
        |_| crate::vmcalls::Vm::Protect,
    ) != 0
}

/// Makes the other addresses of the guarded blocks among `[from, to)`
/// read-only too (see [`Guards::alias`]), so that a write through any of
/// them faults and marks the block written.
pub(super) fn protect_aliases(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    for block in from..to {
        if !g.protected.contains(&block) {
            continue;
        }
        let aliases = crate::titleviews::aliases_of_block(block * BLOCK);
        if aliases.len() >= MANY_VIEWS {
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        if !aliases.is_empty() && !g.alias_of.contains_key(&block) {
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for alias in aliases {
            let a = alias / BLOCK;
            // Read-only already: guarded itself, or an alias of another.
            let read_only = g.protected.contains(&a) || g.alias.contains_key(&a);
            if !read_only && !set_block(a, PAGE_READONLY) {
                continue;
            }
            g.alias.entry(a).or_default().insert(block);
            g.alias_of.entry(block).or_default().insert(a);
        }
    }
}

/// Forgets the alias links of guarded block `block`, giving write access
/// back to aliases that guard nothing else (and are not guarded blocks).
/// The number of aliases whose protection changed.
pub(super) fn release_aliases(g: &mut Guards, block: usize) -> usize {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let mut opened = 0;
    for a in g.alias_of.remove(&block).unwrap_or_default() {
        let Some(shown) = g.alias.get_mut(&a) else {
            continue;
        };
        shown.remove(&block);
        if shown.is_empty() {
            g.alias.remove(&a);
            if !g.protected.contains(&a) {
                opened += usize::from(set_block(a, PAGE_READWRITE));
            }
        }
    }
    opened
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
pub(super) fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = crate::vmcalls::timed(
        || unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) },
        |_| crate::vmcalls::Vm::Query,
    );
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}
