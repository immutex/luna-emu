use super::guardops::*;
use super::guards::*;
#[cfg(feature = "diagnostics")]
use super::handler::*;
use super::spans::*;
use super::viewshort::*;
#[cfg(feature = "diagnostics")]
use luna_core::LockOrPoison as _;

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping {
    pub(super) _held: Span,
    pub(super) since: std::time::Instant,
}

impl Drop for Remapping {
    fn drop(&mut self) {
        REMAPS[2].fetch_add(
            self.since.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        CHANGING.set(CHANGING.get().saturating_sub(1));
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory `[at, at + len)`: until what it returns is dropped, no read of
/// those bytes in place is under way and none begins
/// ([`title_memory_reading`]). Taken around the whole change, the unmapping
/// and the mapping again, over all the bytes whose mapping it changes.
///
/// The caller (`luna_hle` `XMemMapPhysicalPages`) holds its mapping table
/// across this wait, so one change waiting for a reader holds up every
/// other mapping call; the time spent here shows as "ms of them waiting for
/// reads in place" in the mapping line of the frame report. The comment at
/// the call has the steps that lift it.
pub fn title_memory_remapping(at: usize, len: usize) -> Remapping {
    use std::sync::atomic::Ordering::Relaxed;
    install_gap();
    CHANGED[0].fetch_min(at, Relaxed);
    CHANGED[1].fetch_max(at.saturating_add(len), Relaxed);
    CHANGING.set(CHANGING.get() + 1);
    let started = std::time::Instant::now();
    let held = {
        let end = at.saturating_add(len);
        let mut s = spans();
        s.next += 1;
        let id = s.next;
        s.changes.push((id, at, end, false));
        while s.reads.iter().any(|r| meet(r.1, r.2, at, end))
            || s.changes.iter().any(|c| c.3 && meet(c.1, c.2, at, end))
        {
            s = spans_wait(s, crate::stall::Doing::ChangeWait, at);
        }
        if let Some(c) = s.changes.iter_mut().find(|c| c.0 == id) {
            c.3 = true;
        }
        Span(id, true)
    };
    REMAPS[0].fetch_add(1, Relaxed);
    REMAPS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Remapping {
        _held: held,
        since: std::time::Instant::now(),
    }
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] pub(super) Span);

/// For reading title memory `[at, at + len)` in place: until what it
/// returns is dropped, the runtime changes no mapping of those bytes, so
/// memory found mapped stays mapped. Not to be taken twice by one thread,
/// nor held across anything that maps title memory.
pub fn title_memory_reading(at: usize, len: usize) -> Reading {
    let end = at.saturating_add(len);
    let mut s = spans();
    while s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        s = spans_wait(s, crate::stall::Doing::ReadingWait, at);
    }
    Reading(s.read(at, end))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping of those bytes (or waits to), for a caller
/// that has another way to read and would rather not wait.
pub fn title_memory_reading_now(at: usize, len: usize) -> Option<Reading> {
    let end = at.saturating_add(len);
    let mut s = spans();
    if s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        return None;
    }
    Some(Reading(s.read(at, end)))
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::finals::remapped(at, len);
    #[cfg(feature = "diagnostics")]
    let _counted = crate::vmcalls::remapped(len);
    unguarded(at, len);
}

/// The runtime takes the view over title memory `[at, at + len)` away and
/// maps the same pages again at the same addresses, as a part of another
/// view (Windows cannot cut a mapped view or make one longer: to change a
/// page beside these the runtime takes their view away whole). What the
/// bytes show does not change, for the title or for the card: no placed
/// texture arrives or goes. Only the protection is the new view's, read-write: the
/// guards there are given up, and the views the runtime told us of are
/// forgotten until it tells them again. Called before the view goes.
pub fn title_memory_view_again(at: usize, len: usize) {
    unguarded(at, len);
}

/// [`title_memory_remapped`] and [`title_memory_view_again`]: the views
/// told of `[at, at + len)` are forgotten and its guards given up.
pub(super) fn unguarded(at: usize, len: usize) {
    // The views the runtime told us of there are no longer what it shows.
    crate::titleviews::views_gone(at, len);
    if len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let range = first..last;
    // Other bytes now, with their own protection.
    #[cfg(feature = "diagnostics")]
    if crate::writers::observing() {
        OBSERVED
            .lock_or_poison()
            .retain(|block, _| !range.contains(block));
    }
    let mut g = guards();
    // Single-block fast path (common for `XMemMapPhysicalPagesScatter`
    // single-page remaps): zero `Vec` allocations under `GUARDS`.
    if first + 1 == last {
        g.absent.remove(&first);
        g.views.remove(&first);
        if !g.hot.is_empty() {
            g.hot.remove(&first);
        }
        if !g.guarded_at.is_empty() {
            g.guarded_at.remove(&first);
        }
        if g.protected.remove(&first) {
            g.clean.remove(&first);
            let _opened = release_aliases(&mut g, first);
            #[cfg(feature = "diagnostics")]
            crate::vmcalls::aliases_released(_opened);
        }
        if !g.alias.is_empty()
            && let Some(shown) = g.alias.remove(&first)
        {
            for block in shown {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&first);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
        return;
    }
    if !g.absent.is_empty() {
        let absent: Vec<usize> = g.absent.range(range.clone()).copied().collect();
        for block in absent {
            g.absent.remove(&block);
        }
    }
    if !g.views.is_empty() {
        let views: Vec<usize> = g.views.range(range.clone()).copied().collect();
        for block in views {
            g.views.remove(&block);
        }
    }
    if !g.hot.is_empty() || !g.guarded_at.is_empty() {
        let gone: Vec<usize> = g.hot.range(range.clone()).map(|(&b, _)| b).collect();
        for block in gone {
            g.hot.remove(&block);
        }
        let gone: Vec<usize> = g.guarded_at.range(range.clone()).map(|(&b, _)| b).collect();
        for block in gone {
            g.guarded_at.remove(&block);
        }
    }
    if !g.protected.is_empty() {
        let blocks: Vec<usize> = g.protected.range(range.clone()).copied().collect();
        for block in blocks {
            g.protected.remove(&block);
            g.clean.remove(&block);
            // Its aliases elsewhere still show the old pages, read-only by us.
            let _opened = release_aliases(&mut g, block);
            #[cfg(feature = "diagnostics")]
            crate::vmcalls::aliases_released(_opened);
        }
    }
    // Aliases mapped anew here are read-write and show other bytes now.
    if !g.alias.is_empty() {
        let aliases: Vec<usize> = g.alias.range(range).map(|(&a, _)| a).collect();
        for a in aliases {
            for block in g.alias.remove(&a).unwrap_or_default() {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&a);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
    }
}
