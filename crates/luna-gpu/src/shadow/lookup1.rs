use super::lookup2::*;
use super::nullpage::*;
use super::*;

pub(super) fn unregister_from<'a, S: 'a>(
    lock: impl FnOnce() -> std::sync::RwLockWriteGuard<'a, BTreeMap<(u64, usize), Entry<S>>>,
    resource: usize,
    start: u64,
    on_change: impl FnOnce(u64, u64),
    retire: impl FnOnce(S),
) {
    let gone = {
        let mut map = lock();
        // Another buffer or a window answers for its range from now on (told
        // under the lock).
        map.remove(&(start, resource)).and_then(|entry| {
            on_change(start, entry.end);
            entry.shadow
        })
    };
    if let Some(shadow) = gone {
        retire(shadow);
    }
}

/// The title released it; lists that still hold its copy keep it alive, and
/// any copy still stored in the table is retired outside `BUFFERS.write()`.
pub(crate) fn unregister(resource: usize, start: u64) {
    unregister_from(
        buffers_mut,
        resource,
        start,
        crate::descriptor::stage::changed,
        crate::host::retire,
    );
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    let map = buffers();
    if map.range(..=(address, usize::MAX)).rev().nth(64).is_some() {
        crate::shadow::registry::cap_hit(7);
    }
    map.range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
#[track_caller]
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    found(address, len).map(Found::shared)
}

/// Returns true if `[address, address + len.max(1))` is covered by a
/// streaming piece or a registered buffer in `BUFFERS`, without creating or
/// touching any loose 4 MiB window.
pub(crate) fn has_registered(address: u64, len: u64) -> bool {
    let Some(end) = address.checked_add(len.max(1)) else {
        return false;
    };
    if crate::pieces::holds(address, len) {
        return true;
    }
    let map = buffers();
    holding_span(&map, address, end).is_some()
}

/// [`find`], with the copy as the calling thread has it ([`Found`]): for an
/// ask that uses the copy and lets it go.
#[track_caller]
pub(crate) fn found(address: u64, len: u64) -> Option<Found> {
    let end = address.checked_add(len.max(1))?;
    // A piece's address (`crate::pieces`): its buffer's host copy object.
    if crate::pieces::holds(address, len) {
        return crate::pieces::answer(address).map(Found::Shared);
    }
    // An address of the streaming allocator's arena reaching the card with
    // no piece: answered as any title memory, and counted with its asker.
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    // The fed heap, asked about by the thread before, the table as it was
    // then: the same copy, with no lock taken.
    if let Some(copy) = kept(address, end, std::rc::Rc::clone) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Some(Found::Kept(copy));
    }
    // Not answered: the answers the table's change has ended go, with
    // their copies, whatever this ask finds.
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow_mut(|(kept, _)| {
        if kept.iter().any(|k| k.opened != opened) {
            kept.retain(|k| k.opened == opened);
        }
    });
    let out = lookup(address, len, end).map(Found::Shared);
    // Diagnostic (sampled): asks resolving to a taken buffer's copy read
    // bytes that are never refreshed from title memory. Said a few times
    // with the asker, for the level-change stall hunts.
    if let Some(Found::Shared(s)) = &out
        && s.taken
        && !std::panic::Location::caller().file().contains("copies.rs")
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                copy_start = format_args!("{:#x}", s.start),
                copy_len = s.len,
                asker = %std::panic::Location::caller(),
                "shadow: an ask resolved to a taken buffer's copy"
            );
        }
    }
    out
}
