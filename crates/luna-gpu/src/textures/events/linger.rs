#[cfg(feature = "diagnostics")]
use super::check::*;
use super::drawn::*;
use super::held::*;
use super::hosted::*;
use super::queue::*;
use super::registry::*;
use super::reporting::*;
use super::shapes::*;
use super::*;

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain ahead of submission `number`, `Host::texture_drain`). The
/// console's slot goes on naming that memory until the title writes the
/// slot again, and a list that picks the slot by index reads the old
/// texture till then. So the host slot keeps the texture (the layer's own
/// copy): until it is made from a record ([`hold`] takes the released
/// texture for what the slot shows, and a record of the same texture is
/// held on it until its copy runs before every reader), or else until
/// submission `number` and every one before it have finished and
/// [`LINGER_FRAMES`] frames have gone by ([`lingered`]).
/// Batches [`linger`] for a whole drain's released slots under one `LINGER`
/// lock hold instead of locking once per slot.
pub(crate) fn linger_many(unbind: Vec<(u64, Arc<Hosted>)>, number: u64) {
    if unbind.is_empty() {
        return;
    }
    let count = unbind.len() as u64;
    let frame = crate::frame::current();
    add(LINGER_BEGUN, count);
    {
        let mut all = LINGER.lock_or_poison();
        all.reserve(unbind.len());
        for (handle, hosted) in unbind {
            all.push((number, frame, handle, hosted));
        }
    }
    LINGERING.fetch_add(count, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slot_returning`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let frame = crate::frame::current();
    let holding = (HOLDING.load(Relaxed) > 0).then(held);
    let mut over = Vec::new();
    {
        let mut all = LINGER.lock_or_poison();
        // A freed slot held on it stays until its hold ends ([`freed_held`]).
        let freed_holding = (FREED_COUNT.load(Relaxed) > 0).then(freed);
        let freed_held = |handle: &u64| {
            freed_holding
                .as_ref()
                .is_some_and(|f| f.contains_key(handle))
        };
        let mut i = 0;
        while i < all.len() {
            let (number, since, handle, _) = &all[i];
            if *number <= finished
                && since + LINGER_FRAMES <= frame
                && !holding.as_ref().is_some_and(|h| h.contains_key(handle))
                && !freed_held(handle)
            {
                let (_, _, handle, hosted) = all.swap_remove(i);
                over.push((handle, hosted));
            } else {
                i += 1;
            }
        }
    }
    drop(holding);
    if over.is_empty() {
        return over;
    }
    LINGERING.fetch_sub(over.len() as u64, Relaxed);
    with_registry(|r| {
        over.retain(|(handle, hosted)| {
            if r.lingering
                .get(handle)
                .is_some_and(|s| Arc::ptr_eq(&s.hosted, hosted))
            {
                r.lingering.remove(handle);
            }
            // One made again since shows what the registry records for it:
            // another texture, or this one again (a slot freed and given to
            // another view of a texture still loaded, [`slot_freed`]).
            !r.by_handle.contains_key(handle)
        });
    });
    over
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot. Lock order: the registry's, then [`HELD`]'s, then [`FREED`]'s.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle)
            && !(HOLDING.load(Relaxed) > 0 && held().contains_key(&handle))
            && !(FREED_COUNT.load(Relaxed) > 0 && freed().contains_key(&handle))
    })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    take_held(handle, GAVE_UP_REVERTED);
}

/// After the drain made the due slots at `handles` again: ones still
/// due were not made (no shader-visible heap has the handle: every
/// other making ends the hold), and their holds are given up, under one
/// `HELD` lock for the batch.
pub(crate) fn tried_many(handles: &[u64]) {
    let mut removed = Vec::new();
    {
        let mut held = held();
        for &handle in handles {
            if held.get(&handle).is_some_and(|h| h.due)
                && let Some(h) = held.remove(&handle)
            {
                removed.push(h);
            }
        }
    }
    if !removed.is_empty() {
        HOLDING.fetch_sub(removed.len() as u64, Relaxed);
        for h in removed {
            h.given_up(GAVE_UP_NOT_MADE);
        }
    }
}

/// Diagnostics: the drain's makings of due slots took `us`.
pub(crate) fn flips_took(_us: u64) {
    add(FLIP_US, _us);
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64, RELEASES);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes the lock of the
/// staged views' entries, then two locks of its own, and calls nothing
/// else.
pub fn unmapped(at: usize, len: usize) {
    let _ = release(at as u64, len as u64, UNMAPS);
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    let began = crate::host::started();
    let frame = crate::frame::current();
    let showed = with_registry(|r| {
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|s| s.hosted.clone());
        let shows = r.by_handle.get(&handle).map(|s| s.hosted.clone());
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        // Under the registry's lock: a making judges the slot under it too.
        let mut freed = freed();
        match freed.entry(handle) {
            std::collections::btree_map::Entry::Occupied(_) => {
                // Freed again while held back from the pool: the title freed
                // it twice (must be 0).
                add(FREED_RENEWED, 1);
            }
            std::collections::btree_map::Entry::Vacant(e) => {
                if let Some(hosted) = &showed {
                    e.insert(Freed {
                        began,
                        frame,
                        showed: hosted.clone(),
                    });
                    FREED_COUNT.fetch_add(1, Relaxed);
                    add(FREED_BEGUN, 1);
                }
            }
        }
        showed.is_some()
    });
    if showed {
        add(FREED_SHOWING, 1);
    }
    if take_held(handle, GAVE_UP_OTHER_VIEW) {
        add(FREED_HELD, 1);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
pub(crate) fn slot_returning(handle: u64) {
    if FREED_COUNT.load(Relaxed) == 0 {
        return;
    }
    let Some(f) = freed().remove(&handle) else {
        return;
    };
    FREED_COUNT.fetch_sub(1, Relaxed);
    add(FREED_ENDED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let subs = crate::host::started().saturating_sub(f.began);
        let frames = crate::frame::current().saturating_sub(f.frame);
        add(FREED_SUBMISSIONS, subs);
        add(FREED_FRAMES, frames);
        FREED_MOST[0].fetch_max(subs, Relaxed);
        FREED_MOST[1].fetch_max(frames, Relaxed);
    }
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]).
pub(super) struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// The texture the slot shows, kept alive while it does.
    #[allow(dead_code)]
    pub(super) showed: Arc<Hosted>,
}

/// By title slot. Lock order: the registry's lock, and [`HELD`]'s and
/// [`LINGER`]'s, before this one; none of the layer's is taken under it.
pub(super) static FREED: Mutex<BTreeMap<u64, Freed>> = Mutex::new(BTreeMap::new());
/// How many [`FREED`] has: with none, a making does not take its lock.
pub(super) static FREED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
pub(super) static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn freed() -> std::sync::MutexGuard<'static, BTreeMap<u64, Freed>> {
    FREED.lock_or_poison()
}

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    if FREED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let mut all = freed();
    if !all.contains_key(&handle) {
        return false;
    }
    if view.is_some() {
        all.remove(&handle);
        FREED_COUNT.fetch_sub(1, Relaxed);
        add(FREED_WRITTEN, 1);
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// A live streamed mip handle whose first texture is still being filled.
pub(crate) fn handle_created(handle: u64) {
    with_registry(|r| {
        r.mip_creations.insert(handle);
    });
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handle_sent`]) and then the slots that show the
/// handle again ([`mip_slots_to_remake`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over. An unsent first
/// streamed texture also waits. Its creation views stay null until the
/// drain submits its copies. A first loaded texture keeps its existing
/// path through the registry.
pub(crate) fn handle_shows(
    handle: u64,
    key: [u32; 14],
    first: u32,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = with_registry(|r| {
        let waits = hosted.sent.load(Relaxed) == 0
            && (r.entries.contains_key(&handle) || r.mip_creations.contains(&handle));
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            return false;
        }
        if let Some(old) = r.entries.insert(handle, entry) {
            old.hosted.leave();
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            add(HANDLE_PASSED, passed.len() as u64);
            for e in passed {
                e.hosted.leave();
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// A drain sent `hosted`'s copies ahead of its submission's lists
/// (`Host::mips_send`, after [`Hosted::set_sent`] and before it makes the
/// slots showing `handle` again): if it waits behind the handle's entry
/// ([`handle_shows`]), it is the entry from now on, and those that waited
/// before it, exchanged earlier and never shown, are passed over. One
/// that waits behind it stays, for the drain that sends it.
/// Batches `handle_sent` across all `shows` of a `mips_send` drain under one
/// `with_registry` lock hold instead of locking once per handle, firing `told`
/// notifications after dropping the registry lock.
pub(crate) fn handles_sent(shows: &[(u64, Arc<Hosted>)]) {
    if shows.is_empty() {
        return;
    }
    let mut made_handles = Vec::new();
    with_registry(|r| {
        for (handle, hosted) in shows {
            let Some(waiting) = r.waiting.get_mut(handle) else {
                continue;
            };
            let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else {
                continue;
            };
            let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
            if waiting.is_empty() {
                r.waiting.remove(handle);
            }
            let Some(entry) = ahead.pop() else {
                continue;
            };
            add(HANDLE_PASSED, ahead.len() as u64);
            for e in ahead {
                e.hosted.leave();
            }
            // A release takes the waiting entries too. With no entry, this
            // matching waiting texture is the handle's first publication.
            if let Some(old) = r.entries.insert(*handle, entry) {
                old.hosted.leave();
            }
            add(HANDLE_SENT, 1);
            made_handles.push(*handle);
        }
    });
    for handle in made_handles {
        told(handle);
    }
}

/// A loaded handle's detile failed (`crate::mips` publication): the entry
/// its texture made — and any waiting behind it — leaves the registry, the
/// slots showing it keep it as a released texture ([`linger`], made null at
/// the drain), and staged views of it are told. Only where the entry (or a
/// waiting one) is still this very `hosted`: another texture at the handle
/// by now is not the failed one's to take out.
pub(crate) fn handle_failed(handle: u64, hosted: &Arc<Hosted>) {
    with_registry(|r| {
        let its_entry = r
            .entries
            .get(&handle)
            .is_some_and(|e| Arc::ptr_eq(&e.hosted, hosted));
        let its_waiting = r
            .waiting
            .get(&handle)
            .is_some_and(|v| v.iter().any(|e| Arc::ptr_eq(&e.hosted, hosted)));
        if !its_entry && !its_waiting {
            return;
        }
        if its_entry {
            r.remove_entry(handle);
        } else {
            let mut empty = false;
            let mut gone = Vec::new();
            if let Some(waiting) = r.waiting.get_mut(&handle) {
                waiting.retain(|e| {
                    let its = Arc::ptr_eq(&e.hosted, hosted);
                    if its {
                        gone.push(e.hosted.clone());
                    }
                    !its
                });
                empty = waiting.is_empty();
            }
            for h in gone {
                h.leave();
            }
            if empty {
                r.waiting.remove(&handle);
            }
        }
        told(handle);
        let mut unbind = Vec::new();
        if let Some(slots) = r.by_address.remove(&handle) {
            for (slot, shown_hosted) in slots {
                if let Some(shown) = r.by_handle.remove(&slot) {
                    r.lingering.insert(slot, shown);
                }
                unbind.push((slot, shown_hosted));
            }
        }
        with_queue(|q| q.unbind.extend(unbind));
    });
}

/// Collects every distinct title slot showing a texture at any of
/// `addresses`, preserving first-seen order without repeating duplicate
/// addresses or slots.
fn collect_slots_showing<T>(
    addresses: &[u64],
    by_address: &std::collections::BTreeMap<u64, Vec<(u64, T)>>,
) -> Vec<u64> {
    let mut seen_addrs = crate::host::FastSet::default();
    let mut seen_slots = crate::host::FastSet::default();
    let mut out = Vec::new();
    for &address in addresses {
        if !seen_addrs.insert(address) {
            continue;
        }
        if let Some(entries) = by_address.get(&address) {
            for &(slot, _) in entries {
                if seen_slots.insert(slot) {
                    out.push(slot);
                }
            }
        }
    }
    out
}

/// Title slots showing any of `handles` (as [`collect_slots_showing`]) and
/// the creation views that first get a texture of one of them at this
/// drain, under one registry lock. Creation views use the current record's
/// mirror path in case the title has rewritten the slot since the null
/// mirror.
pub(crate) fn mip_slots_to_remake(handles: &[u64]) -> (Vec<u64>, BTreeSet<u64>) {
    if handles.is_empty() {
        return (Vec::new(), BTreeSet::new());
    }
    with_registry(|r| {
        let shown = collect_slots_showing(handles, &r.by_address);
        let mut created = BTreeSet::new();
        for &handle in handles {
            created.append(&mut r.take_creation_slots(handle));
        }
        (shown, created)
    })
}

/// The title slots whose host slot shows a texture of the entry at
/// `address` (`LARP_FILLED_LEVELS`, `filled_read`).
pub(super) fn slots_showing(address: u64) -> Vec<u64> {
    with_registry(|r| {
        r.by_address
            .get(&address)
            .map(|v| v.iter().map(|(h, _)| *h).collect())
            .unwrap_or_default()
    })
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them, and the staging arena
/// index (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(ID3D12Resource, u64, *mut u8, Option<usize>)> {
    #[cfg(test)]
    if FAIL_NEXT_UPLOAD.with(std::cell::Cell::take) {
        return None;
    }
    upload_then(len, |_| true, |_, cut| cut)
}

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_UPLOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn fail_next_upload_for_test(complete_read: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FAIL_NEXT_UPLOAD.with(std::cell::Cell::take);
        }
    }

    assert!(!FAIL_NEXT_UPLOAD.with(|fail| fail.replace(true)));
    let _reset = Reset;
    complete_read();
    assert!(
        !FAIL_NEXT_UPLOAD.with(std::cell::Cell::get),
        "read did not attempt an upload"
    );
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
pub(super) fn release(start: u64, len: u64, why: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(why, 1);
    let end = start.saturating_add(len);
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    with_registry(|r| {
        if why == HANDLE_RELEASES {
            r.take_creation_slots(start);
            r.remove_waiting(start);
        }
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        for a in &gone {
            r.remove_entry(*a);
            told(*a);
        }
        add(REMOVED, gone.len() as u64);
        if r.entries
            .range(..start)
            .next_back()
            .is_some_and(|(a, e)| e.shape.meets(*a, start, end))
        {
            add(OVERLAP_LEFT, 1);
        }
        let addresses: Vec<u64> = r.by_address.range(start..end).map(|(a, _)| *a).collect();
        let mut unbind = Vec::new();
        for a in addresses {
            for (handle, hosted) in r.by_address.remove(&a).unwrap_or_default() {
                if let Some(shown) = r.by_handle.remove(&handle) {
                    r.lingering.insert(handle, shown);
                }
                unbind.push((handle, hosted));
            }
        }
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            let mut freed = 0;
            for p in q
                .uploads
                .iter()
                .filter(|p| (start..end).contains(&p.late.address))
            {
                let mut state = p.late.state();
                match std::mem::replace(&mut *state, Bytes::Dropped) {
                    Bytes::Dropped => continue,
                    Bytes::Read(read, bytes) => {
                        if let Some((_, _, arena)) = read {
                            q.staging.taken(arena, 0);
                        }
                        freed += bytes;
                    }
                    Bytes::Waiting | Bytes::Reading => {}
                }
                drop(state);
                p.late.settled.notify_all();
                add(DROPPED, 1);
            }
            q.bytes = q.bytes.saturating_sub(freed);
            q.unbind.extend(unbind);
        });
        gone.len() as u64
    })
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        with_registry(|r| {
            let hit = r.meeting(start, end);
            if hit.is_empty() {
                return;
            }
            with_queue(|q| {
                for a in hit {
                    let Some(e) = r.entries.get(&a) else { continue };
                    add(OWN_WRITES, 1);
                    // Followed until the entry has a later event or leaves.
                    #[cfg(feature = "diagnostics")]
                    follow(
                        OWN_WRITE,
                        (a, e.serial),
                        None,
                        crate::frame::current(),
                        format!("write {start:#x}+{:#x}", end - start),
                    );
                    e.hosted.queued.fetch_add(1, Relaxed);
                    // (Read at the drain, after the write.)
                    q.uploads.push(Pending {
                        late: Late::new(e.hosted.clone(), e.shape.clone(), a),
                        frame: crate::frame::current(),
                    });
                }
            });
        });
    }
}

#[cfg(test)]
mod collect_slots_showing_tests {
    use std::collections::BTreeMap;

    use super::collect_slots_showing;

    #[test]
    fn collects_distinct_slots_across_addresses_and_skips_duplicates() {
        let mut by_address: BTreeMap<u64, Vec<(u64, ())>> = BTreeMap::new();
        by_address.insert(0x1000, vec![(11, ()), (12, ())]);
        by_address.insert(0x2000, vec![(12, ()), (13, ())]);
        by_address.insert(0x3000, vec![(14, ())]);

        // Duplicate address 0x1000 and shared slot 12 are each emitted once,
        // preserving first-seen order; missing address 0x9999 is ignored.
        let slots = collect_slots_showing(&[0x1000, 0x9999, 0x2000, 0x1000], &by_address);
        assert_eq!(slots, vec![11, 12, 13]);
        assert!(collect_slots_showing(&[], &by_address).is_empty());
    }

    #[test]
    fn empty_batches_for_linger_many_and_handles_sent_are_no_ops() {
        let before = super::LINGERING.load(super::Relaxed);
        super::linger_many(Vec::new(), 1);
        super::handles_sent(&[]);
        assert_eq!(super::LINGERING.load(super::Relaxed), before);
    }
}
