use super::carried::*;
use super::consts::*;
use super::counts::*;
use super::got::*;
use super::heap::*;
use super::kept::*;
use super::live::*;
use super::mine::*;
use super::order::*;
use super::ranged::*;
use super::shared::*;
use super::staged::*;
use super::table::*;
use super::taken::*;
use super::*;

/// The frame number a use is noted at.
pub(super) fn now() -> u64 {
    crate::frame::current() + 1
}

/// A use at frame `now` noted in `used`: written only if it is another
/// frame's, so a view's word is written once a frame, not at every use.
pub(super) fn touch(used: &AtomicU64, now: u64) {
    if used.load(Relaxed) != now {
        used.store(now, Relaxed);
    }
}

/// Whether kept view `k` is the one an entry whose key is `key` answers
/// with for records of `generation` (`words`: of an entry of
/// [`PLACED_TABLE`], the record's words, whose view it must be).
pub(super) fn kept_answers(k: &Kept, key: u64, generation: u32, words: Option<u64>) -> bool {
    answers(key, generation)
        && k.staged.index == key as u32
        && match words {
            Some(words) => k.key == words,
            None => (k.key >> 32) as u32 == generation,
        }
}

/// The kept view entry `e` answers with, its key being `key`, as
/// [`kept_answers`]: read from the entry's place for it ([`Entry::view`])
/// with no lock. For a live list's look ([`take`], [`find`]): a view whose
/// place it read is let go only after it ends.
pub(super) fn kept_answering(
    e: &Entry,
    key: u64,
    generation: u32,
    words: Option<u64>,
) -> Option<*const Kept> {
    if !answers(key, generation) {
        return None;
    }
    let kept = e.view.load(Acquire).cast_const();
    (!kept.is_null() && kept_answers(live_ref(kept), key, generation, words)).then_some(kept)
}

/// Puts `kept`, made under entry `e`'s lock (`held`), in the entry under
/// key `new`: its place first, then the key, so a bind that reads the key
/// finds the place. The view it replaces, if any: it answers no more once
/// this returns, and the caller retires it ([`retire`]).
pub(super) fn put_kept(
    e: &Entry,
    held: &mut Option<Arc<Kept>>,
    kept: &Arc<Kept>,
    new: u64,
    now: u64,
) -> Option<Arc<Kept>> {
    let old = held.replace(kept.clone());
    e.view.store(Arc::as_ptr(kept).cast_mut(), Release);
    e.used.store(now, Relaxed);
    let was = e.key.swap(new, AcqRel);
    if was != 0 && was != new {
        moved_now();
    }
    old
}

/// The kept view of table entry `i` at `generation`, found or made now.
pub(super) fn take_kept(i: u32, generation: u32) -> Got {
    let now = now();
    let Some(e) = entry(i) else {
        // Past the table: made at a single slot of the list's.
        return match view_at(i, generation) {
            Some(view) if is_other(&view) => Got::Other(view),
            Some(view) => {
                count(N::Direct);
                Got::Direct(view)
            }
            None => Got::Gone,
        };
    };
    if let Some(kept) = kept_answering(e, e.key.load(Acquire), generation, None) {
        touch(&e.used, now);
        return Got::Staged(Taken {
            shows: Shows::Kept(kept),
            found: Found::Table,
            made: false,
        });
    }
    // Made here, under the entry's lock (once, whoever asks meanwhile).
    let mut held = e.kept.lock_or_poison();
    let key = e.key.load(Acquire);
    if let Some(kept) = held
        .as_ref()
        .filter(|k| kept_answers(k, key, generation, None))
    {
        touch(&e.used, now);
        return Got::Staged(Taken::kept(kept, Found::Table, false));
    }
    let Some(view) = view_at(i, generation) else {
        count(N::Gone);
        return Got::Gone;
    };
    if is_other(&view) {
        return Got::Other(view);
    }
    let kept = match make_kept(view, u64::from(generation) << 32 | u64::from(i)) {
        Ok(kept) => kept,
        Err(got) => return got,
    };
    let mut flags = 0;
    if super::super::host::is_texture_view(&kept.view) {
        flags |= TEXTURE;
    }
    let new = u64::from(generation | flags) << 32 | u64::from(kept.staged.index);
    let old = {
        let mut ranged = RANGED.lock_or_poison();
        let ranged = ranged.get_or_insert_with(Ranged::default);
        // A change told while it was made (after the stamp) that meets it:
        // this bind uses it, no other finds it, and it ends now, counted as
        // moved ([`MOVED`]: the list that takes its word is taken again at
        // its next bind). (A change told after this look finds it in
        // `ranged` and clears the key.)
        if kept
            .range
            .is_some_and(|range| SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, range))
        {
            moved_now();
            count(N::MetWhileMade);
            retire(Ended::Kept(kept.clone()));
            return Got::Staged(Taken::kept(&kept, Found::Table, true));
        }
        match kept.range {
            Some((start, end)) => ranged.insert(i, generation, start, end),
            None => ranged.remove(i),
        };
        put_kept(e, &mut held, &kept, new, now)
    };
    drop(held);
    if let Some(old) = old {
        retire(Ended::Kept(old));
    }
    // Its resource released while it was made (`forgot` found its key
    // not yet there): forgotten here.
    if view_at(i, generation).is_none() && e.key.compare_exchange(new, 0, AcqRel, Relaxed).is_ok() {
        moved_now();
    }
    Got::Staged(Taken::kept(&kept, Found::Table, true))
}

/// The staged view of placed record `r`, which carries no slot of a view of
/// per-frame memory: the kept view of the entry it carries
/// ([`PLACED_TABLE`]), found, or with `make` made now, as [`take_kept`]
/// does a table entry's; by the record's words ([`take_placed`]) if it
/// carries no entry or one that ended.
pub(super) fn take_entry(r: &Record, make: bool) -> Got {
    let Some((i, generation)) = carried_entry(r) else {
        return take_placed(r.i, r.generation, make);
    };
    let Some(e) = PLACED_TABLE.made(i) else {
        return take_placed(r.i, r.generation, make);
    };
    let words = u64::from(r.generation) << 32 | u64::from(r.i);
    let now = now();
    if let Some(kept) = kept_answering(e, e.key.load(Acquire), generation, Some(words)) {
        touch(&e.used, now);
        return Got::Staged(Taken {
            shows: Shows::Kept(kept),
            found: Found::Table,
            made: false,
        });
    }
    // Made here, under the entry's lock (once, whoever asks meanwhile).
    let mut held = e.kept.lock_or_poison();
    let key = e.key.load(Acquire);
    if let Some(kept) = held
        .as_ref()
        .filter(|k| kept_answers(k, key, generation, Some(words)))
    {
        touch(&e.used, now);
        return Got::Staged(Taken::kept(kept, Found::Table, false));
    }
    // The entry ended since the record was written ([`left`]): the record
    // names its view by its words.
    if e.generation.load(Acquire) != generation {
        drop(held);
        count(N::NamedGone);
        return take_placed(r.i, r.generation, make);
    }
    if !make {
        return Got::Gone;
    }
    let Some(view) = view_at(r.i, r.generation) else {
        count(N::Gone);
        return Got::Gone;
    };
    let kept = match make_kept(view, words) {
        Ok(kept) => kept,
        Err(got) => return got,
    };
    let mut flags = 0;
    if super::super::host::is_texture_view(&kept.view) {
        flags |= TEXTURE;
    }
    let new = u64::from(generation | flags) << 32 | u64::from(kept.staged.index);
    let old = {
        let mut ranged = RANGED_ENTRIES.lock_or_poison();
        let ranged = ranged.get_or_insert_with(Ranged::default);
        // A change told while it was made (after the stamp) that meets it:
        // this bind uses it, no other finds it, and it ends now, counted as
        // moved ([`MOVED`]: the list that takes its word is taken again at
        // its next bind). (A change told after this look finds it in
        // `ranged` and clears the key.)
        if kept
            .range
            .is_some_and(|range| SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, range))
        {
            moved_now();
            count(N::MetWhileMade);
            retire(Ended::Kept(kept.clone()));
            return Got::Staged(Taken::kept(&kept, Found::Table, true));
        }
        match kept.range {
            Some((start, end)) => ranged.insert(i, generation, start, end),
            None => ranged.remove(i),
        };
        put_kept(e, &mut held, &kept, new, now)
    };
    drop(held);
    if let Some(old) = old {
        retire(Ended::Kept(old));
    }
    // The entry ended while its view was made ([`left`] found its key not
    // yet there): forgotten here.
    if e.generation.load(Acquire) != generation
        && e.key.compare_exchange(new, 0, AcqRel, Relaxed).is_ok()
    {
        moved_now();
    }
    Got::Staged(Taken::kept(&kept, Found::Table, true))
}

/// Whether `view` is one the list makes itself ([`Got::Other`]).
pub(super) fn is_other(view: &View) -> bool {
    matches!(
        view,
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_)
    )
}

/// The staged view of placed record `i`, `generation` that carries no slot
/// (or one its set has no more): of per-frame memory, the binding thread's
/// own view in its set, else a kept view of placed memory; found, or with
/// `make` made now.
pub(super) fn take_placed(i: u32, generation: u32, make: bool) -> Got {
    let key = u64::from(generation) << 32 | u64::from(i);
    let framed = with_mine(|m| {
        m.begin();
        let address = super::super::placed_address(i, generation)?;
        if !within(&m.heap, address, address + 1) {
            return None;
        }
        let heap = heap()?;
        if let Some(f) = m.fallback.get(&key)
            && heap.owner[f.slot as usize].load(Acquire) == m.set.serial
        {
            count(N::FallbackFound);
            return Some(Got::Staged(Taken::framed(
                Arc::as_ptr(f),
                Found::Fallback,
                false,
            )));
        }
        if !make {
            return Some(Got::Gone);
        }
        // Made again in another slot if a change met it (the old one stays
        // its set's until the set goes).
        let view = view_at(i, generation)?;
        let range = range(&view).filter(|r| within(&m.heap, r.0, r.1))?;
        if !matches!(&view, View::Placed(_, resource, _) if resource[0] == BUFFER) {
            return None;
        }
        Some(match m.frame(heap, view, range) {
            Ok((framed, _)) => {
                count(N::FallbackMade);
                let taken = Taken::framed(Arc::as_ptr(&framed), Found::Fallback, true);
                m.fallback.insert(key, framed);
                Got::Staged(taken)
            }
            Err(got) => got,
        })
    });
    if let Some(got) = framed {
        return got;
    }
    // (A placed texture, or a view that runs past the heap: kept across
    // frames, by address.)
    let now = now();
    let mut shared = shard(key).lock_or_poison();
    let shared = shared.get_or_insert_with(Map::default);
    if let Some(got) = lookup_shared(shared, key, now) {
        return got;
    }
    if !make {
        return Got::Gone;
    }
    let Some(view) = view_at(i, generation) else {
        count(N::Gone);
        return Got::Gone;
    };
    match make_kept(view, key) {
        Ok(kept) => cache_shared_kept(shared, kept, key, now),
        Err(got) => got,
    }
}

pub(super) fn lookup_shared(shared: &mut Map<Arc<Kept>>, key: u64, now: u64) -> Option<Got> {
    if let Some(found) = shared.get(&key) {
        // (A change that met its range said so on it, [`changed`].)
        if !found.met.load(Acquire) {
            touch(&found.used, now);
            return Some(Got::Staged(Taken::kept(found, Found::Fallback, false)));
        }
        // Out of its map and its index, it ends.
        let stale = shared.remove(&key);
        let ranged = unranged(key);
        if let Some(stale) = stale {
            retire(Ended::Kept(stale));
        }
        drop(ranged);
        count(N::Stale);
    }
    None
}

pub(super) fn cache_shared_kept(
    shared: &mut Map<Arc<Kept>>,
    kept: Arc<Kept>,
    key: u64,
    now: u64,
) -> Got {
    if let Some((start, end)) = kept.range {
        let mut ranged = RANGED_PLACED.lock_or_poison();
        // A change told while it was made (after the stamp) that
        // meets it: this bind uses it, no other finds it, and it
        // ends now, counted as moved ([`MOVED`]: the list that takes
        // its word is taken again at its next bind). (A change told
        // after this look finds it in `ranged` and says so on it.)
        if SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, (start, end)) {
            moved_now();
            count(N::MetWhileMade);
            retire(Ended::Kept(kept.clone()));
            return Got::Staged(Taken::kept(&kept, Found::Fallback, true));
        }
        // (One left in the index under the record's words is in no
        // map: no look finds it.)
        let was = ranged
            .get_or_insert_with(Ranged::default)
            .insert(key, kept.clone(), start, end);
        drop(ranged);
        if let Some(was) = was {
            retire(Ended::Kept(was));
        }
    }
    kept.used.store(now, Relaxed);
    // (None is there: the map was found without one, under its lock.)
    if let Some(was) = shared.insert(key, kept.clone()) {
        retire(Ended::Kept(was));
    }
    Got::Staged(Taken::kept(&kept, Found::Fallback, true))
}

/// Makes `view`'s host view in a staging slot, as a kept view of record
/// words `key`; what the list's entry is instead if it cannot.
#[allow(clippy::result_large_err)]
pub(super) fn make_kept(view: View, key: u64) -> Result<Arc<Kept>, Got> {
    let Some(heap) = heap() else {
        count(N::Direct);
        return Err(Got::Direct(view));
    };
    let Some(slot) = with_mine(|m| m.slot(heap)) else {
        count(N::Direct);
        return Err(Got::Direct(view));
    };
    let at = cpu(heap, slot);
    // Before the making: a change it does not see comes after.
    let stamp = SEQ.load(SeqCst);
    let null = of_nothing(&view);
    #[cfg(feature = "diagnostics")]
    {
        crate::nullviews::clear();
        crate::nullviews::path(crate::nullviews::PATH_LIST);
    }
    // With the bytes its raw view begins early by, for the slot's entry in
    // the heap's table of shifts.
    let resource = match super::super::host::make(&view, at) {
        Some((resource, shift)) => {
            super::super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, shift);
            super::super::host::write_view_addr(
                heap.view_addrs.as_deref(),
                heap.base + slot,
                super::super::host::view_title_address(&view),
            );
            #[cfg(feature = "diagnostics")]
            if let Some(resource) = &resource {
                crate::host::shown_after_let_go(resource, heap.base + slot, "a staged view");
            }
            resource
        }
        // The title's own null view: the host's null view of its kind,
        // staged like any other.
        None if null => {
            super::super::host::null_for(&view, at);
            super::super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, 0);
            super::super::host::write_view_addr(
                heap.view_addrs.as_deref(),
                heap.base + slot,
                super::super::host::view_title_address(&view),
            );
            None
        }
        None => {
            with_mine(|m| m.slots.push(slot));
            count(N::Refused + refused_kind(&view));
            return Err(Got::Refused(view));
        }
    };
    let range = range(&view);
    let placed = matches!(view, View::Placed(..));
    let buffer = is_buffer_kept(&view, range);
    if null {
        count(N::Nulls);
    } else {
        count(N::Made + usize::from(placed) * 2 + usize::from(!buffer));
    }
    #[cfg(feature = "diagnostics")]
    if let Some(range) = range
        && placed
        && buffer
        && !null
    {
        let class = with_mine(|m| memory_class(&m.heap, range));
        count(N::PlacedClass + class);
    }
    // The bind path's finds (`drawstat::FINDS`): a buffer view's making
    // finds its copy, and resolving it below again.
    #[cfg(feature = "diagnostics")]
    if buffer {
        use super::super::host::drawstat;
        drawstat::add(drawstat::FINDS + drawstat::FIND_KINDS - 1, 1);
    }
    // The copy the view reads, as `readable` would resolve it now (after
    // `stamp`: a change it does not see comes after), if the memory it was
    // found by lies in `range`, whose changes make the view again (not so
    // for a view that begins past its buffer's end, found by its own
    // range).
    let resolved = match range {
        Some((start, end)) if buffer => super::super::host::buffer_copy_by(&view)
            .filter(|(_, (at, len))| *at >= start && at.saturating_add((*len).max(1)) <= end)
            .map(|((copy, at, len), _)| (copy.shared(), at, len)),
        _ => None,
    };
    // Of a texture view, what a use of it finds it to be, as `readable`
    // would find it now (after `stamp`, and after its host view made its
    // host copy): kept if it holds no host resource but the one the view's
    // own holds.
    let shows = resource.as_ref().map(windows::core::Interface::as_raw);
    let texture = if buffer || null {
        None
    } else {
        super::super::host::texture_use(&view)
    };
    let texture = texture.filter(|t| {
        t.side.twin.is_none()
            && t.side
                .copy
                .as_ref()
                .is_none_or(|c| Some(windows::core::Interface::as_raw(&c.texture)) == shows)
    });
    let staged = Staged {
        slot,
        index: heap.base + slot,
        resource,
        #[cfg(feature = "diagnostics")]
        why: crate::nullviews::last(),
    };
    Ok(Arc::new(Kept {
        staged,
        view,
        key,
        range,
        stamp,
        met: AtomicBool::new(false),
        resolved,
        texture,
        used: AtomicU64::new(0),
    }))
}
