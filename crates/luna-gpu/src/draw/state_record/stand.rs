use super::*;

/// Whether `LARP_SHARED_TABLES` (`LUNA_SHARED_TABLES`) opts in: `1`, `on`
/// or `true`; anything else (unset included) is off. Experimental, off by
/// default until an A/B shows a gain with no visual corruption, then
/// promoted to default-on or removed (docs/environment-variables.md).
#[inline]
fn opt_shared_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = shared_tables_opt_in(luna_core::config::env_var("SHARED_TABLES").as_deref());
        tracing::info!(
            on,
            "perf: inter-list shared persistent table cache (LARP_SHARED_TABLES)"
        );
        on
    })
}

fn shared_tables_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// Immutable snapshot of a persistent descriptor table (`Described::Persistent`)
/// shared across command lists and recording threads (`LARP_SHARED_TABLES`,
/// upstream #5402).
///
/// Only tables whose entries are all `Own::None` (global staged slots or
/// `title_null`) and that have no `bytes` (`bytes_word`) entries are cached.
/// Non-null entries are marked `OWED` (`Lasts::Counts`) so each receiving
/// `HostList` still runs `read_entry` on the entries its own stage reads.
struct SharedTable {
    writes: u64,
    moved: u64,
    in_heap: u32,
    count: u32,
    entries: Vec<u32>,
    owing: Vec<u64>,
    owed: u32,
    at: Vec<u16>,
    words: Vec<u32>,
}

impl SharedTable {
    fn from_built(
        built: &Built,
        writes: u64,
        moved: u64,
        in_heap: u32,
        title_null: u32,
    ) -> Option<Self> {
        if !built.made
            || !built.bytes.is_empty()
            || built.entries.iter().any(|&e| Own::of(e) != Own::None)
        {
            return None;
        }
        let mut entries = built.entries.clone();
        let mut owing = vec![0u64; built.words.len().div_ceil(64)];
        let mut owed = 0u32;
        // A null word in the heap is a slot whose constant or view was not
        // there at this build (`State::list_entry`): another list's build
        // may find it, and nothing that `matches` reads moves when it
        // comes. Such a table is not shared; only the null of a slot past
        // the heap (`in_heap`), which stays null while `in_heap` does, is.
        if built.entries.iter().any(|&e| {
            let k = e & crate::tablefill::INDEX;
            k < in_heap && built.words.get(k as usize).copied() == Some(title_null)
        }) {
            return None;
        }
        for e in &mut entries {
            let k = (*e & crate::tablefill::INDEX) as usize;
            if built.words.get(k).copied() == Some(title_null) {
                *e = (*e & !(OWED | 3 << LASTS_SHIFT)) | (Lasts::List as u32) << LASTS_SHIFT;
            } else {
                *e = (*e & !(3 << LASTS_SHIFT)) | OWED | (Lasts::Counts as u32) << LASTS_SHIFT;
                if let Some(w) = owing.get_mut(k / 64) {
                    *w |= 1 << (k % 64);
                    owed += 1;
                }
            }
        }
        Some(Self {
            writes,
            moved,
            in_heap,
            count: built.count,
            entries,
            owing,
            owed,
            at: built.at.clone(),
            words: built.words.clone(),
        })
    }

    fn matches(&self, writes: u64, moved: u64, in_heap: u32) -> bool {
        self.writes == writes && self.moved == moved && self.in_heap == in_heap
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_to(
        &self,
        built: &mut Built,
        writes: u64,
        part: u64,
        list_id: u64,
        live: u64,
        heap: usize,
        now: Counts,
    ) {
        built.entries.clear();
        built.entries.extend_from_slice(&self.entries);
        built.owing.clear();
        built.owing.extend_from_slice(&self.owing);
        built.owed = self.owed;
        built.at.clear();
        built.at.extend_from_slice(&self.at);
        built.words.clear();
        built.words.extend_from_slice(&self.words);
        built.bytes.clear();
        built.before.clear();
        built.before_bytes.clear();
        built.records.clear();
        built.found.clear();
        built.prior = false;
        built.layout = 0;
        built.count = self.count;
        built.part = part;
        built.list = list_id;
        built.live = live;
        built.heap = heap;
        built.writes = writes;
        built.counts = now;
        built.made = true;
    }
}

/// Most persistent tables the shared cache keeps before it is emptied whole
/// (each is built again at a miss).
const SHARED_TABLES_MOST: usize = 4096;

type SharedTableMap = std::collections::HashMap<(usize, u64, u32), std::sync::Arc<SharedTable>>;

fn shared_tables() -> &'static std::sync::RwLock<SharedTableMap> {
    static CACHE: std::sync::LazyLock<std::sync::RwLock<SharedTableMap>> =
        std::sync::LazyLock::new(Default::default);
    &CACHE
}

impl super::State {
    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, or there is no
    /// scratch memory.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::draw) fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        (table, first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        built: &mut Built,
    ) -> Option<()> {
        use crate::tablefill::{self, N};
        let writes = match described {
            Described::Persistent(i) => tablefill::writes(i),
            _ => 0,
        };
        let stands = built.made
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        // The entries with a record: those in the heap ([`entries_in`]).
        let in_heap = entries_in(heap, table);
        let title = |k: u32| (k < in_heap).then_some(first + k);
        let handle = |k: u32| table + u64::from(k) * 32;
        let persistent_idx = match described {
            Described::Persistent(i) => Some(i),
            _ => None,
        };
        // A persistent table another list built from the same words
        // (`LARP_SHARED_TABLES`): its words are taken where they still name
        // the same staged slots for this list. The cache's read lock is
        // held only for the lookup; the word check runs unlocked.
        let shared = match persistent_idx {
            Some(i) if !stands && staged_here && opt_shared_tables() => {
                let cache = shared_tables().read().unwrap_or_else(|e| e.into_inner());
                cache
                    .get(&(heap_key, table, i))
                    .filter(|s| s.matches(writes, now.moved, in_heap))
                    .cloned()
            }
            _ => None,
        };
        let shared_hit = if let Some(shared) = shared
            && self.shared_words_stand(&shared, host.title_null(), title, handle)
        {
            shared.apply_to(
                built,
                writes,
                self.part,
                list.id(),
                self.live.serial(),
                heap_key,
                now,
            );
            let Some(place) = self.put(list, heap_key, host, &built.words) else {
                built.made = false;
                return None;
            };
            (built.chunk, built.offset) = place;
            tablefill::add(N::Found, 1);
            true
        } else {
            false
        };
        if !stands && !shared_hit {
            // Built from the list of the fill before at this root slot
            // ([`Built`]), where that list would stand now but for the new
            // fill: it stood when this fill was bound, in the same part of
            // the title's list, host list, live serial and view heap, with
            // no staged slot moved since its words were taken, and the
            // layout is the same one and, read now, names the same entries.
            let layout = match described {
                Described::Transient(layout) => layout,
                _ => 0,
            };
            let from_before = std::mem::take(&mut built.prior)
                && layout != 0
                && built.layout == layout
                && built.part == self.part
                && built.list == list.id()
                && built.live == self.live.serial()
                && built.heap == heap_key
                && built.counts.moved == now.moved;
            built.made = false;
            std::mem::swap(&mut built.entries, &mut built.before);
            std::mem::swap(&mut built.bytes, &mut built.before_bytes);
            built.entries.clear();
            built.bytes.clear();
            let count = tablefill::entries(described, &mut built.entries)?;
            if from_before
                && built.entries.len() == built.before.len()
                && (built.records.len() != built.entries.len()
                    || !sized_for(count, built.words.len(), built.at.len()))
            {
                // (Issue 3844: such a build wrote a record past the end.)
                once!(
                    entries = built.entries.len(),
                    records = built.records.len(),
                    words = built.words.len(),
                    at = built.at.len(),
                    count,
                    "descriptor tables: the list before is short of a record, a word or a place for some entry; built whole (said once)"
                );
            }
            let from_before = from_before
                && count == built.count
                && names_the_same(&built.entries, &built.before, built.records.len())
                && sized_for(count, built.words.len(), built.at.len());
            if !from_before {
                built.words.clear();
                built.words.resize(count.max(1) as usize, host.title_null());
                built.at.clear();
                built.at.resize(built.words.len(), 0);
                built.records.clear();
                built.records.resize(built.entries.len(), None);
            }
            // What lasted until a count that moved is owed again by a
            // carried entry, as by a standing list's below.
            let emptied =
                (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            // Whether a word is another than the list before had there (the
            // draws recorded before read that list where it lies).
            let mut changed = !from_before;
            let (mut carried, mut next_bytes) = (0u64, 0);
            built.found.clear();
            if from_before {
                built.found.resize(built.words.len().div_ceil(64), 0);
            }
            built.reset_owing();
            for i in 0..built.entries.len() {
                if i % 64 == 63
                    && let Some(why) = crate::descriptor::host::device_removed()
                {
                    tracing::error!(
                        why,
                        entry = i,
                        "descriptor tables: device removed while a table was built"
                    );
                    crate::host::log_removal_context();
                    return None;
                }
                let e = built.entries[i];
                let k = e & tablefill::INDEX;
                let slot = k as TableSlot;
                // One seqlock-consistent read of the 32-byte slot, reused for
                // prior-record comparison, bytes_word, staged_record, and fallback view.
                let slot_raw = title(k).map(|_| crate::descriptor::RawSlot::read(handle(k)));
                let record = slot_raw.map(|r| r.words);
                // The entry of the list before, if its word was found from
                // this very record; and whether its word names bytes by
                // their place (the slots of those are in the entries' order).
                let before = (from_before && record.is_some() && built.records[i] == record)
                    .then(|| built.before[i]);
                let was_bytes = from_before && built.before_bytes.get(next_bytes) == Some(&slot);
                next_bytes += usize::from(was_bytes);
                // Carried: a staged view's slot or the null slot, bytes'
                // place, the place of constants the card reads in place.
                let carries = |old: u32| match Own::of(old) {
                    Own::None => true,
                    Own::Place => {
                        was_bytes
                            || built.words[k as usize] & luna_shader::emit::CONSTANTS_IN_HEAP != 0
                    }
                    Own::View | Own::Refused => false,
                };
                let kept = match before {
                    Some(old) if carries(old) => {
                        #[cfg(feature = "diagnostics")]
                        self.carry_checked(
                            list,
                            title(k),
                            host,
                            heap_key,
                            staged_here,
                            handle(k),
                            old,
                            built.words[k as usize],
                            was_bytes,
                        );
                        let carried_entry = match Lasts::of(old) {
                            Lasts::Counts if emptied => old | OWED,
                            Lasts::Opening if opened => old | OWED,
                            _ => old,
                        };
                        built.set_entry(i, carried_entry);
                        if was_bytes {
                            built.bytes.push(slot);
                        }
                        carried += 1;
                        continue;
                    }
                    // A single slot of the list's own with a view of the
                    // record: taken again for the same record, as at a walk
                    // again. (A constant view's bytes are taken anew.)
                    Some(old) if Own::of(old) != Own::Place => {
                        Some((Own::of(old), table_word_slot(built.words[k as usize])))
                    }
                    _ => None,
                };
                if from_before {
                    built.found[k as usize / 64] |= 1 << (k % 64);
                }
                let staged = slot_raw.and_then(|r| r.staged_record());
                let entry = match staged.as_ref().and_then(|r| bytes_word_of(list, host, r)) {
                    Some(word) => {
                        built.bytes.push(slot);
                        Entry {
                            word,
                            owed: false,
                            lasts: Lasts::List,
                            own: Own::Place,
                        }
                    }
                    None => self.list_entry(
                        list,
                        slot_raw,
                        staged,
                        host,
                        heap_key,
                        staged_here,
                        entry_kind(e),
                        reads.has(k),
                        kept,
                    )?,
                };
                changed |= entry.word != built.words[k as usize];
                built.words[k as usize] = entry.word;
                built.at[k as usize] = i as u16 + 1;
                built.records[i] = record;
                built.set_entry(i, walked(e, &entry));
            }
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            (built.part, built.list, built.live, built.heap, built.writes) =
                (self.part, list.id(), self.live.serial(), heap_key, writes);
            (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
            tablefill::add(
                if matches!(described, Described::Persistent(_)) {
                    N::BuiltPersistent
                } else {
                    N::BuiltTransient
                },
                1,
            );
            tablefill::add(N::Entries, built.entries.len() as u64);
            tablefill::add(N::Bytes, built.bytes.len() as u64);
            if let Some(i) = persistent_idx
                && staged_here
                && opt_shared_tables()
                && tablefill::writes(i) == writes
                && crate::descriptor::stage::moved() == now.moved
                && let Some(shared) =
                    SharedTable::from_built(built, writes, now.moved, in_heap, host.title_null())
            {
                let mut cache = shared_tables().write().unwrap_or_else(|e| e.into_inner());
                if cache.len() >= SHARED_TABLES_MOST && !cache.contains_key(&(heap_key, table, i)) {
                    cache.clear();
                }
                cache.insert((heap_key, table, i), std::sync::Arc::new(shared));
            }
            if !from_before {
                return Some(());
            }
            tablefill::add(N::Carries, 1);
            tablefill::add(N::Carried, carried);
            tablefill::add(N::CarriesInPlace, u64::from(!changed));
            // (The work owed by the carried entries this stage reads: below,
            // as a standing list's; not that of the entries found anew,
            // whose work this build did.)
        }
        if built.counts.moved != now.moved {
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            tablefill::add(N::Retaken, 1);
            let mut changed = false;
            for e in &mut built.entries {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run.)
                if built.bytes.contains(&(k as TableSlot)) {
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    Own::Place => Some((Own::Place, *word)),
                    own => Some((own, table_word_slot(*word))),
                };
                let slot_raw = title(k).map(|_| crate::descriptor::RawSlot::read(handle(k)));
                let staged = slot_raw.and_then(|r| r.staged_record());
                let entry = self.list_entry(
                    list,
                    slot_raw,
                    staged,
                    host,
                    heap_key,
                    staged_here,
                    entry_kind(*e),
                    reads.has(k),
                    kept,
                );
                let Some(entry) = entry else {
                    built.made = false;
                    return None;
                };
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
            }
            built.owe();
            if changed {
                let Some(place) = self.put(list, heap_key, host, &built.words) else {
                    built.made = false;
                    return None;
                };
                (built.chunk, built.offset) = place;
            }
            built.counts = now;
            return Some(());
        }
        if built.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let emptied =
                (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            if emptied {
                tablefill::add(N::Emptied, 1);
            }
            if opened {
                tablefill::add(N::Opened, 1);
            }
            for e in &mut built.entries {
                match Lasts::of(*e) {
                    Lasts::Counts if emptied => *e |= OWED,
                    Lasts::Opening if opened => *e |= OWED,
                    _ => {}
                }
            }
            built.owe();
            built.counts = now;
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            if stands {
                tablefill::add(N::Found, 1);
                tablefill::add(N::Skipped, 1);
            }
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let i = usize::from(built.at[k as usize]) - 1;
            let e = built.entries[i];
            worked += 1;
            if let Some(lasts) = state.read_entry(
                list,
                title(k),
                built.words[k as usize],
                handle(k),
                entry_kind(e),
            ) {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
        };
        for at in 0..built.owing.len().min(reads.bits.len()) {
            let mut both =
                built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0);
            while both != 0 {
                work(self, built, at as u32 * 64 + both.trailing_zeros());
                both &= both - 1;
            }
        }
        for &k in reads.picks {
            if !reads.names(k)
                && built.owes(k)
                && !built
                    .found
                    .get(k as usize / 64)
                    .is_some_and(|w| w & 1 << (k % 64) != 0)
            {
                work(self, built, k);
            }
        }
        built.found.clear();
        if !stands {
            // (A list just built: not a bind of a standing list.)
        } else if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(())
    }

    /// Whether the words of `shared`, built by another list, name for this
    /// state the slots they named for that one: every word but the null
    /// slot is the staged slot `stage::find_named` gives now, under this
    /// state's own `live`, for the entry's record. Only such a look makes
    /// the slot stand while this state is live: a set that ends or a view
    /// let go as idle gives its slots back uncounted by `stage::moved`,
    /// once the list that named them has ended, so `SharedTable::matches`
    /// alone does not keep them. Each slot found is noted as named, as a
    /// take of it would be.
    fn shared_words_stand(
        &mut self,
        shared: &SharedTable,
        title_null: u32,
        title: impl Fn(u32) -> Option<u32>,
        handle: impl Fn(u32) -> u64,
    ) -> bool {
        use crate::descriptor::stage;
        for &e in &shared.entries {
            let k = e & crate::tablefill::INDEX;
            let Some(&word) = shared.words.get(k as usize) else {
                return false;
            };
            if word == title_null {
                continue;
            }
            let found = title(k)
                .and_then(|_| crate::descriptor::staged_record(handle(k)))
                .and_then(|r| stage::find_named(&r, &self.live));
            if found.is_none_or(|taken| taken.index() != table_word_slot(word)) {
                return false;
            }
            if let Some(n) = stage::numbered(table_word_slot(word)) {
                self.seen.named.set(n);
            }
        }
        true
    }
}

#[cfg(test)]
mod shared_table_tests {
    use super::{
        Built, Counts, LASTS_SHIFT, Lasts, OWED, Own, SharedTable, shared_tables_opt_in,
        table_word_slot,
    };

    const TITLE_NULL: u32 = 999;

    fn sample_built() -> Built {
        let mut built = Built::default();
        built.made = true;
        built.count = 3;
        built.words = vec![42, TITLE_NULL, 77];
        built.at = vec![1, 2, 3];
        built.entries = vec![
            0 | (Own::None as u32) << super::OWN_SHIFT | (Lasts::List as u32) << LASTS_SHIFT,
            1 | (Own::None as u32) << super::OWN_SHIFT | (Lasts::List as u32) << LASTS_SHIFT,
            2 | (Own::None as u32) << super::OWN_SHIFT | (Lasts::List as u32) << LASTS_SHIFT,
        ];
        built
    }

    #[test]
    fn shared_table_rejects_per_list_owned_or_bytes_entries() {
        let mut with_view = sample_built();
        with_view.entries[0] = (Own::View as u32) << super::OWN_SHIFT;
        assert!(SharedTable::from_built(&with_view, 1, 2, 3, TITLE_NULL).is_none());

        let mut with_refused = sample_built();
        with_refused.entries[0] = (Own::Refused as u32) << super::OWN_SHIFT;
        assert!(SharedTable::from_built(&with_refused, 1, 2, 3, TITLE_NULL).is_none());

        let mut with_bytes = sample_built();
        with_bytes.bytes.push(0);
        assert!(SharedTable::from_built(&with_bytes, 1, 2, 3, TITLE_NULL).is_none());
    }

    #[test]
    fn shared_table_refuses_a_null_word_in_the_heap() {
        // Slot 1 is in the heap (3 entries) and null: its constant or view
        // was not there at this build, and may be at another list's.
        assert!(SharedTable::from_built(&sample_built(), 1, 2, 3, TITLE_NULL).is_none());
        assert!(SharedTable::from_built(&sample_built(), 1, 2, 2, TITLE_NULL).is_none());
        // Past the heap, the null stays while `in_heap` does.
        assert!(SharedTable::from_built(&sample_built(), 1, 2, 1, TITLE_NULL).is_some());
    }

    #[test]
    fn shared_table_marks_non_null_entries_owed_and_validates_generations() {
        let built = sample_built();
        // In the heap: slot 0 only; the null of slot 1 is past it.
        let shared = SharedTable::from_built(&built, 10, 20, 1, TITLE_NULL)
            .expect("pure staged/null built table should be shareable");

        assert_eq!(shared.owed, 2);
        assert_eq!(shared.owing, vec![0b101]);
        assert!(shared.entries[0] & OWED != 0);
        assert!(Lasts::of(shared.entries[0]) == Lasts::Counts);
        assert_eq!(shared.entries[1] & OWED, 0);
        assert!(Lasts::of(shared.entries[1]) == Lasts::List);
        assert!(shared.entries[2] & OWED != 0);

        assert!(shared.matches(10, 20, 1));
        assert!(!shared.matches(11, 20, 1));
        assert!(!shared.matches(10, 21, 1));
        assert!(!shared.matches(10, 20, 2));

        let mut target = Built::default();
        let now = Counts {
            moved: 20,
            buffers: 1,
            textures: 2,
            objects: 3,
        };
        shared.apply_to(&mut target, 10, 5, 6, 7, 8, now);
        assert!(target.made);
        assert_eq!(target.words, vec![42, TITLE_NULL, 77]);
        assert_eq!(target.owed, 2);
        assert!(target.owes(0));
        assert!(!target.owes(1));
        assert!(target.owes(2));
        assert_eq!(
            (
                target.part,
                target.list,
                target.live,
                target.heap,
                target.writes
            ),
            (5, 6, 7, 8, 10)
        );
    }

    #[test]
    fn shared_table_word_slot_masks_packed_bits() {
        assert_eq!(table_word_slot(42), 42);
        assert_eq!(table_word_slot(42 | (3 << 28)), 42);
        assert_eq!(table_word_slot(0x0FFF_FFFF), 0x0FFF_FFFF);
    }

    #[test]
    fn shared_tables_opt_in_defaults_off_and_honors_enable_values() {
        assert!(!shared_tables_opt_in(None));
        assert!(!shared_tables_opt_in(Some("0")));
        assert!(!shared_tables_opt_in(Some("off")));
        assert!(!shared_tables_opt_in(Some("")));
        for v in ["1", "on", "ON", "true", " 1 ", "\ton\r\n"] {
            assert!(shared_tables_opt_in(Some(v)), "{v:?} should enable");
        }
    }
}
