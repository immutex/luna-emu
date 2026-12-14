use super::*;

impl super::State {
    /// Diagnostics builds: the word a build finds
    /// for the record at `handle`, against `word`, which the list carries
    /// for it from the list before as entry `old`. Found as a build finds it
    /// for a stage that does not read the entry (a view not staged yet is
    /// made, nothing is made readable). The first differences are said.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn carry_checked(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        old: u32,
        word: u32,
        was_bytes: bool,
    ) {
        use crate::tablefill::{self, N};
        let found = if was_bytes {
            bytes_word(list, host, handle)
        } else {
            let slot_raw = title.map(|_| crate::descriptor::RawSlot::read(handle));
            let staged = slot_raw.and_then(|r| r.staged_record());
            self.list_entry(
                list,
                slot_raw,
                staged,
                host,
                heap_key,
                staged_here,
                entry_kind(old),
                false,
                None,
            )
            .filter(|e| e.own == Own::of(old))
            .map(|e| e.word)
        };
        tablefill::add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        let record = crate::descriptor::staged_record(handle);
        if !was_bytes
            && Own::of(old) == Own::None
            && crate::descriptor::stage::of_ended_set(super::super::table_word_slot(word))
        {
            tablefill::add(N::CarrySetEnded, 1);
            return;
        }
        tablefill::add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                word = format_args!("{word:#x}"),
                found = ?found.map(|w| format!("{w:#x}")),
                was_bytes,
                own = Own::of(old) as u32,
                record = ?record.map(|r| format!("i {:#x} generation {:#x} carried {:x?}", r.i, r.generation, r.carried)),
                quick = ?record.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} carried {}", q.index, q.carried)),
                "table lists: a list carries for a record another word than a build finds (the first 8 are said)"
            );
        }
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the record at `handle`, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view. `title`: as for [`State::list_entry`].
    pub(in crate::draw) fn read_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        word: u32,
        handle: u64,
        kind: ResourceType,
    ) -> Option<Lasts> {
        use crate::descriptor::stage;
        if title.is_none() {
            return Some(Lasts::List);
        }
        let raw = crate::descriptor::RawSlot::read(handle);
        let slot = word & PACKED_SLOT_MASK;
        if let Some(r) = raw.staged_record()
            && let Some(q) = stage::quick(&r)
            && table_word_names(word, q.index)
            && let Some(n) = stage::numbered(slot)
        {
            if self.seen.named.test(n)
                && let Some(lasts) = self.seen.ready(list, n, kind, q.texture)
            {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, &r, !q.texture);
                count_view(Sight::Repeat);
                return Some(lasts);
            }
            if let Some(taken) = stage::find(&r, &self.live)
                && table_word_names(word, taken.index())
            {
                return match readable(list, kind, taken.view(), Some(&taken)) {
                    Some(steady) if self.seen.named.test(n) => {
                        self.seen.made_ready(list, n, steady);
                        Some(steady.lasts())
                    }
                    _ => None,
                };
            }
        }
        match raw.view() {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => readable(list, kind, &view, None).map(Steady::lasts),
        }
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    pub(in crate::draw) fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => &mut self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => {
                let pool = &mut self.built_pool;
                self.persistent
                    .entry(i)
                    .or_insert_with(|| pool.pop().unwrap_or_default())
            }
        }
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    pub(in crate::draw) fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => &self.persistent[&i],
        }
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    pub(crate) fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        n: usize,
    ) -> Option<(usize, u64, *mut u32)> {
        // (The chunk's buffer is lent for this call, not counted: the list
        // holds the chunk until its reset, `HostList::scratch_view`.)
        let Some((buffer, offset, to)) = list.scratch_words(n) else {
            once!("draw: dropped, no scratch memory for a stage's table lists");
            return None;
        };
        let chunk = buffer.as_raw() as usize;
        if !self.list_views.contains_key(&(heap_key, chunk)) {
            let view = self.single(heap_key, host)?;
            // SAFETY: a live buffer.
            let width = unsafe { buffer.GetDesc() }.Width;
            host.raw_at(view, &buffer, 0, width);
            self.list_views.insert((heap_key, chunk), view);
        }
        Some((chunk, offset, to))
    }

    /// `words` written into `list`'s scratch memory ([`State::place`]):
    /// their chunk and byte offset.
    pub(crate) fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk, offset, to) = self.place(list, heap_key, host, words.len())?;
        // SAFETY: room for these words of the list's scratch memory, which
        // nothing else writes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len()) };
        Some((chunk, offset))
    }

    /// The word a table's list holds for the record at `handle`, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `title`: the index of the record's descriptor in its
    /// heap, none past the heap's end (the caller's [`entries_in`]).
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::draw) fn list_entry(
        &mut self,
        list: &HostList,
        slot_raw: Option<crate::descriptor::RawSlot>,
        record: Option<crate::descriptor::Record>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
    ) -> Option<Entry> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        use crate::descriptor::stage::{self, Found, Got};
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind) = (
            drawstat::LIST_STAGED,
            drawstat::LIST_CONSTANT,
            drawstat::LIST_SINGLE,
            drawstat::LIST_NULL,
            drawstat::LIST_ELSEWHERE,
        );
        #[cfg(feature = "diagnostics")]
        let constant_made_kind = drawstat::CONSTANTS_MADE;
        #[cfg(not(feature = "diagnostics"))]
        let (
            staged_kind,
            constant_kind,
            single_kind,
            null_kind,
            elsewhere_kind,
            constant_made_kind,
        ) = (0, 0, 0, 0, 0, 0);
        // The word kept for the entry, if it was of this kind.
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(
                drawstat::CONSTANTS_OTHER_RECORD,
                u64::from(kind == ResourceType::Cbv),
            );
        };
        let Some(slot_raw) = slot_raw else {
            count(null_kind);
            return Some(Entry::null(host));
        };
        // Named by the list already, with nothing left to make readable (or
        // nothing to make readable now: the stage does not read it).
        if staged_here
            && let Some(r) = &record
            && let Some(q) = stage::quick(r)
            && let Some(n) = stage::numbered(q.index)
            && self.seen.named.test(n)
        {
            let ready = self.seen.ready(list, n, kind, q.texture);
            if ready.is_some() || !read {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, r, read && !q.texture);
                count_view(if q.carried {
                    Sight::Carried
                } else {
                    Sight::Table
                });
                count_view(Sight::Repeat);
                count(staged_kind);
                as_constants();
                let lasts = ready.unwrap_or(Lasts::Counts);
                return Some(Entry {
                    word: pack_table_word(q.index, host),
                    owed: ready.is_none(),
                    lasts,
                    own: Own::None,
                });
            }
        }
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read {
                readable(list, kind, view, staged)
            } else {
                None
            }
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(
                    crate::nullviews::buffer_why(crate::nullviews::last()),
                    0,
                    0,
                    _view,
                );
            }
        };
        let view = match record {
            Some(r) if staged_here => match stage::take(&r, &self.live) {
                Got::Staged(taken) => {
                    // What its making noted (a structured view read raw).
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0;
                    #[cfg(feature = "diagnostics")]
                    if read {
                        crate::nullviews::note(
                            crate::nullviews::buffer_why(why),
                            0,
                            0,
                            taken.view(),
                        );
                    }
                    let index = taken.index();
                    let n = stage::numbered(index);
                    count_view(match (taken.made, taken.found) {
                        (true, _) => Sight::Made,
                        (false, Found::Table) => Sight::Table,
                        (false, Found::Carried) => Sight::Carried,
                        (false, Found::Fallback) => Sight::Fallback,
                    });
                    match n {
                        Some(n) if self.seen.named.test(n) => count_view(Sight::Repeat),
                        _ => {
                            count_view(Sight::First);
                            if let Some(n) = n {
                                self.seen.named.set(n);
                            }
                        }
                    }
                    let texture = crate::descriptor::host::is_texture_view(taken.view());
                    // (A view whose making noted something is made
                    // readable at every use: the note is counted so.)
                    if !n.is_some_and(|n| self.seen.ready(list, n, kind, texture).is_some())
                        && let Some(steady) = after(taken.view(), Some(&taken))
                        && let Some(n) = n
                        && why == 0
                    {
                        self.seen.made_ready(list, n, steady);
                    }
                    // Owed at its next read unless the list's bits say the
                    // slot is ready for the kind.
                    let ready = n.and_then(|n| self.seen.ready(list, n, kind, texture));
                    count(staged_kind);
                    as_constants();
                    let lasts = ready.unwrap_or(Lasts::Counts);
                    return Some(Entry {
                        word: pack_table_word(index, host),
                        owed: ready.is_none(),
                        lasts,
                        own: Own::None,
                    });
                }
                Got::Direct(view) | Got::Other(view) => Some(view),
                Got::Refused(view) => {
                    null_read(&view);
                    let index = match kept_as(Own::Refused) {
                        Some(index) => index,
                        None => {
                            let index = self.single(heap_key, host)?;
                            host.make_null_for(index, &view);
                            index
                        }
                    };
                    let steady = after(&view, None);
                    count(single_kind);
                    as_constants();
                    return Some(Entry {
                        word: pack_table_word(index, host),
                        owed: steady.is_none(),
                        lasts: lasts_of(steady),
                        own: Own::Refused,
                    });
                }
                Got::Gone => None,
            },
            _ => {
                let view = slot_raw.view();
                if record.is_some()
                    && view
                        .as_ref()
                        .is_some_and(|v| !matches!(v, View::Constant(..)))
                {
                    count(elsewhere_kind);
                }
                view
            }
        };
        let constants = |word: u32| {
            Some(Entry {
                word,
                owed: false,
                lasts: Lasts::List,
                own: Own::Place,
            })
        };
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            count(constant_kind);
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index)
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`luna_shader::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => {
                match table_constants(list, host, &mut self.memo, address, size) {
                    Some(Constants::InHeap(units)) => {
                        count(constant_kind);
                        // Diagnostics: the bytes kept for the compare once the
                        // list has run (`crate::constcheck`); and an entry the
                        // layout names as another kind of view, which reads the
                        // null slot for this dword.
                        #[cfg(feature = "diagnostics")]
                        {
                            list.heap_constants(address, size, self.pipeline);
                            drawstat::add(
                                drawstat::CONSTANTS_OTHER_KIND,
                                u64::from(kind != ResourceType::Cbv),
                            );
                        }
                        constants(luna_shader::emit::CONSTANTS_IN_HEAP | units)
                    }
                    Some(Constants::At(buffer, offset, _) | Constants::Copied(buffer, offset)) => {
                        let index = self.single(heap_key, host)?;
                        // (With the room a constant buffer view of them had:
                        // each source holds them on 256 bytes.)
                        host.raw_at(
                            index,
                            &buffer,
                            offset,
                            u64::from(size).next_multiple_of(256),
                        );
                        count(constant_kind);
                        count(constant_made_kind);
                        constants(index)
                    }
                    None => {
                        count(null_kind);
                        Some(Entry::null(host))
                    }
                }
            }
            Some(view) => {
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => self.single_held(heap_key, host, &view)?,
                };
                null_read(&view);
                let steady = after(&view, None);
                count(single_kind);
                as_constants();
                Some(Entry {
                    word: pack_table_word(index, host),
                    owed: steady.is_none(),
                    lasts: lasts_of(steady),
                    own: Own::View,
                })
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some(Entry::null(host))
            }
        }
    }
}

#[cfg(test)]
mod table_word_names_tests {
    use super::*;

    #[test]
    fn table_word_names_masks_packed_shift_and_rejects_heap_words() {
        let slot = 0x000A_BCDEu32;
        assert!(table_word_names(slot, slot));
        for shift in [1u32, 2, 3] {
            let packed = slot | (shift << 28);
            assert!(table_word_names(packed, slot), "packed {packed:#x}");
            assert!(!table_word_names(packed, slot + 1));
        }
        assert!(!table_word_names(
            luna_shader::emit::BYTES_IN_HEAP | slot,
            slot
        ));
        assert!(!table_word_names(slot, slot + 1));
        assert!(table_word_names(0, 0));
    }

    #[test]
    fn bytes_bits_sets_only_in_range_slots() {
        let mut built = Built {
            words: vec![0; 131],
            bytes: vec![0, 63, 64, 130],
            ..Default::default()
        };
        assert_eq!(built.bytes_bits(), [1u64 | (1 << 63), 1, 1 << 2]);
        built.bytes = vec![131, 999];
        assert_eq!(built.bytes_bits(), [0, 0, 0], "out-of-range slots ignored");
        built.words.clear();
        built.bytes = vec![0];
        assert!(built.bytes_bits().is_empty());
    }

    #[test]
    fn counts_now_copies_seen_counters() {
        let seen = Seen {
            buffers_emptied: 11,
            textures_emptied: 22,
            objects_emptied: 33,
            ..Default::default()
        };
        let before = crate::descriptor::stage::moved();
        let now = Counts::now(&seen);
        let after = crate::descriptor::stage::moved();
        assert_eq!(now.buffers, seen.buffers_emptied);
        assert_eq!(now.textures, seen.textures_emptied);
        assert_eq!(now.objects, seen.objects_emptied);
        assert!(
            before <= now.moved && now.moved <= after,
            "moved {} not in [{before}, {after}]",
            now.moved
        );
    }

    #[test]
    fn kind_at_rejects_zero_and_past_end_and_resolves_at_minus_one() {
        use crate::tablefill::{CLASS_SHIFT, SRV, UAV};
        let built = Built {
            at: vec![0, 1, 3, 2, 99],
            entries: vec![
                SRV << CLASS_SHIFT,
                UAV << CLASS_SHIFT,
                // A class entry_kind does not name: a constant buffer entry.
                2 << CLASS_SHIFT,
            ],
            ..Default::default()
        };
        // at = 0 names no entry; at past `at` or past `entries` has none.
        assert_eq!(built.kind_at(0), None);
        assert_eq!(built.kind_at(4), None);
        assert_eq!(built.kind_at(5), None);
        // at = place + 1 resolves the entry at place.
        assert_eq!(built.kind_at(1), Some(ResourceType::Srv));
        assert_eq!(built.kind_at(2), Some(ResourceType::Cbv));
        assert_eq!(built.kind_at(3), Some(ResourceType::Uav));
    }

    #[test]
    fn counts_emptied_opened_compares_buffers_textures_and_objects() {
        let base = Counts {
            moved: 7,
            buffers: 1,
            textures: 2,
            objects: 3,
        };
        assert_eq!(base.emptied_opened(&base), (false, false));
        let emptied = Counts {
            textures: 9,
            ..base
        };
        assert_eq!(base.emptied_opened(&emptied), (true, false));
        let opened = Counts { objects: 8, ..base };
        assert_eq!(base.emptied_opened(&opened), (false, true));
        assert_eq!(
            base.emptied_opened(&Counts {
                buffers: 0,
                objects: 0,
                ..base
            }),
            (true, true)
        );
        assert_eq!(
            base.emptied_opened(&Counts { moved: 99, ..base }),
            (false, false)
        );
    }
}
