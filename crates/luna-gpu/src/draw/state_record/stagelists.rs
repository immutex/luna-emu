use super::*;

impl super::State {
    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::draw) fn stage_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        stage_idx: usize,
        made: &mut Vec<(u8, u32)>,
        (words, starts, selected, viewed): (
            &mut Vec<u32>,
            &mut Vec<Placed>,
            &mut Vec<u32>,
            &mut Vec<(u32, ResourceType)>,
        ),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let Some(heap) = (match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        }) else {
            once!(
                "draw: dropped, a stage reads its tables through lists without a bound view heap"
            );
            return None;
        };
        let host = heap.host()?;
        // Bound by this bind's heap sync (not merely made since): roots
        // naming its descriptors would otherwise bind into a heap the
        // list does not have set.
        if !self.bound_heaps.contains(&(host.heap.as_raw() as usize)) {
            return None;
        }
        let heap_key = std::ptr::from_ref(heap) as usize;
        let staged_here = crate::descriptor::stage::region_in(&host.heap);
        // Live from here, before any look at a staged view
        // (`crate::descriptor::stage::Live`): what the lists name and made
        // readable stands while the state stays live.
        let live = self.live.begin();
        self.seen.begin(list, live);
        // The counts the lists stand under, before any record's slot is
        // loaded: a count that moves after this is found moved at the next
        // bind.
        let now = {
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            Counts::now(&self.seen)
        };
        let memo_idx = if compute { 4 } else { stage_idx.min(3) };
        let plan_ptr = std::ptr::from_ref(plan) as usize;
        let table_gen = self.table_gen[usize::from(compute)];
        #[cfg(not(feature = "diagnostics"))]
        {
            let memo = self.stage_list_memo[memo_idx];
            if memo.plan_ptr == plan_ptr
                && memo.part == self.part
                && memo.list_id == list.id()
                && memo.live_serial == live
                && memo.heap_key == heap_key
                && memo.table_gen == table_gen
                && memo.counts == now
                && memo.persist[..memo.persist_len as usize]
                    .iter()
                    .all(|&(idx, w)| crate::tablefill::writes(idx) == w)
                && memo.indexed[..memo.indexed_len as usize]
                    .iter()
                    .all(|&(s, d, v)| self.user_value(compute, s, RootType::Constants, d) == v)
            {
                made.extend_from_slice(&memo.made[..memo.made_len as usize]);
                return Some(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: memo.handle });
            }
        }
        let mut cacheable = !cfg!(feature = "diagnostics");
        let mut persist = [(0u32, 0u64); STAGE_MEMO_SLOTS];
        let mut persist_len = 0usize;
        let mut indexed = [(0u8, 0u32, 0u32); STAGE_MEMO_SLOTS];
        let mut indexed_len = 0usize;
        if !t.host.half_views.is_empty() {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                crate::tablefill::add(crate::tablefill::N::MissingRoot, 1);
                once!(
                    slot,
                    "descriptor table: a stage names a root with no table bound there, it is skipped"
                );
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                cacheable = false;
                if let Some(sheap) = self.heap_of(table) {
                    for u in &table_plan.used {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        self.table_entry_in(list, u, sheap, handle);
                    }
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let described = self.table_slots[usize::from(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    once!(
                        slot,
                        table = format_args!("{table:#x}"),
                        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
                         thread's last fill, not a persistent table), it is dropped"
                    );
                    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => {
                    if cacheable {
                        if persist_len < STAGE_MEMO_SLOTS {
                            persist[persist_len] = (i, crate::tablefill::writes(i));
                            persist_len += 1;
                        } else {
                            cacheable = false;
                        }
                    }
                    At::Persistent(i)
                }
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks: &[u32] = if table_plan.indexed.is_empty()
                && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST)
            {
                &table_plan.halves
            } else {
                selected.clear();
                for index in &table_plan.indexed {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    if cacheable {
                        if indexed_len < STAGE_MEMO_SLOTS {
                            indexed[indexed_len] =
                                (index.constant_slot, index.constant_dword, constant);
                            indexed_len += 1;
                        } else {
                            cacheable = false;
                        }
                    }
                    // The shader adds i32 byte offsets and shifts by 5.
                    selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                selected.extend_from_slice(&table_plan.halves);
                selected.sort_unstable();
                selected.dedup();
                if selected.last().is_some_and(|&k| k >= LIST_MOST) {
                    once!(
                        slot,
                        "table entry: one selected past the most a list holds is not written"
                    );
                    selected.retain(|&k| k < LIST_MOST);
                }
                &selected[..]
            };
            let reads = Reads {
                named: &table_plan.named,
                bits: &table_plan.named_bits,
                picks,
            };
            let lent = self.lent.take().unwrap_or_default();
            let mut built = std::mem::replace(self.built_mut(compute, at), lent);
            let stood = self.stand(
                list,
                host,
                heap,
                heap_key,
                staged_here,
                (table, first, described),
                now,
                reads,
                &mut built,
            );
            self.lent = Some(std::mem::replace(self.built_mut(compute, at), built));
            stood?;
            let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
            // The entries at which the shader is shown the unsigned twin of
            // a 16-bit float or signed view (`crate::halves`).
            let twins = if table_plan.half_dwords.is_empty() {
                Vec::new()
            } else {
                cacheable = false;
                half_twins(heap, &self.live, table, &table_plan.half_dwords)
            };
            let built = self.built_ref(compute, at);
            if built.owes_any(&reads) {
                cacheable = false;
            }
            let len = built.words.len();
            // The entries named by their bytes' place that the stage reads
            // and whose word its program takes as a slot alone
            // (`slot_views`): each with the class the layout names it as.
            viewed.clear();
            if !built.bytes.is_empty() {
                for &k in &built.bytes {
                    let slot_bit = table_plan
                        .slot_bits
                        .get(k as usize / 64)
                        .is_some_and(|w| w & 1 << (k % 64) != 0);
                    if (table_plan.every_slot || slot_bit)
                        && reads.has(u32::from(k))
                        && let Some(kind) = built.kind_at(u32::from(k))
                    {
                        viewed.push((u32::from(k), kind));
                    }
                }
            }
            if twins.is_empty() && viewed.is_empty() && reach as usize <= len {
                let (source, chunk, offset) = if !t.replaced {
                    (Source::Table(at), built.chunk, built.offset)
                } else {
                    match built.stripped {
                        StrippedCache::Clean => (Source::Table(at), built.chunk, built.offset),
                        StrippedCache::Placed { chunk, offset } => {
                            crate::tablefill::add(crate::tablefill::N::StripHits, 1);
                            (Source::StrippedTable(at), chunk, offset)
                        }
                        StrippedCache::Unknown => {
                            if !has_packed_shift(&built.words) {
                                let (chunk, offset) = (built.chunk, built.offset);
                                self.built_mut(compute, at).stripped = StrippedCache::Clean;
                                (Source::Table(at), chunk, offset)
                            } else {
                                crate::tablefill::add(crate::tablefill::N::StripCopies, 1);
                                let (chunk, offset, to) = self.place(list, heap_key, host, len)?;
                                {
                                    let src = &self.built_ref(compute, at).words;
                                    // SAFETY: `self.place` reserved `len == src.len()` words at `to`.
                                    for (i, &w) in src.iter().enumerate() {
                                        unsafe { to.add(i).write(strip_table_word_shift(w)) };
                                    }
                                }
                                self.built_mut(compute, at).stripped =
                                    StrippedCache::Placed { chunk, offset };
                                (Source::StrippedTable(at), chunk, offset)
                            }
                        }
                    }
                };
                starts.push(Placed {
                    slot,
                    source,
                    len,
                    chunk,
                    offset,
                });
            } else {
                if t.replaced && has_packed_shift(&built.words) {
                    crate::tablefill::add(crate::tablefill::N::StripCopies, 1);
                }
                cacheable = false;
                if reach > built.count {
                    once!(
                        slot,
                        reach,
                        count = built.count,
                        "table entry: a stage names or selects one at or past the table's size, it reads the null \
                         slot"
                    );
                }
                let start = words.len();
                words.extend_from_slice(&built.words);
                words.resize(start + len.max(reach as usize), host.title_null());
                // Each twin made readable as the kind the layout names its
                // entry as. A place the layout does not name has no twin:
                // the title wrote no record there, and it reads the null
                // slot as in the table's list.
                if !twins.is_empty() {
                    crate::halves::add(crate::halves::N::Fresh, 1);
                }
                for (k, view, twin) in &twins {
                    let kind = self.built_ref(compute, at).kind_at(*k);
                    let Some(kind) = kind else {
                        continue;
                    };
                    let word = self.twin_entry(list, host, heap_key, view, twin, kind)?;
                    if let Some(w) = words.get_mut(start + *k as usize) {
                        *w = word;
                    }
                }
                if table_plan.every_slot {
                    crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
                }
                for &(k, kind) in viewed.iter() {
                    let word =
                        self.view_entry(list, host, heap_key, table + u64::from(k) * 32, kind)?;
                    if let Some(w) = words.get_mut(start + k as usize) {
                        *w = word;
                    }
                }
                if t.replaced {
                    strip_table_words_shifts(&mut words[start..]);
                }
                starts.push(Placed {
                    slot,
                    source: Source::Own(start),
                    len: words.len() - start,
                    chunk: 0,
                    offset: 0,
                });
            }
            // Diagnostics: the constant views in the heap view this stage
            // reads past their size (`crate::constcheck::read_past`).
            #[cfg(feature = "diagnostics")]
            if let Some(placed) = starts.last() {
                for &(dword, end, computed) in &table_plan.constant_reads {
                    let k = (dword / 8) as usize;
                    let word = match placed.source {
                        Source::Table(at) | Source::StrippedTable(at) => {
                            self.built_ref(compute, at).words.get(k).copied()
                        }
                        Source::Own(start) => words[start..start + placed.len].get(k).copied(),
                    };
                    if word.is_some_and(|w| w & luna_shader::emit::CONSTANTS_IN_HEAP != 0)
                        && let Some(View::Constant(address, size)) =
                            crate::descriptor::view(table + k as u64 * 32)
                    {
                        let place = (std::ptr::from_ref(t) as usize, slot, dword);
                        crate::constcheck::read_past(place, address, size, end, computed, || {
                            program_of(self.pipeline, t)
                        });
                    }
                }
            }
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            words.push(host.title_null());
            starts.push(Placed {
                slot: 0,
                source: Source::Own(0),
                len: 1,
                chunk: 0,
                offset: 0,
            });
        }
        // The stage's own lists, together.
        if !words.is_empty() {
            let (chunk, offset) = self.put(list, heap_key, host, words)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
        }
        // One chunk: that of the stage's own lists, written just now, else
        // that of the first table's list. Lists elsewhere are copied into
        // room taken for them together; if that room is in another chunk
        // (the list's scratch memory has gone on to its next), that chunk
        // is the bind's and the rest follow: three rounds at most, the
        // lists in the first chunk, then those in the second.
        let mut target = starts
            .iter()
            .find(|p| matches!(p.source, Source::Own(_)))
            .unwrap_or(&starts[0])
            .chunk;
        for _ in 0..3 {
            let away: usize = starts
                .iter()
                .filter(|p| p.chunk != target)
                .map(|p| p.len)
                .sum();
            if away == 0 {
                break;
            }
            let (chunk, offset, to) = self.place(list, heap_key, host, away)?;
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                match p.source {
                    Source::Table(table) => {
                        let from = &self.built_ref(compute, table).words;
                        // SAFETY: room for `away` words at `to`, of the list's
                        // scratch memory, which nothing else writes; `at` and
                        // the list's length are within it.
                        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), p.len) };
                    }
                    Source::StrippedTable(table) => {
                        let from = &self.built_ref(compute, table).words;
                        // SAFETY: room for `away` words at `to`, and `p.len <= from.len()`.
                        for (i, &w) in from[..p.len].iter().enumerate() {
                            unsafe { to.add(at + i).write(strip_table_word_shift(w)) };
                        }
                    }
                    Source::Own(start) => {
                        let from = &words[start..start + p.len];
                        // SAFETY: room for `away` words at `to`; `from.len() == p.len`.
                        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), p.len) };
                    }
                }
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                match p.source {
                    Source::Table(table) => {
                        let built = self.built_mut(compute, table);
                        (built.chunk, built.offset) = (p.chunk, p.offset);
                        crate::tablefill::add(crate::tablefill::N::Copied, 1);
                    }
                    Source::StrippedTable(table) => {
                        self.built_mut(compute, table).stripped = StrippedCache::Placed {
                            chunk: p.chunk,
                            offset: p.offset,
                        };
                        crate::tablefill::add(crate::tablefill::N::Copied, 1);
                    }
                    Source::Own(_) => {}
                }
                at += p.len;
            }
            target = chunk;
        }
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts.iter() {
                let list_words: &[u32] = match p.source {
                    Source::Table(table) | Source::StrippedTable(table) => {
                        &self.built_ref(compute, table).words
                    }
                    Source::Own(start) => &words[start..start + p.len],
                };
                crate::shows::listed(
                    list_words,
                    |word| host.cpu(table_word_slot(word)).ptr,
                    || program_of(self.pipeline, t),
                );
            }
        }
        let view = match self.list_views.get(&(heap_key, target)) {
            Some(&view) if starts.iter().all(|p| p.chunk == target) => view,
            _ => {
                once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
                return None;
            }
        };
        if !lone {
            made.extend(starts.iter().map(|p| (p.slot, (p.offset * 8) as u32)));
        }
        let handle = host.gpu_handle(view);
        if cacheable && !lone && words.is_empty() && starts.len() <= STAGE_MEMO_SLOTS {
            let after = Counts::now(&self.seen);
            if after == now {
                let mut cached_made = [(0u8, 0u32); STAGE_MEMO_SLOTS];
                for (i, p) in starts.iter().enumerate() {
                    cached_made[i] = (p.slot, (p.offset * 8) as u32);
                }
                self.stage_list_memo[memo_idx] = StageListMemo {
                    plan_ptr,
                    part: self.part,
                    list_id: list.id(),
                    live_serial: live,
                    heap_key,
                    table_gen,
                    counts: now,
                    persist,
                    persist_len: persist_len as u8,
                    indexed,
                    indexed_len: indexed_len as u8,
                    handle: handle.ptr,
                    made: cached_made,
                    made_len: starts.len() as u8,
                };
            }
        }
        Some(handle)
    }
}
