use super::*;

/// The once-per-frame whole-heap pass gate (see [`State::heap_buffers`]):
/// claimed and completed stamps and the serializing lock, hoisted so
/// siblings can wait on completion (`wait_heap_pass`).
static CLAIMED: AtomicU64 = AtomicU64::new(0);
static COMPLETED: AtomicU64 = AtomicU64::new(0);
/// Descriptors-done stamp: published when the pass's mirroring loop has
/// written every descriptor (before the refresh-deferral tail, whose
/// byte copies run later at the winner's submit). `Host::submit` waits
/// on this, not `COMPLETED`: executing during the tail draws last
/// frame's copy bytes (the documented one-frame-late shortcut), never
/// torn descriptors.
static DESCRIPTORS_DONE: AtomicU64 = AtomicU64::new(0);
static WHOLE_PASS: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Siblings whose bind needs this frame's pass wait here (bounded) for
/// its completion stamp instead of recording the strides root against
/// descriptors the winner is still mirroring.
static HEAP_DONE: (std::sync::Mutex<()>, std::sync::Condvar) =
    (std::sync::Mutex::new(()), std::sync::Condvar::new());
static HEAP_DONE_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The wait is capped at 2 ms: an unbounded wait serialized every
/// recording thread behind the pass for its full remainder each frame
/// (measured: GPU starved, frame time doubled). Passes longer than the
/// cap degrade to the pre-gate behavior for that frame (logged once);
/// the short incremental passes of steady state finish inside it.
const HEAP_PASS_WAIT_MAX: std::time::Duration = std::time::Duration::from_millis(2);

/// Publish the stamp after recording all descriptor updates and refresh requests.
/// A saturating stamp: `saturating_add(1)` gives both `u64::MAX - 1` and
/// `u64::MAX` the stamp `u64::MAX`, which is admitted once.
///
/// The winner claims its frame atomically before `WHOLE_PASS` (upstream
/// #5664): same-frame siblings return at once instead of stalling on the
/// lock while the pass runs. `WHOLE_PASS` still serializes passes of
/// different frames, and `completed` lets a delayed earlier frame skip if
/// a newer one finished while it waited.
struct HeapPass<'a> {
    completed: &'a AtomicU64,
    descriptors_done: &'a AtomicU64,
    stamp: u64,
    _lock: std::sync::MutexGuard<'a, ()>,
}

impl<'a> HeapPass<'a> {
    fn begin(
        claimed: &AtomicU64,
        completed: &'a AtomicU64,
        lock: &'a std::sync::Mutex<()>,
        frame: u64,
    ) -> Option<Self> {
        Self::begin_on(claimed, completed, &DESCRIPTORS_DONE, lock, frame)
    }

    fn begin_on(
        claimed: &AtomicU64,
        completed: &'a AtomicU64,
        descriptors_done: &'a AtomicU64,
        lock: &'a std::sync::Mutex<()>,
        frame: u64,
    ) -> Option<Self> {
        let stamp = frame.saturating_add(1);
        if claimed.load(Ordering::Acquire) >= stamp {
            return None;
        }
        if claimed.fetch_max(stamp, Ordering::AcqRel) >= stamp {
            return None;
        }
        let guard = lock.lock_or_poison();
        // A strictly newer frame may have claimed and finished while we waited.
        (completed.load(Ordering::Relaxed) < stamp).then_some(Self {
            completed,
            descriptors_done,
            stamp,
            _lock: guard,
        })
    }

    /// Publish-then-notify: a waiter either is already asleep (and is
    /// woken) or rechecks under the lock and sees the stamp.
    fn notify_done() {
        if HEAP_DONE_WAITERS.load(Ordering::SeqCst) != 0 {
            let _held = HEAP_DONE.0.lock_or_poison();
            HEAP_DONE.1.notify_all();
        }
    }

    /// Descriptors mirrored: releases `Host::submit`'s wait while this
    /// pass's refresh tail (deferrals only) still runs under the lock.
    fn publish_descriptors(&self) {
        self.descriptors_done
            .fetch_max(self.stamp, Ordering::Release);
        Self::notify_done();
    }

    fn finish(self) {
        self.completed.fetch_max(self.stamp, Ordering::Release);
        Self::notify_done();
    }
}

/// One sibling waiting in [`wait_heap_pass`]: counted so `finish` can skip
/// the lock entirely when nobody waits (the `DoneWaiter` pattern in
/// `pipeline::make::done`).
struct HeapWaiter;

impl HeapWaiter {
    fn enter() -> Self {
        HEAP_DONE_WAITERS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for HeapWaiter {
    fn drop(&mut self) {
        HEAP_DONE_WAITERS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Waits (bounded by `budget`) until `completed` reaches `stamp`: a bind
/// about to record the strides root while this frame's pass is in flight
/// must not read descriptors still being mirrored. Returns at once when
/// the device is gone (the bind path handles removal from there) and on
/// expiry, degrading to the pre-gate behavior for that frame.
fn wait_heap_pass(completed: &AtomicU64, stamp: u64, budget: std::time::Duration) {
    if completed.load(Ordering::Acquire) >= stamp {
        return;
    }
    let _waiter = HeapWaiter::enter();
    let deadline = std::time::Instant::now() + budget;
    loop {
        if completed.load(Ordering::Acquire) >= stamp {
            return;
        }
        if crate::descriptor::host::device_removed().is_some() {
            return;
        }
        let rest = deadline.saturating_duration_since(std::time::Instant::now());
        if rest.is_zero() {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(
                    claimed = CLAIMED.load(Ordering::Relaxed),
                    done = completed.load(Ordering::Relaxed),
                    described = DESCRIPTORS_DONE.load(Ordering::Relaxed),
                    stamp,
                    "draw: heap pass wait timed out (recording proceeds; the race it guards reopens for this frame)"
                );
            }
            return;
        }
        let held = HEAP_DONE.0.lock_or_poison();
        if completed.load(Ordering::Acquire) >= stamp {
            return;
        }
        let _ = HEAP_DONE
            .1
            .wait_timeout(held, rest.min(std::time::Duration::from_millis(16)))
            .unwrap_or_else(|e| e.into_inner());
    }
}

/// Parameterised core of [`wait_heap_stamp`] for isolated unit testing.
fn wait_heap_stamp_on(done: &AtomicU64, stamp: u64, budget: std::time::Duration) {
    if stamp != 0 {
        wait_heap_pass(done, stamp, budget);
    }
}

/// Waits (bounded, [`HEAP_PASS_WAIT_MAX`]) until this frame's heap pass
/// has mirrored its descriptors ([`DESCRIPTORS_DONE`]): called once per
/// submission batch from `Host::submit` for the highest stamp stamped
/// on its lists (0 waits for nothing).
pub(crate) fn wait_heap_stamp(stamp: u64) {
    wait_heap_stamp_on(&DESCRIPTORS_DONE, stamp, HEAP_PASS_WAIT_MAX);
}

/// Scratch the heap pass reuses across passes (one thread at a time runs
/// the pass, `WHOLE_PASS`; siblings return at the claim or the fast path).
#[derive(Default)]
struct HeapScratch {
    slots: Vec<u32>,
    merged: Vec<u32>,
    flags: Vec<(bool, bool)>,
    change: Vec<u32>,
    befores: Vec<Option<Picked>>,
    results: Vec<(u32, Option<Picked>, Option<Picked>)>,
    spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
}

thread_local! {
    static HEAP_SCRATCH: std::cell::RefCell<HeapScratch> =
        const { std::cell::RefCell::new(HeapScratch { slots: Vec::new(), merged: Vec::new(), flags: Vec::new(), change: Vec::new(), befores: Vec::new(), results: Vec::new(), spans: Vec::new() }) };
}

impl HeapScratch {
    /// Empties every vector, keeping their room for the next pass.
    fn clear(&mut self) {
        self.slots.clear();
        self.merged.clear();
        self.flags.clear();
        self.change.clear();
        self.befores.clear();
        self.results.clear();
        self.spans.clear();
    }
}

impl State {
    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    pub(super) fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _zone = luna_tracy::zone_fine!("draw: heap buffer views pass");
        let id = list.id();
        if self.heap_tables[0].0 == id
            && self.heap_tables[0].1 == self.heaps
            && self.heap_tables[0].2 != 0
        {
            return Some(self.heap_tables[0].2);
        }
        let heap = self.view_heap()?;
        let host = heap.host()?;
        let host_ptr = std::ptr::from_ref(host) as usize;
        let gpu = host.strides_gpu()?;
        let asked = (id, self.heaps, gpu);
        self.heap_tables[0] = asked;
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per (list, heap), as textures have: no title resource is
        // there. The high bits keep it clear of real pointer keys.
        // Limitation: the frame claim (`CLAIMED`/`DESCRIPTORS_DONE`) is
        // process-global — one stamp per frame for every heap. A second
        // heap first swept mid-frame loses the claim and returns after
        // `mark_heap_stamp`: it executes once the winner's descriptors are
        // done, but the winner swept only its own heap; this heap's views
        // mirror on a later frame's pass. Per-heap `first_use` fixes sweep
        // eligibility per list, not the shared claim.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE ^ host_ptr) {
            return Some(gpu);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame.
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        let stamp = frame.saturating_add(1);
        if CLAIMED.load(Ordering::Acquire) >= stamp {
            // This frame's pass is claimed by a sibling and may still be
            // mirroring: stamp the list and let `Host::submit` wait for
            // the completion stamp once per submission batch (still
            // strictly before execution) instead of stalling this
            // recording thread here.
            list.mark_heap_stamp(stamp);
            return Some(gpu);
        }
        // Serialize admitted passes through refresh so a later frame cannot
        // overtake an earlier frame's copies; the stamp publishes only after.
        let Some(pass) = HeapPass::begin(&CLAIMED, &COMPLETED, &WHOLE_PASS, frame) else {
            list.mark_heap_stamp(stamp);
            return Some(gpu);
        };
        let started = std::time::Instant::now();
        // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
        // Per host heap: what each slot's buffer view reads, kept from pass
        // to pass ([`Picks`]; to look at all 83,000 slots takes 0.1 s at
        // best). A pass looks again at the slots something named since the
        // last one: the title wrote the slot (`HostHeap::buffer_changes`),
        // a release ended its view (`descriptor::ended_in`), or the host
        // copies of its memory changed (`descriptor::stage::changes_in`).
        // At a heap's first pass, and after more releases or changes than
        // their logs keep, it looks at all of them.
        static HOOK_REGISTERED: std::sync::Once = std::sync::Once::new();
        HOOK_REGISTERED.call_once(|| crate::descriptors::register_heap_drop_hook(forget_heap_at));
        // Scratch out, lock in: the slot lists are computed and the picks
        // taken under `HEAP_PICKS`, then the lock is let go for the whole
        // resolution (driver calls included) and taken again to put the
        // answers back — all under `WHOLE_PASS`, so no other pass touches
        // this heap's picks meanwhile, and a heap forgotten meanwhile
        // finds no entry to put into (its answers drop with the pass).
        let mut scratch = HEAP_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
        scratch.clear();
        let HeapScratch {
            mut slots,
            mut merged,
            mut flags,
            change: mut change_slots,
            mut befores,
            mut results,
            mut spans,
        } = scratch;
        let mut kept = HEAP_PICKS.lock_or_poison();
        let picks = kept
            .get_or_insert_with(Default::default)
            .entry(host_ptr)
            .or_default();
        // The counts before anything is resolved: what this pass finds
        // shows every change and release up to them, and a later one names
        // its slots at the next pass.
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
        let entries = crate::descriptor::ended_in(picks.ended, ended);
        slots.extend(host.buffer_changes());
        // The written slots, sorted in place as the merge's first list: no
        // second copy of them is kept.
        slots.sort_unstable();
        let written_len = slots.len();
        // The slots a change of their host memory names this pass (below):
        // they resurrect a stale-taken skip even when their view was not
        // rewritten (streaming uploads move contents only).
        let mut why = [0u64; 5];
        let all = match (picks.passes, changes, entries) {
            (1.., Some(changes), Some(entries)) => {
                let written = slots.len();
                for entry in entries {
                    slots.extend(
                        picks
                            .by_entry
                            .range((entry, 0)..=(entry, u32::MAX))
                            .map(|&(_, slot)| slot),
                    );
                }
                let released = slots.len();
                if !changes.is_empty() {
                    let changes = joined(changes);
                    picks.slots_meeting(&changes, &mut change_slots);
                    slots.extend(change_slots.iter().copied());
                }
                why[0] = written as u64;
                why[1] = (released - written) as u64;
                why[2] = (slots.len() - released) as u64;
                false
            }
            _ => {
                slots.extend(host.buffer_slots());
                slots.extend(picks.slots.keys().copied());
                true
            }
        };
        slots[written_len..].sort_unstable();
        // Dedup the sorted tail in place (a slice has no `dedup`).
        let tail_len = {
            let tail = &mut slots[written_len..];
            let mut write = 0usize;
            for read in 0..tail.len() {
                let v = tail[read];
                if write == 0 || tail[write - 1] != v {
                    tail[write] = v;
                    write += 1;
                }
            }
            write
        };
        slots.truncate(written_len + tail_len);
        change_slots.sort_unstable();
        change_slots.dedup();
        // One merge of the written prefix and the sorted tail, flagging
        // each slot as the walk passes it (no per-slot binary searches).
        super::picks::merge_walk(
            &slots[..written_len],
            &slots[written_len..],
            &change_slots,
            &mut merged,
            &mut flags,
        );
        std::mem::swap(&mut slots, &mut merged);
        merged.clear();
        if all {
            why[3] = slots.len() as u64;
        }
        picks.seq = seq;
        picks.ended = ended;
        picks.passes += 1;
        // In a diagnostics build, the sweep: a share of the heap's buffer
        // slots at every pass, named or not, so that each is looked at once
        // in `SWEEP_PASSES` passes. It checks the events above: a slot it
        // finds changed that none of them named is counted and said
        // (`HEAP_SWEEP_FOUND`), and brought up to date as a named one is.
        // (One run: none found in 45 reports, 16,000 slots swept a frame.)
        // Without it a slot is looked at when an event names it, and at no
        // other time.
        #[cfg(feature = "diagnostics")]
        let named = slots.len();
        #[cfg(feature = "diagnostics")]
        if !all {
            let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
            let swept = host.buffer_slots_from(picks.cursor, share);
            picks.cursor = match swept.last() {
                Some(&last) if swept.len() == share => last.saturating_add(1),
                _ => 0,
            };
            for slot in swept {
                if slots[..named].binary_search(&slot).is_err() {
                    slots.push(slot);
                }
            }
            why[4] = (slots.len() - named) as u64;
        }
        for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
            count.fetch_add(n, Ordering::Relaxed);
        }
        // Take every slot's previous pick and the stale-taken marks out
        // under the lock; the resolution below needs neither the lock nor
        // the map, and the answers go back in one lock at its end.
        let mut stale_taken_skipped = std::mem::take(&mut picks.stale_taken_skipped);
        befores.extend(slots.iter().map(|&index| picks.take(index)));
        drop(kept);
        // Whether the device was there before this pass: a view that
        // removes it is named below. Latched per pass, not globally: a
        // sibling pass's observation must not silence this pass's own
        // poll in the same crash window.
        let mut alive = crate::descriptor::host::device_removed().is_none();
        // (slot, its new pick, its previous pick to keep when skipped).
        for (n, (&index, _before)) in slots.iter().zip(befores.iter()).enumerate() {
            // For a slot of the sweep's share: whether the title wrote it
            // since the pass began, and the counts now. Taken before the
            // look, which may make a copy itself.
            #[cfg(feature = "diagnostics")]
            let swept = (n >= named).then(|| {
                (
                    host.buffer_changed(index),
                    crate::descriptor::stage::seq(),
                    crate::descriptor::ended_count(),
                )
            });
            let handle = heap.handle(index);
            // The merge's flags; a sweep slot past the named ones is in
            // neither list (both name only named slots), as a search found.
            let (was_written, named_by_change) = flags.get(n).copied().unwrap_or((false, false));
            let prev_watch = _before.as_ref().map(|p| p.watch);
            let skip_stale_taken = super::picks::resolve_stale_taken_skip(
                &mut stale_taken_skipped,
                index,
                was_written,
                named_by_change,
                prev_watch,
                |from, to| {
                    crate::regions::touches_taken(from as usize, to.saturating_sub(from) as usize)
                },
                |from, to| crate::shadow::has_registered(from, to.saturating_sub(from)),
            );
            let view = if skip_stale_taken {
                None
            } else {
                handle.and_then(|handle| host.mirror(index, handle, true))
            };
            let now = match (&view, handle) {
                (Some(view), Some(handle)) => {
                    // Every 64 views while the device lives (a cheap query).
                    if alive
                        && n % 64 == 63
                        && let Some(why) = crate::descriptor::host::device_removed()
                    {
                        alive = false;
                        let last: Vec<String> = slots[n - 63..=n]
                            .iter()
                            .filter_map(|&i| {
                                crate::descriptor::view(heap.handle(i)?)
                                    .map(|v| format!("{i}: {v:?}"))
                            })
                            .map(|s| s.chars().take(200).collect())
                            .collect();
                        tracing::error!(
                            why,
                            slot = index,
                            "host device: removed while buffer views of the heap were made; one of: {last:#?}"
                        );
                        crate::host::log_removal_context();
                    }
                    // The copy the slot shows (`buffer_copy`), not the one
                    // the view's range alone would find.
                    crate::descriptor::host::buffer_copy_watched(view).map(|(found, watch)| {
                        let copy = found.map(|((shadow, address, len), _)| {
                            #[cfg(feature = "diagnostics")]
                            if host.shows(index, &shadow.buffer) == Some(false) {
                                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                            }
                            (shadow.shared(), address, address + len)
                        });
                        Picked {
                            copy,
                            watch,
                            entry: crate::descriptor::entry_at(handle),
                        }
                    })
                }
                _ => None,
            };
            #[cfg(feature = "diagnostics")]
            if !skip_stale_taken
                && let Some((written, seq_then, ended_then)) = swept
                && let before = &_before
                && let Some(what) = Picks::unheard(before.as_ref(), view.is_some(), now.as_ref())
                && !written
            {
                // Named since the pass began, for the next pass: by a
                // change of the copies of its memory, or by a release that
                // ended its view. (A log that lost some counts as naming.)
                let watches = [
                    before.as_ref().map(|p| p.watch),
                    now.as_ref().map(|p| p.watch),
                ];
                let changed =
                    crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                        let told = joined(told);
                        watches.iter().flatten().any(|watch| meets(&told, *watch))
                    });
                let released = crate::descriptor::ended_in(ended, ended_then).is_none_or(|gone| {
                    before
                        .as_ref()
                        .and_then(|p| p.entry)
                        .is_some_and(|entry| gone.contains(&entry))
                });
                if !changed && !released {
                    HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                        const WHAT: [&str; 5] = [
                            "its view had ended",
                            "its memory has no copy any more",
                            "its memory has a copy where it had none",
                            "its memory has another copy",
                            "its view reads another range of the same copy",
                        ];
                        let text: String = view
                            .as_ref()
                            .map(|v| format!("{v:?}"))
                            .unwrap_or_default()
                            .chars()
                            .take(200)
                            .collect();
                        tracing::warn!(
                            slot = index,
                            found = WHAT[what],
                            watched = ?before.as_ref().map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                            entry = ?before.as_ref().and_then(|p| p.entry),
                            view = %text,
                            "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                             first 32 are said)"
                        );
                    }
                }
            }
            // Keep the previous pick when skipped: the slot stays in
            // `picks.slots`, so memory changes keep naming it and a later
            // pass can resurrect it. Dropping it froze the slot's
            // descriptor on the stale buffer forever. Put back below,
            // under the lock, with the new picks.
            let restore = if skip_stale_taken {
                _before.clone()
            } else {
                None
            };
            results.push((index, now, restore));
        }
        // Put the answers back under the lock. A heap forgotten while the
        // pass resolved them has no entry here: its answers drop, as the
        // removal after the pass dropped the picks it had just put.
        let mut kept = HEAP_PICKS.lock_or_poison();
        let mut views = 0;
        if let Some(picks) = kept.as_mut().and_then(|m| m.get_mut(&host_ptr)) {
            picks.stale_taken_skipped = stale_taken_skipped;
            for (index, now, restore) in results.drain(..) {
                if let Some(now) = now {
                    picks.put(index, now);
                } else if let Some(prev) = restore {
                    picks.put(index, prev);
                }
            }
            // Per host copy, the span its picked views cover ([`Picks`]' own).
            views = picks.views;
            spans.extend(picks.spans.values().filter_map(|span| {
                Some((
                    span.shadow.clone(),
                    *span.from.keys().next()?,
                    *span.to.keys().next_back()?,
                ))
            }));
        }
        drop(kept);
        // Descriptors are mirrored; the refresh tail below only defers
        // copies (their bytes move at this list's submit), so a sibling
        // submission may execute against them now.
        pass.publish_descriptors();
        // Memory that is not write-watched is copied whole by every refresh.
        // It was once refreshed only every 120 frames (unmapped pages read
        // one by one cost 14 GB a frame in one run, before they were
        // remembered): streamed geometry then drew from stale buffers, and
        // the garbage ended runs (the card stopped answering 14-90 frames
        // into the opening cutscene; with every frame it ran on). The pass
        // costs some 30 ms a frame this way.
        static WHOLE: std::sync::Mutex<Option<crate::host::FastMap<usize, u64>>> =
            std::sync::Mutex::new(None);
        let mut whole = WHOLE.lock_or_poison();
        let whole = whole.get_or_insert_with(Default::default);
        for (shadow, from, to) in &spans {
            if shadow.unwatched() {
                // By the copy's number: a copy made where one let go was
                // (`shadow::let_go_idle`) has never been refreshed.
                let key = shadow.id() as usize;
                // At most one whole refresh of it a frame.
                const EVERY: u64 = 1;
                match whole.get(&key) {
                    Some(&last) if frame < last + EVERY => continue,
                    _ => {
                        whole.insert(key, frame);
                    }
                }
            }
            shadow.refresh(
                list,
                *from,
                to - from,
                Ask::sized(Who::HeapViews, to - from),
            );
        }
        pass.finish();
        HEAP_PASS_VIEWS[0].fetch_add(slots.len() as u64, Ordering::Relaxed);
        HEAP_PASS_VIEWS[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::debug!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = spans.iter().map(|s| s.2 - s.1).sum::<u64>() >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views picked by index: those of the heap made ready"
            );
        }
        HEAP_SCRATCH.with(|s| {
            *s.borrow_mut() = HeapScratch {
                slots,
                merged,
                flags,
                change: change_slots,
                befores,
                results,
                spans,
            }
        });
        Some(gpu)
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    pub(super) fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, size) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        if *size != 0 {
                            let _ = write!(text, " of {size} bytes");
                        }
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    pub(super) fn note_views(
        &mut self,
        list: &HostList,
        compute: bool,
        indirect: Option<Option<(u64, u64)>>,
    ) {
        let (calls, ordering) = crate::barriers::epochs(list);
        let id = list.id();
        let mut views = std::mem::take(&mut self.views);
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views
                        .bound
                        .iter()
                        .filter(|b| b.key.meets(&r))
                        .map(|b| b.ordering)
                        .max()
                    {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| {
            views
                .bound
                .iter()
                .any(|b| b.stored == Some(calls) && b.key.meets(k))
        }) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = &mut views;
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound {
                    key: *k,
                    ordering,
                    stored: stores.then_some(calls),
                }),
            }
        }
        self.views = views;
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    pub(super) fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= luna_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t
                .used
                .iter()
                .filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav)
            {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) =
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => {
                        match crate::resource::buffer_bytes(*r as This) {
                            Some((base, size)) if desc.is_none() => ViewKey::Range(
                                base as u64,
                                (base as u64).saturating_add(size.max(1)),
                            ),
                            _ => ViewKey::Texture(*r),
                        }
                    }
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            self.dropped_here += 1;
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The console's structure builder never runs (`crate::bvh`): reached only with its
        // calls not hooked.
        if crate::pipeline::is_builder(self.pipeline as This) {
            self.dropped_here += 1;
            once!(
                "ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run"
            );
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why_of(
                self.pipeline as This,
                "a stage of the console's ray-tracing structure builder, which never runs"
                    .to_owned(),
            );
            return;
        }
        let Some(p) = self.cached_host_pipeline() else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "dispatch: dropped, no host pipeline"
            );
            self.dropped_here += 1;
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("dispatch: dropped, with a graphics pipeline");
            self.dropped_here += 1;
            return;
        }
        if !self.bind(list, &p, true) {
            self.dropped_here += 1;
            return;
        }
        let asked = [x, y, z];
        let [x, y, z] = if threads { groups_of(&p, asked) } else { asked };
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.iter().map(|n| u64::from(*n)).product();
            crate::list::note_dispatch_x(all(asked), all([x, y, z]));
        }
        // Diagnostic (sampled): a direct dispatch asking for an absurd
        // number of groups — the level-change stall's signature. The grid
        // comes from the title's own call, so recording it names the
        // program whose inputs (read back, or from a copy) went wrong.
        {
            let groups: u64 = [x, y, z].iter().map(|n| u64::from(*n)).product();
            if groups > 1_000_000 {
                static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                let name = p
                    .stages
                    .first()
                    .map(|s| s.shader.hash.clone())
                    .unwrap_or_default();
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if !seen.contains(&name) && seen.len() < 64 {
                    seen.push(name.clone());
                    drop(seen);
                    tracing::warn!(
                        grid = format_args!("{x}x{y}x{z}"),
                        pipeline = %name,
                        threads,
                        "dispatch: huge grid asked"
                    );
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("dispatch"));
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, true, || format!("dispatch {x}x{y}x{z}"));
        match group_base(&p) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        list.list
                            .Dispatch((x - base).min(crate::indirect::PART), y, z);
                        base += crate::indirect::PART;
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
                self.sent.forget(true, param);
            }
            // SAFETY: an open list with everything set.
            _ => unsafe { list.list.Dispatch(x, y, z) },
        }
        order_compute_output(list, &p);
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, true, None);
        self.dispatched_here += 1;
    }

    /// With the pass recorder on (`crate::passrec`), before an execution of
    /// the bound pipeline (`what`: the command as recorded): what it reads
    /// is recorded, and what [`crate::passrec::after`] copies of what it
    /// writes.
    #[cfg(feature = "diagnostics")]
    pub(super) fn record_before(
        &self,
        list: &HostList,
        compute: bool,
        what: impl FnOnce() -> String,
    ) -> Option<crate::passrec::Token> {
        if !crate::passrec::on() {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let (targets, depth): (&[usize], _) = if compute {
            (&[], None)
        } else {
            (
                &self.targets,
                Some((self.depth, self.depth_state != DEPTH_READ)),
            )
        };
        crate::passrec::before(
            list,
            &p,
            what,
            || self.record_views(&p, compute),
            targets,
            depth,
        )
    }

    /// The views the tables of `p`'s stages name, as the title's records
    /// have them now: each table's entries the stage names and those it
    /// picks by a root constant (a range of several views is named by its
    /// first; a view the program reaches by a heap index it computes is not
    /// here).
    #[cfg(feature = "diagnostics")]
    pub(super) fn record_views(
        &self,
        p: &HostPipeline,
        compute: bool,
    ) -> Vec<crate::passrec::Named> {
        let roots = self.roots_ref(compute);
        let mut out = Vec::new();
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let mut entries: Vec<u32> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.is_some())
                    .map(|(k, _)| k as u32)
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    entries.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                entries.sort_unstable();
                entries.dedup();
                for k in entries.into_iter().filter(|&k| k < LIST_MOST) {
                    if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                        out.push(crate::passrec::Named {
                            stage: stage.shader.stage,
                            slot: table_plan.slot,
                            entry: k,
                            view,
                        });
                    }
                }
            }
        }
        out
    }

    /// Before a draw in a frame whose targets are dumped: the grid of
    /// pixels of its first target (`capture::probe_cells`), read now or as
    /// the draw before it on this list left it. With the draw's line in the
    /// frame's operations, for [`State::cells_after`].
    #[cfg(feature = "diagnostics")]
    pub(super) fn cells_before(&self, list: &HostList) -> Option<(u64, usize, u64)> {
        let target = *self.targets.first()?;
        let texture = crate::resource::host_made(target as This)?;
        let (on, of, slot) = CELLS_READ.with(std::cell::Cell::get);
        let before = if on == std::ptr::from_ref(list) as usize && of == target {
            slot
        } else {
            crate::capture::probe_cells(&list.list, texture)?
        };
        Some((crate::capture::last_op(), target, before))
    }

    /// After the draw [`State::cells_before`] was called for: reads the
    /// grid again and notes the two for the frame's `frame-<n>-cells.txt`.
    #[cfg(feature = "diagnostics")]
    pub(super) fn cells_after(&self, list: &HostList, before: Option<(u64, usize, u64)>) {
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        let Some((op, target, before)) = before else {
            return;
        };
        let Some(texture) = crate::resource::host_made(target as This) else {
            return;
        };
        let Some(after) = crate::capture::probe_cells(&list.list, texture) else {
            return;
        };
        crate::capture::cells_of_draw(op, target, before, after);
        CELLS_READ.with(|c| c.set((std::ptr::from_ref(list) as usize, target, after)));
    }
}

pub(crate) fn order_compute_output(list: &HostList, pipeline: &HostPipeline) {
    if let Some(wait) = pipeline
        .stages
        .first()
        .and_then(|s| crate::barriers::Wait::after_compute(&s.shader.hash))
    {
        crate::barriers::wait(list, wait);
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!("window visibility: ordered the culling dispatch's writes on the GPU")
        });
    }
}

#[cfg(test)]
mod heap_pass_tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::HeapPass;

    fn run_heap_pass(
        claimed: &AtomicU64,
        completed: &AtomicU64,
        lock: &Mutex<()>,
        frame: u64,
    ) -> bool {
        let Some(pass) = HeapPass::begin(claimed, completed, lock, frame) else {
            return false;
        };
        pass.finish();
        true
    }

    #[test]
    fn heap_pass_publishes_only_after_refresh() {
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let pass = HeapPass::begin(&claimed, &completed, &lock, 0).unwrap();
        // Another recorder can read the claim while the first is still
        // refreshing, but `completed` publishes only after.
        assert_eq!(claimed.load(Ordering::Acquire), 1);
        assert_eq!(completed.load(Ordering::Acquire), 0);
        // Descriptors-done publishes mid-pass (before the refresh tail):
        // submissions may execute against mirrored descriptors while
        // the tail still defers its copies.
        pass.publish_descriptors();
        assert!(super::DESCRIPTORS_DONE.load(Ordering::Acquire) >= 1);
        assert_eq!(completed.load(Ordering::Acquire), 0);
        pass.finish();
        assert_eq!(completed.load(Ordering::Acquire), 1);
        assert!(HeapPass::begin(&claimed, &completed, &lock, 0).is_none());
    }

    #[test]
    fn heap_pass_sibling_waits_for_completion() {
        use luna_core::LockOrPoison as _;
        use std::sync::Arc;
        use std::time::Duration;

        let completed = Arc::new(AtomicU64::new(0));
        let waiting = Arc::clone(&completed);
        let handle = std::thread::spawn(move || {
            super::wait_heap_pass(&waiting, 7, Duration::from_secs(5));
        });
        // Let the waiter register, then publish as `HeapPass::finish` does.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while super::HEAP_DONE_WAITERS.load(Ordering::SeqCst) == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for heap waiter to register"
            );
            std::thread::yield_now();
        }
        completed.fetch_max(7, Ordering::Release);
        {
            let _held = super::HEAP_DONE.0.lock_or_poison();
            super::HEAP_DONE.1.notify_all();
        }
        handle.join().unwrap();
    }

    #[test]
    fn heap_pass_wait_is_immediate_when_settled_and_bounded_when_pending() {
        use std::time::{Duration, Instant};

        let completed = AtomicU64::new(7);
        let started = Instant::now();
        super::wait_heap_pass(&completed, 7, Duration::from_secs(5));
        assert!(started.elapsed() < Duration::from_millis(100));

        let pending = AtomicU64::new(0);
        let started = Instant::now();
        super::wait_heap_pass(&pending, 7, Duration::from_millis(30));
        assert!(started.elapsed() >= Duration::from_millis(30));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn heap_pass_eight_thread_burst_admits_exactly_one_without_blocking_siblings() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Arc, Barrier};

        const THREADS: usize = 8;
        let claimed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let lock = Arc::new(Mutex::new(()));
        let start = Arc::new(Barrier::new(THREADS));
        let winners = Arc::new(AtomicUsize::new(0));
        let skipped = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let (claimed, completed, lock, start, winners, skipped) = (
                Arc::clone(&claimed),
                Arc::clone(&completed),
                Arc::clone(&lock),
                Arc::clone(&start),
                Arc::clone(&winners),
                Arc::clone(&skipped),
            );
            handles.push(std::thread::spawn(move || {
                start.wait();
                if let Some(pass) = HeapPass::begin(&claimed, &completed, &lock, 42) {
                    winners.fetch_add(1, Ordering::Relaxed);
                    // Hold `WHOLE_PASS` until every sibling has returned
                    // `None`; a sibling blocked on the lock would hang here.
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                    while skipped.load(Ordering::Acquire) < THREADS - 1 {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "timed out waiting for siblings to skip"
                        );
                        std::thread::yield_now();
                    }
                    assert_eq!(claimed.load(Ordering::Acquire), 43);
                    assert_eq!(completed.load(Ordering::Acquire), 0);
                    pass.finish();
                } else {
                    skipped.fetch_add(1, Ordering::Release);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(winners.load(Ordering::Relaxed), 1);
        assert_eq!(skipped.load(Ordering::Relaxed), THREADS - 1);
        assert_eq!(claimed.load(Ordering::Acquire), 43);
        assert_eq!(completed.load(Ordering::Acquire), 43);
    }

    #[test]
    fn heap_pass_serializes_overlapping_different_frames_and_skips_stale() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let claimed = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let lock = Arc::new(Mutex::new(()));
        let pass10 = HeapPass::begin(&claimed, &completed, &lock, 10).unwrap();
        assert_eq!(claimed.load(Ordering::Acquire), 11);
        assert_eq!(completed.load(Ordering::Acquire), 0);
        let t2_entered = Arc::new(AtomicBool::new(false));
        let t2 = {
            let (claimed, completed, lock, t2_entered) = (
                Arc::clone(&claimed),
                Arc::clone(&completed),
                Arc::clone(&lock),
                Arc::clone(&t2_entered),
            );
            std::thread::spawn(move || {
                let pass11 = HeapPass::begin(&claimed, &completed, &lock, 11).unwrap();
                assert_eq!(completed.load(Ordering::Acquire), 11);
                t2_entered.store(true, Ordering::Release);
                pass11.finish();
            })
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while claimed.load(Ordering::Acquire) < 12 {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for frame 11 to claim"
            );
            std::thread::yield_now();
        }
        assert!(HeapPass::begin(&claimed, &completed, &lock, 10).is_none());
        assert!(HeapPass::begin(&claimed, &completed, &lock, 11).is_none());
        assert!(!t2_entered.load(Ordering::Acquire));
        pass10.finish();
        t2.join().unwrap();
        assert!(t2_entered.load(Ordering::Acquire));
        assert_eq!(completed.load(Ordering::Acquire), 12);
        // A delayed earlier frame reaching the lock after a newer frame
        // completed is skipped without regressing `completed`.
        let stale_claimed = AtomicU64::new(10);
        let stale_completed = AtomicU64::new(12);
        let stale_lock = Mutex::new(());
        assert!(HeapPass::begin(&stale_claimed, &stale_completed, &stale_lock, 10).is_none());
        assert_eq!(stale_completed.load(Ordering::Acquire), 12);
    }

    #[test]
    fn heap_pass_frame_gate_rejects_out_of_order_and_duplicate_frames() {
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let frames = [0u64, 0, 11, 10, 11, 12];
        let admitted: Vec<bool> = frames
            .iter()
            .map(|&f| run_heap_pass(&claimed, &completed, &lock, f))
            .collect();
        assert_eq!(admitted, vec![true, false, true, false, false, true]);
        assert_eq!(claimed.load(Ordering::Relaxed), 13);
        assert_eq!(completed.load(Ordering::Relaxed), 13);

        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 2));
        assert_eq!(claimed.load(Ordering::Acquire), u64::MAX - 1);
        assert_eq!(completed.load(Ordering::Acquire), u64::MAX - 1);
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 1));
        assert_eq!(claimed.load(Ordering::Acquire), u64::MAX);
        assert_eq!(completed.load(Ordering::Acquire), u64::MAX);
        assert!(!run_heap_pass(&claimed, &completed, &lock, u64::MAX));
        assert!(!run_heap_pass(&claimed, &completed, &lock, 0));
    }

    #[test]
    fn heap_pass_fast_path_and_gate_agree_at_saturation() {
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let fast_path = |frame: u64| claimed.load(Ordering::Acquire) >= frame.saturating_add(1);

        assert!(!fast_path(u64::MAX - 2));
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX - 2));
        assert!(fast_path(u64::MAX - 2));

        // Both recorders miss the fast path. By the time the earlier frame
        // tries to claim, the later frame has already claimed and finished.
        assert!(!fast_path(u64::MAX - 1));
        assert!(!fast_path(u64::MAX));
        assert!(run_heap_pass(&claimed, &completed, &lock, u64::MAX));
        assert!(!run_heap_pass(&claimed, &completed, &lock, u64::MAX - 1));

        assert!(fast_path(u64::MAX - 2));
        assert!(fast_path(u64::MAX - 1));
        assert!(fast_path(u64::MAX));
    }

    #[test]
    fn wait_heap_stamp_on_skips_zero_and_wakes_on_publish_descriptors_before_finish() {
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        // Stamp 0 is a no-op even when `done` is 0.
        let done = Arc::new(AtomicU64::new(0));
        let start = Instant::now();
        super::wait_heap_stamp_on(&done, 0, Duration::from_secs(5));
        assert!(start.elapsed() < Duration::from_millis(50));

        // `publish_descriptors` wakes a `wait_heap_stamp_on` waiter before `finish()` runs.
        let claimed = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let lock = Mutex::new(());
        let pass = HeapPass::begin_on(&claimed, &completed, &done, &lock, 9).expect("frame 9");
        assert_eq!(done.load(Ordering::Acquire), 0);
        let waiter_done = Arc::clone(&done);
        let waiter = std::thread::spawn(move || {
            super::wait_heap_stamp_on(&waiter_done, 10, Duration::from_secs(5));
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while super::HEAP_DONE_WAITERS.load(Ordering::SeqCst) == 0 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for submit waiter"
            );
            std::thread::yield_now();
        }
        pass.publish_descriptors();
        assert_eq!(done.load(Ordering::Acquire), 10);
        assert_eq!(completed.load(Ordering::Acquire), 0);
        waiter.join().unwrap();
        pass.finish();
        assert_eq!(completed.load(Ordering::Acquire), 10);
    }
}
