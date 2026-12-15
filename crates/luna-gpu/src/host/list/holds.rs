use super::batch::*;
use super::cardwork::*;
use super::*;

impl HostList {
    /// The list uses the buffer object `object` (`crate::bufobj`) while a
    /// write lock on it is open: noted once per object, and counted.
    /// Whether this was the list's first such use of it.
    pub(crate) fn note_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        let mut d = self.deferred();
        if d.open_uses
            .iter()
            .any(|o| std::sync::Arc::ptr_eq(o, object))
        {
            return false;
        }
        d.open_uses.push(object.clone());
        self.mark_sparse(LIST_SPARSE_OPEN_USES, Ordering::Release);
        drop(d);
        #[cfg(feature = "diagnostics")]
        crate::bufobj::used_open(object);
        true
    }

    /// Diagnostics (the repeat check): whether the list noted a use of
    /// `object` under an open write lock ([`HostList::note_open_use`]) not
    /// yet taken.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn noted_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        self.deferred()
            .open_uses
            .iter()
            .any(|o| std::sync::Arc::ptr_eq(o, object))
    }

    /// The buffer objects noted by [`HostList::note_open_use`] since the
    /// reset, taken (at the list's submission).
    pub(crate) fn take_open_uses(&self) -> Vec<std::sync::Arc<crate::bufobj::Object>> {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_OPEN_USES == 0 {
            return Vec::new();
        }
        if self
            .sparse_flags
            .fetch_and(!LIST_SPARSE_OPEN_USES, Ordering::Acquire)
            & LIST_SPARSE_OPEN_USES
            == 0
        {
            return Vec::new();
        }
        std::mem::take(&mut self.deferred().open_uses)
    }

    /// What the list's refreshes are at: its number and how often
    /// `refreshed` was emptied since. While the key is the same, a refresh
    /// the list asked for is in `refreshed`.
    pub(crate) fn refresh_key(&self) -> (u64, u64) {
        (self.id(), self.refresh_epoch.load(Ordering::Relaxed))
    }

    /// Diagnostics (the repeat check): whether the list asked a refresh of
    /// `len` bytes at `address` of `shadow` since `refreshed` was last
    /// emptied.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) -> bool {
        self.deferred()
            .refreshed
            .contains(&(std::sync::Arc::as_ptr(shadow) as usize, address, len))
    }

    /// Holds host copy `shadow` (one whose card buffer is the layer's,
    /// `crate::shadow::Shadow::only_held`) until the list is reset, once
    /// however often it is asked: the copy holds its buffer, and the
    /// submission's plan counts it as read by the list. Whether this was
    /// the list's first hold of it. A copy asked again while it is at its
    /// place in `held_lately` takes no lock (a table's entries ask once per
    /// list and view, `crate::draw`'s `Seen`; root views, vertex buffers
    /// and the heap pass ask at their every use).
    pub(crate) fn hold_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        // (A copy is its own line of memory at least: the bits above 6.)
        let lately = &self.held_lately[(copy >> 6) % HELD_LATELY];
        let first = if lately.load(Ordering::Relaxed) == copy {
            false
        } else {
            let mut deferred = self.deferred();
            let first = match deferred.copies_held.entry(copy) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(shadow.clone());
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            };
            lately.store(copy, Ordering::Relaxed);
            first
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            drawstat::add(
                if first {
                    drawstat::COPIES_HELD
                } else {
                    drawstat::COPIES_HELD_AGAIN
                },
                1,
            );
        }
        first
    }

    /// Diagnostics (the repeat check): whether the list holds `shadow`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.deferred()
            .copies_held
            .contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        let mut deferred = self.deferred();
        // Once per list: a pipeline and its root signature are named at
        // every change of pipeline, and one hold keeps them.
        if deferred.kept_ids.insert(object.as_raw() as usize)
            && let Ok(object) = object.cast::<windows::core::IUnknown>()
        {
            deferred.kept.push(object);
        }
    }

    #[cfg(test)]
    pub(crate) fn kept_for_test(&self, object: &impl Interface) -> bool {
        self.deferred()
            .kept_ids
            .contains(&(object.as_raw() as usize))
    }

    /// Keeps two objects alive until the list is reset under a single lock.
    pub(crate) fn keep_pair(&self, a: &impl Interface, b: &impl Interface) {
        let mut deferred = self.deferred();
        if deferred.kept_ids.insert(a.as_raw() as usize)
            && let Ok(obj) = a.cast::<windows::core::IUnknown>()
        {
            deferred.kept.push(obj);
        }
        if deferred.kept_ids.insert(b.as_raw() as usize)
            && let Ok(obj) = b.cast::<windows::core::IUnknown>()
        {
            deferred.kept.push(obj);
        }
    }

    /// Whether this is the list's first sight of `id` since its reset: the
    /// address of a thing alive that the list then holds as one
    /// ([`HostList::hold`]), among the objects' own ([`HostList::keep`]).
    pub(crate) fn first(&self, id: usize) -> bool {
        self.deferred().kept_ids.insert(id)
    }

    /// Keeps `thing` until the list is reset (after it has run, or without
    /// running).
    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.deferred().held.push(thing);
    }

    /// The title's occlusion queries on the list (`crate::query`).
    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    /// The list's number since its last reset ([`HostList::id`]).
    pub(crate) fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }

    /// What `crate::barriers` keeps of the list's draws and barrier calls.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> std::sync::MutexGuard<'_, crate::barriers::Marks> {
        self.barrier_marks.lock_or_poison()
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// The heap-pass frame stamp this list recorded against while the pass
    /// was mirroring (0 when it never did, or the winner ran it here).
    pub(crate) fn heap_stamp(&self) -> u64 {
        self.heap_stamp.load(Ordering::Relaxed)
    }

    /// Notes `stamp` for [`Host::submit`]'s heap-pass wait (the highest
    /// stamp a list recorded against wins).
    pub(crate) fn mark_heap_stamp(&self, stamp: u64) {
        self.heap_stamp.fetch_max(stamp, Ordering::Relaxed);
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// As [`HostList::defer_host`], recording the title-memory range
    /// `[src, src + len)` read by `work` so late-wait / relay waits for
    /// in-flight writes to that range.
    pub(crate) fn defer_host_read(
        &self,
        src: *const u8,
        len: usize,
        work: impl Fn() + Send + 'static,
    ) {
        self.deferred()
            .copies
            .push(Step::HostRead(src as usize, len, Box::new(work)));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    /// Runs deferred host steps on this list and returns whether `deferred`
    /// contained any queued work (checked before `at_close.run(false)` clears
    /// close-time fills).
    pub(crate) fn run_deferred(&self, batch: &mut Batch) -> bool {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let _zone = luna_tracy::zone!("steps of a list");
        #[cfg(feature = "diagnostics")]
        crate::texlevels::submitted(std::ptr::from_ref(self) as usize, started());
        let (had_deferred, has_copies) = {
            let mut deferred = self.deferred();
            let has_copies = !deferred.copies.is_empty();
            let had_work = has_copies
                || !(deferred.uploads.is_empty()
                    && deferred.kept.is_empty()
                    && deferred.copies_held.is_empty()
                    && deferred.held.is_empty()
                    && deferred.textures.is_empty()
                    && deferred.writes.is_empty()
                    && deferred.backs.is_empty()
                    && deferred.at_close.is_empty());
            // Fills held for a close that did not come; with the check,
            // those done at the close against their sources now.
            deferred.at_close.run(false);
            #[cfg(feature = "diagnostics")]
            deferred.at_close.check();
            // Diagnostics: the constants read in the heap view, as a fill
            // done now would copy them.
            #[cfg(feature = "diagnostics")]
            deferred.heap_constants.take();
            // Diagnostics, with the fed heap's check: what the list reads in
            // the fed heap against what went up, before this submission's
            // copies are sent.
            #[cfg(feature = "diagnostics")]
            deferred.fed_reads.check();
            (had_work, has_copies)
        };
        // Diagnostics: the pass recorder's executions on the list get their
        // submission (`crate::passrec`).
        #[cfg(feature = "diagnostics")]
        crate::passrec::submitted(self);
        let prev_card = self.sparse_flags.fetch_and(
            !(LIST_SPARSE_CARD_DECLARED | LIST_SPARSE_CARD_CLOSED),
            Ordering::Relaxed,
        );
        if prev_card & LIST_SPARSE_CARD_DECLARED != 0 {
            self.card_declared.lock_or_poison().clear();
        }
        if prev_card & LIST_SPARSE_CARD_CLOSED != 0 {
            self.card_closed.lock_or_poison().clear();
        }
        if !has_copies {
            return had_deferred;
        }
        let has_planned = PLANNED.with(|p| !p.borrow().is_empty());
        for step in &self.deferred().copies {
            // The profiler's zone of the step, by kind (fine zones).
            let _zone = if luna_tracy::fine() {
                use luna_tracy::location as at;
                luna_tracy::Zone::at(match step {
                    Step::Copy(..) => at!("step: title buffer copy"),
                    Step::Fill(..) => at!("step: fill of upload memory"),
                    Step::Refresh(..) => at!("step: refresh"),
                    Step::Exact(..) => at!("step: exact refresh"),
                    Step::Run(_) => at!("step: work that may write title memory"),
                    Step::Host(_) | Step::HostRead(..) => at!("step: host work"),
                    Step::GpuWrite(..) => at!("step: shader writes declared"),
                })
            } else {
                luna_tracy::Zone::off()
            };
            // Timed only where it is counted (the CPU's copies, fills and
            // steps of ours): most steps are refreshes and shader-write
            // declarations, 14,000 a frame, and a clock read each was part
            // of a run's 2.3% of the submitting thread in the clock.
            let started = matches!(
                step,
                Step::Copy(..) | Step::Fill(..) | Step::Run(_) | Step::Host(_) | Step::HostRead(..)
            )
            .then(std::time::Instant::now);
            let since = || started.map_or(0, |s| s.elapsed().as_nanos() as u64);
            // A copy step's flush of the pending refreshes (`Batch::flush`),
            // which counts its own time: left out of the step's.
            let mut flushed = 0;
            let copied = match step {
                &Step::Copy(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, behind the flights ([`copy_late`]).
                    if has_planned
                        && let Some((source, dest, extra)) = PLANNED.with(|p| {
                            match p.borrow().get(&(step as *const Step as usize)) {
                                Some(Planned::Copy(a, b, _, _, extra)) => {
                                    Some((a.clone(), b.clone(), extra.clone()))
                                }
                                _ => None,
                            }
                        })
                    {
                        self.copy_on_card(&source, &dest, dst, src, len, batch);
                        CARD_ORDER[0].fetch_add(1, Ordering::Relaxed);
                        CARD_ORDER[1].fetch_add(len as u64, Ordering::Relaxed);
                        // Other copies over the destination's bytes that the
                        // submission refreshes after the copy: the same.
                        for (other, a, b) in &extra {
                            self.copy_on_card(&source, other, *a, src + (a - dst), b - a, batch);
                            CARD_ORDER[8].fetch_add(1, Ordering::Relaxed);
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    let flush = std::time::Instant::now();
                    batch.title_written();
                    flushed = flush.elapsed().as_nanos() as u64;
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    len
                }
                &Step::Fill(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, in the list's prelude ([`fill_late`]).
                    if has_planned
                        && let Some((shadow, chunk, at, from)) = PLANNED.with(|p| {
                            match p.borrow().get(&(step as *const Step as usize)) {
                                Some(Planned::Fill(shadow, chunk, at, from, ..)) => {
                                    Some((shadow.clone(), chunk.clone(), *at, *from))
                                }
                                _ => None,
                            }
                        })
                    {
                        // The title's bytes there first (the refresh leaves
                        // what the shaders are writing alone); they go up
                        // ahead of the lists.
                        batch.add(&shadow, src, len, Ask::sized(Who::Fill, len as u64));
                        let mut fills = self.card_fills.lock_or_poison();
                        fills.push((chunk, at, shadow, from, len as u64));
                        self.mark_sparse(LIST_SPARSE_CARD_FILLS, Ordering::Release);
                        drop(fills);
                        FILL_LATE[0].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[4].fetch_add(len as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    // Its source in place where views the runtime mapped
                    // show it (`crate::safecopy::read`).
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    len
                }
                Step::Refresh(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    // What other copies' shaders write there, from them on
                    // the card behind the flights ([`refresh_late`]): those
                    // bytes closed to this copy's refreshes first (the
                    // refresh leaves them as they are), until this flight
                    // lands.
                    if has_planned {
                        PLANNED.with(|p| {
                            if let Some(Planned::Refresh(pieces)) =
                                p.borrow().get(&(step as *const Step as usize))
                            {
                                for (source, a, b) in pieces {
                                    if let (Some(from), Some(to)) =
                                        (source.offset_in(*a as u64), shadow.offset_in(*a as u64))
                                    {
                                        {
                                            let _phase = crate::vmcalls::enter(
                                                crate::vmcalls::Phase::Declare,
                                            );
                                            shadow.closing(*a, b - a);
                                        }
                                        self.card_closed.lock_or_poison().push((
                                            shadow.clone(),
                                            *a,
                                            b - a,
                                            source.clone(),
                                        ));
                                        self.mark_sparse(
                                            LIST_SPARSE_CARD_CLOSED,
                                            Ordering::Relaxed,
                                        );
                                        CARD_COPIES.with(|c| {
                                            c.borrow_mut().push(CardCopy {
                                                src: source.clone(),
                                                from,
                                                dst: shadow.clone(),
                                                to,
                                                len: (b - a) as u64,
                                            })
                                        });
                                        CARD_ORDER[4].fetch_add((b - a) as u64, Ordering::Relaxed);
                                    }
                                }
                                CARD_ORDER[3].fetch_add(1, Ordering::Relaxed);
                                if !shadow.carded() {
                                    CARD_ORDER[9].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        });
                    }
                    batch.add(shadow, *address, *len, *ask);
                    continue;
                }
                Step::Exact(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add_exact(shadow, *address, *len, *ask);
                    continue;
                }
                Step::Run(work) | Step::Host(work) | Step::HostRead(_, _, work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    let phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    work();
                    drop(phase);
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, since() / 1_000);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    if batch.has(shadow) {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RefreshOne);
                        batch.flush_one(shadow);
                    }
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
            };
            PREPARING[0].fetch_add(since().saturating_sub(flushed), Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
        had_deferred
    }
}
