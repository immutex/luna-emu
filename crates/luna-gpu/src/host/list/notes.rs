use super::cardwork::*;
use super::deferred::*;
use super::*;

impl HostList {
    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock_or_poison().len() as u32;
            if let Some((heap, _)) = self.stamps()
                && at < STAMPS - 1
            {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            self.marker(what, range);
            crate::copystat::add(
                crate::copystat::C::NoteNs,
                started.elapsed().as_nanos() as u64,
            );
        }
    }

    /// In a build without diagnostics, with device-removed data on: notes
    /// the program the title's draw or dispatch about to be recorded runs
    /// (`what`: its kind and the pipeline's name), as [`HostList::note_op`]
    /// notes the whole command in a diagnostics build. Called where that
    /// is, so the report reads the two alike; with nothing else noted, a
    /// command of the layer's own has no marker before it.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn note_program(&self, what: impl FnOnce() -> String) {
        if dred_markers_on() {
            self.marker(what(), None);
        }
    }

    /// A marker command with `what` as its text, and the text kept in the
    /// order recorded: the runtime's history of a list has the marker
    /// commands and not their texts, so the k-th marker is the k-th note.
    pub(crate) fn marker(&self, what: String, range: Option<(u64, u64)>) {
        let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
        const UNICODE: u32 = 0;
        // SAFETY: an open list; the marker is copied when recorded.
        unsafe {
            self.list
                .SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
        };
        self.notes.lock_or_poison().push((what, range));
        self.mark_sparse(LIST_SPARSE_NOTES, Ordering::Relaxed);
    }

    /// Records a title PIX `SetMarker` with UTF-16LE NUL-terminated `name`.
    /// Under `LARP_D3D12_DRED`, keeps `notes` (and timestamp stamps) aligned
    /// with D3D12's `D3D12_AUTO_BREADCRUMB_OP_SETMARKER` breadcrumb history.
    pub(crate) fn pix_set_marker(&self, name: &str) {
        let notes = dred_on().then(|| self.notes.lock_or_poison());
        let text = if let Some(_notes) = notes.as_ref() {
            #[cfg(feature = "diagnostics")]
            {
                let at = _notes.len() as u32;
                if let Some((heap, _)) = self.stamps()
                    && at < STAMPS - 1
                {
                    // SAFETY: an open list and our query heap.
                    unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
                }
            }
            std::borrow::Cow::Owned(format!("pix: {name}"))
        } else {
            std::borrow::Cow::Borrowed(name)
        };
        crate::pix::with_utf16_nul(&text, |wide| {
            // SAFETY: an open host list; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                self.list.SetMarker(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
        if let Some(mut notes) = notes {
            notes.push((text.into_owned(), None));
            self.mark_sparse(LIST_SPARSE_NOTES, Ordering::Relaxed);
        }
    }

    /// Records a title PIX `BeginEvent` with UTF-16LE NUL-terminated `name`.
    pub(crate) fn pix_begin_event(&self, name: &str) {
        crate::pix::with_utf16_nul(name, |wide| {
            // SAFETY: an open host list; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                self.list.BeginEvent(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
        self.pix_depth.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a matching PIX `EndEvent` if an open PIX `BeginEvent` exists on this list.
    pub(crate) fn pix_end_event(&self) {
        if self
            .pix_depth
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |d| d.checked_sub(1))
            .is_ok()
        {
            // SAFETY: an open host list with a matching open BeginEvent on this list.
            unsafe { self.list.EndEvent() };
        }
    }

    #[cfg(test)]
    pub(crate) fn pix_depth(&self) -> u32 {
        self.pix_depth.load(Ordering::Relaxed)
    }

    /// A submission takes this host list for a title list holding `repeat`.
    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits =
            u8::from(repeat.syncs) | (u8::from(repeat.again) << 1) | (u8::from(repeat.worked) << 2);
        self.repeat.store(bits, Ordering::Relaxed);
    }

    /// What [`HostList::mark`] was told.
    pub(crate) fn repeat(&self) -> Repeat {
        let bits = self.repeat.load(Ordering::Relaxed);
        Repeat {
            syncs: bits & 1 != 0,
            again: bits & 2 != 0,
            worked: bits & 4 != 0,
        }
    }

    /// A hudless copy of the colour without the interface was recorded into the list
    /// (`crate::hudless` `before_target_draw`): its id, taken at the submission.
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The hudless copy the list recorded, if any.
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    /// Marks this host list as title-owned so `Host::submit` may skip it when untouched.
    pub(crate) fn mark_title(&mut self) {
        self.title = true;
    }

    /// Whether this host list is owned by a title command list (`crate::list`).
    pub(crate) fn is_title(&self) -> bool {
        self.title
    }

    /// Notes that a buffer or global barrier was recorded on this list.
    pub(crate) fn noted_barrier(&self) {
        self.has_barrier.store(true, Ordering::Relaxed);
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or name a texture), no barrier
    /// of a texture, no bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        let sparse = self.sparse_flags.load(Ordering::Acquire);
        if sparse & LIST_SPARSE_NAMED != 0 {
            return false;
        }
        if sparse & LIST_SPARSE_DEFERRED != 0 {
            let deferred = self.deferred.lock_or_poison();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty())
            {
                return false;
            }
        }
        true
    }

    /// Whether nothing recorded since the list was opened does any work
    /// (see [`HostList::untouched`]), and no buffer or global barrier or
    /// occlusion query was recorded either: the list may be left out of its
    /// submission. Checked in [`Host::submit`] alongside `had_deferred` from
    /// [`HostList::run_deferred`] to avoid re-locking `self.deferred` after
    /// `at_close.run(false)`.
    pub(crate) fn skippable_after_steps(&self) -> bool {
        !self.has_barrier.load(Ordering::Relaxed)
            && !self.queries.has_work()
            && self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_NAMED == 0
    }

    /// Notes a pipeline the list binds (only when DRED or diagnostics are enabled).
    pub(crate) fn used_pipeline(&self, name: &str) {
        if !cfg!(feature = "diagnostics") && !dred_on() {
            return;
        }
        let mut pipelines = self.pipelines.lock_or_poison();
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
            self.mark_sparse(LIST_SPARSE_PIPELINES, Ordering::Relaxed);
        }
    }

    pub(crate) fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.mark_sparse(LIST_SPARSE_DEFERRED, Ordering::Release);
        self.deferred.lock_or_poison()
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    ///
    /// Each copy is done at submission through the kernel, which reports a
    /// page that is not there instead of faulting (`copy_mapped`), tells
    /// the write watch and the guards, and ends the refreshes gathered so
    /// far: a call into the kernel for some 480 bytes, 14,042 times a frame
    /// in one run (6.8 MB; "moves 19 ms" with the refreshes' own reads).
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len, from));
        deferred.refreshed.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }
}
