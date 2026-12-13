use super::cardmem::*;
use super::*;

impl super::Shadow {
    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _zone = luna_tracy::zone_fine!("mirror: bring a range up to date");
        // Memory the GPU owns: the copy holds its bytes.
        if self.owned {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock_or_poison()
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        busy.sort_unstable();
        // The gaps around busy ranges, collected once and reused by every
        // diagnostic and the finals path below — and collected only where
        // one of them needs it: with nothing busy, nothing final there and
        // no diagnostic asking, the range goes up whole with no allocation.
        #[cfg(feature = "diagnostics")]
        let askwhy = !busy.is_empty() && crate::askwhy::on();
        #[cfg(feature = "diagnostics")]
        let wc = crate::regions::meets_wc_heap(from, to - from);
        let fin = crate::finals::touches(from, to);
        #[cfg(feature = "diagnostics")]
        let need_gaps = !busy.is_empty() || askwhy || wc || fin;
        #[cfg(not(feature = "diagnostics"))]
        let need_gaps = !busy.is_empty() || fin;
        let gaps: Vec<(usize, usize)> = if need_gaps {
            crate::regions::gaps(from, to, &busy).collect()
        } else {
            Vec::new()
        };
        // Diagnostics: the bytes left alone under shader writes
        // (`crate::askwhy`).
        #[cfg(feature = "diagnostics")]
        if askwhy {
            let left: usize = gaps.iter().map(|r| r.1 - r.0).sum();
            crate::askwhy::busy(to - from - left);
        }
        // Diagnostics: the write-combined heap's bytes asked about, by
        // class (`crate::wcheap`).
        #[cfg(feature = "diagnostics")]
        if wc {
            crate::wcheap::refresh(&self.held, &gaps);
        }
        // Final ranges there (`crate::finals`): taken once per generation,
        // never asked about; the rest as below.
        if fin && let Some(bytes) = self.update_final(&gaps) {
            return bytes;
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps above, each as
            // below (in the world most submissions have such ranges;
            // copying the gaps whole cost ~1 s per frame).
            #[cfg(feature = "diagnostics")]
            {
                GAPS[0].fetch_add(1, Ordering::Relaxed);
                GAPS[1].fetch_add(gaps.len() as u64, Ordering::Relaxed);
            }
            return gaps.into_iter().map(|(a, e)| self.update_free(a, e)).sum();
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `gaps` (in order, apart; where no shader
    /// writes) when final ranges lie there (`crate::finals::refresh`):
    /// their parts the copy does not hold at their generation are copied,
    /// the others left alone with nothing asked, and the rest of each gap
    /// is brought up to date as
    /// [`Shadow::update_free`] does ([`Shadow::update_pieces`]). `None`
    /// (nothing done) if no final range meets a gap.
    pub(super) fn update_final(&self, gaps: &[(usize, usize)]) -> Option<usize> {
        let mut any = false;
        let mut bytes = 0;
        // The parts outside final ranges, each with its gap.
        let mut pieces: Vec<(usize, usize, (usize, usize))> = Vec::new();
        for &(from, to) in gaps {
            let once = |a: usize, b: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            match crate::finals::refresh(&self.held, from, to, crate::finals::Path::Refresh, once) {
                Some((plain, copied)) => {
                    any = true;
                    bytes += copied;
                    pieces.extend(plain.into_iter().map(|(a, b)| (a, b, (from, to))));
                }
                None => pieces.push((from, to, (from, to))),
            }
        }
        if !any {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            let all: usize = gaps.iter().map(|g| g.1 - g.0).sum();
            let plain: usize = pieces.iter().map(|p| p.1 - p.0).sum();
            crate::askwhy::finals(all - plain);
        }
        Some(bytes + self.update_pieces(&pieces))
    }

    /// Brings `pieces` (in order, apart; each with the gap of
    /// [`Shadow::update`] it lies in) up to date as [`Shadow::update_free`]
    /// does, where the rest of their gaps is final ranges just brought up
    /// to date. The pieces of a gap whose pages meet are one asking of the
    /// write watch or the guards; a final range that covers a whole page
    /// between two pieces splits them, and its pages are not asked about. A
    /// page is noted copied if its gap holds all of it that is in the copy:
    /// the bytes of it outside the pieces are final and in the copy.
    pub(super) fn update_pieces(&self, pieces: &[(usize, usize, (usize, usize))]) -> usize {
        let mut bytes = 0;
        let mut i = 0;
        while i < pieces.len() {
            let span = pieces[i].2;
            let mut k = i + 1;
            while k < pieces.len()
                && pieces[k].2 == span
                && pieces[k].0 / PAGE <= (pieces[k - 1].1 - 1) / PAGE + 1
            {
                k += 1;
            }
            let group: Vec<(usize, usize)> = pieces[i..k].iter().map(|&(a, b, _)| (a, b)).collect();
            i = k;
            let (first, last) = (group[0].0, group[group.len() - 1].1);
            if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
                #[cfg(feature = "diagnostics")]
                let asking = std::time::Instant::now();
                let mut written = WATCH_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
                let found = crate::watch::writes_into(first, last, &mut written);
                if let Some(now) = found {
                    self.watched.store(1, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::watch::observe(first, last);
                        let us = asking.elapsed().as_micros() as u64;
                        crate::regions::asked(first, us);
                        crate::askwhy::asked(first, last, us);
                    }
                    let copied = self.copy_stale_pieces(&group, span, now, &written);
                    WATCH_SCRATCH.with(|s| *s.borrow_mut() = written);
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let asked: usize = group.iter().map(|r| r.1 - r.0).sum();
                        add(C::Checked, asked as u64);
                        add(C::Unchanged, asked.saturating_sub(copied) as u64);
                    }
                    bytes += copied;
                    continue;
                }
                WATCH_SCRATCH.with(|s| *s.borrow_mut() = written);
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            // Not watched (or nothing asked): copied whole.
            bytes += group
                .iter()
                .map(|&(a, b)| self.update_free(a, b))
                .sum::<usize>();
        }
        bytes
    }

    /// [`Shadow::copy_stale`] of the pieces of one asking (in order, apart,
    /// in the gap `span`): which pages are stale is decided for all of
    /// them before any page is noted, so a page two pieces share is copied
    /// in both; a page is noted copied at `now` if `span` holds all of it
    /// that is in the copy.
    pub(super) fn copy_stale_pieces(
        &self,
        pieces: &[(usize, usize)],
        span: (usize, usize),
        now: u64,
        written: &[(usize, u64)],
    ) -> usize {
        let base = self.start as usize / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let first = pieces[0].0 / PAGE;
        let last = (pieces[pieces.len() - 1].1 - 1) / PAGE;
        // Stage 1: decide stale pages and the pages to stamp under the
        // lock (predicates verbatim), then copy with it let go and stamp
        // after. Stage-2 hole, noted only: a write landing between the
        // decide and the copy is copied here and stamped at `now`, which
        // predates it — its next asking numbers it later, so it is copied
        // again then; two askings racing here both copy, and the stamp's
        // `max` never regresses either.
        let mut stamp_pages: Vec<usize> = Vec::new();
        let stale: Vec<Option<bool>> = {
            let copied = self.copied.lock_or_poison();
            let mut writes = written.iter().skip_while(|&&(p, _)| p < first).peekable();
            // Per page of the pieces: stale, and why.
            let mut stale: Vec<Option<bool>> = Vec::with_capacity(last + 1 - first);
            for page in first..=last {
                let write = match writes.peek() {
                    Some(&&(p, w)) if p == page => {
                        writes.next();
                        w
                    }
                    _ => 0,
                };
                let at = copied[page - base];
                if at == 0 || write > at {
                    stale.push(Some(at == 0));
                    if (page * PAGE).max(start) >= span.0
                        && ((page + 1) * PAGE).min(end) <= span.1
                    {
                        stamp_pages.push(page);
                    }
                } else {
                    stale.push(None);
                }
            }
            stale
        };
        debug_assert!(
            stamp_pages
                .iter()
                .all(|&p| stale[p - first].is_some()),
            "only stale pages are stamped"
        );
        let mut bytes = 0;
        for &(a, b) in pieces {
            let mut run: Option<usize> = None;
            let (lo, hi) = (a / PAGE, (b - 1) / PAGE);
            for page in lo..=hi + 1 {
                let is_stale = page <= hi && stale[page - first].is_some();
                #[cfg(feature = "diagnostics")]
                if let Some(Some(never)) = (page <= hi).then(|| stale[page - first]) {
                    let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                    crate::regions::why(
                        x,
                        y,
                        if never {
                            crate::regions::Why::First
                        } else {
                            crate::regions::Why::Written
                        },
                    );
                    crate::askwhy::said(y - x);
                }
                if is_stale {
                    run.get_or_insert(page);
                } else if let Some(r) = run.take() {
                    bytes += self.copy((r * PAGE).max(a), (page * PAGE).min(b));
                }
            }
        }
        // Stamp after the copies, never regressing a page another asking
        // stamped meanwhile.
        if !stamp_pages.is_empty() {
            let mut copied = self.copied.lock_or_poison();
            for page in stamp_pages {
                let at = &mut copied[page - base];
                *at = (*at).max(now);
            }
        }
        bytes
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    pub(super) fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            let mut written = WATCH_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
            let found = crate::watch::writes_into(from, to, &mut written);
            if let Some(now) = found {
                self.watched.store(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::watch::observe(from, to);
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let copied = self.copy_stale(from, to, now, &written);
                WATCH_SCRATCH.with(|s| *s.borrow_mut() = written);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            WATCH_SCRATCH.with(|s| *s.borrow_mut() = written);
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::askwhy::whole(to - from);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::regions::why(from, to, crate::regions::Why::Unwatched);
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    pub(super) fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
    ) -> usize {
        let base = self.start as usize / PAGE;
        let last = (to - 1) / PAGE;
        // Stage 1, as in [`copy_stale_pieces`]: decide the stale runs and
        // the pages to stamp under the lock, copy with it let go, stamp
        // after. The stage-2 hole there applies here too.
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut stamp_pages: Vec<usize> = Vec::new();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        {
            let copied = self.copied.lock_or_poison();
            let mut writes = written.iter().peekable();
            let mut run: Option<usize> = None;
            for page in from / PAGE..=last {
                let write = match writes.peek() {
                    Some(&&(p, w)) if p == page => {
                        writes.next();
                        w
                    }
                    _ => 0,
                };
                let at = copied[page - base];
                if at == 0 || write > at {
                    #[cfg(feature = "diagnostics")]
                    {
                        let (x, y) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                        crate::regions::why(
                            x,
                            y,
                            if at == 0 {
                                crate::regions::Why::First
                            } else {
                                crate::regions::Why::Written
                            },
                        );
                        crate::askwhy::said(y - x);
                    }
                    // A page only partly in the range is copied in part: it
                    // stays unstamped for the rest.
                    if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                        stamp_pages.push(page);
                    }
                    run.get_or_insert(page);
                } else if let Some(first) = run.take() {
                    runs.push((first, page));
                }
            }
            // Cut to the range: next to it shaders may be writing the copy.
            if let Some(first) = run {
                runs.push((first, last + 1));
            }
        }
        debug_assert!(
            stamp_pages
                .iter()
                .all(|&p| runs.iter().any(|&(a, b)| a <= p && p < b)),
            "only stale pages are stamped"
        );
        let mut bytes = 0;
        for (first, page) in runs {
            bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
        }
        if !stamp_pages.is_empty() {
            let mut copied = self.copied.lock_or_poison();
            for page in stamp_pages {
                let at = &mut copied[page - base];
                *at = (*at).max(now);
            }
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    pub(super) fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        // Parts now inside a taken buffer that is not this copy's own
        // (at an upscaler level change's frame reset, DLSS took buffers over
        // parts of this range): the title bytes there are not this buffer's
        // GPU bytes, and copying them in (then merging them back over the
        // taken buffer's mirror) corrupts both. Those parts are put to 0
        // in the copy instead of left at the bytes that were there before
        // the take: views made before the take still read this copy, and
        // the stale bytes there (the recycled contents of the memory the
        // taken buffer was made over) fed them garbage — dispatch counts
        // among it — for as long as they were read (a DLSS level change
        // left a frame at 180-330 ms of GPU work that way). The parts
        // outside taken buffers are copied as usual.
        let foreign: Vec<(usize, usize)> = if !self.fed && self.uploaded.is_none() {
            crate::regions::foreign_taken_parts(
                from,
                to,
                &crate::regions::taken_ranges_meeting(from, to - from),
                start,
            )
        } else {
            Vec::new()
        };
        if !foreign.is_empty() && !self.data.is_null() && !self.owned {
            for &(a, b) in &foreign {
                // SAFETY: [a, b) lies in [from, to), inside the mapping.
                unsafe { std::ptr::write_bytes(self.data.add(a - start), 0, b - a) };
                self.card_changed(a - start, b - start);
            }
            if self.mapped {
                wc_sfence();
            }
        }
        let gaps: Vec<(usize, usize)> = if foreign.is_empty() {
            vec![(from, to)]
        } else {
            crate::regions::gaps(from, to, &foreign).collect()
        };
        let mut copied = 0;
        for (a, b) in gaps {
            #[cfg(feature = "diagnostics")]
            crate::regions::read(a, b);
            // SAFETY: inside the mapping (`a..b` within the buffer).
            let at = unsafe { self.data.add(a - start) };
            crate::host::copy_mapped(at, a as *const u8, b - a, false);
            self.card_changed(a - start, b - start);
            copied += b - a;
        }
        copied
    }
}
