use super::deferred::*;
use super::*;

/// A submission's refreshes of host copies run on several threads, a copy
/// to a thread, when a flush holds four or more.
///
/// A submission brings some sixty copies up to date: for each, the pages
/// the title wrote are asked for and read through the kernel into the
/// copy. One after the other on the submitting thread that was the frame
/// line's "copies", 45-50 ms a frame, and the copies have nothing to do
/// with one another: each refresh writes its own copy and its own notes,
/// and reads title memory. So the copies of a flush are spread over the
/// threads kept for the snapshots (`crate::shadow::wide`). The write-watch
/// journal and the guards are behind their own locks, as they are for the
/// title's threads.
pub(crate) const WIDE_FROM: usize = 4;

/// Since the last frame-rate line: flushes spread
/// over threads, their wall time (us), their jobs (a copy each), the jobs'
/// summed time, the longest job of each flush summed, and the time the
/// submitting thread spent in jobs itself.
pub(crate) static WIDE_REFRESH: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
pub(crate) struct Batch {
    pub(crate) refreshes: Vec<Gathered>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    pub(crate) index: FastMap<usize, usize>,
}

/// What a batch has gathered for one copy.
pub(crate) struct Gathered {
    pub(crate) shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span that covers its plain refreshes (`Step::Refresh`; `from >
    /// to`: none).
    pub(crate) from: usize,
    pub(crate) to: usize,
    /// The ranges to bring up to date exactly (`Step::Exact`).
    pub(crate) exact: Vec<(usize, usize)>,
    /// With `LARP_ASK_WHY=1`: the plain refreshes (address, bytes, who
    /// asked) and the exact ones (`crate::askwhy`), in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) members: Vec<(usize, usize, Ask)>,
    #[cfg(feature = "diagnostics")]
    pub(crate) exact_members: Vec<(usize, usize, Ask)>,
}

impl Batch {
    /// The copy's entry, made if it has none.
    pub(crate) fn entry(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
    ) -> &mut Gathered {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let at = match self.index.get(&key) {
            Some(&at) => at,
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push(Gathered {
                    shadow: shadow.clone(),
                    from: usize::MAX,
                    to: 0,
                    exact: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    members: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    exact_members: Vec::new(),
                });
                self.refreshes.len() - 1
            }
        };
        &mut self.refreshes[at]
    }

    pub(crate) fn add(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let end = address + len;
        let r = self.entry(shadow);
        (r.from, r.to) = (r.from.min(address), r.to.max(end));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// A range of `shadow`'s copy to bring up to date exactly
    /// (`Step::Exact`).
    pub(crate) fn add_exact(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let r = self.entry(shadow);
        r.exact.push((address, address + len));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.exact_members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// Whether a refresh of `shadow`'s copy is gathered.
    pub(crate) fn has(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.index
            .contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    pub(crate) fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self
            .index
            .remove(&(std::sync::Arc::as_ptr(shadow) as usize))
        else {
            return;
        };
        let gathered = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index
                .insert(std::sync::Arc::as_ptr(&moved.shadow) as usize, at);
        }
        let started = std::time::Instant::now();
        let copied = Self::update(gathered);
        PREPARING[0].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied, Ordering::Relaxed);
    }

    /// Brings what was gathered for a copy up to date and returns bytes copied.
    /// Timing and `PREPARING` counters are aggregated once per chunk / batch
    /// rather than per copy to avoid thousands of QPC reads and contended
    /// cross-core atomic updates on 4,000-copy submissions.
    pub(crate) fn update(gathered: Gathered) -> u64 {
        let Gathered {
            shadow, from, to, ..
        } = &gathered;
        let mut total_copied = 0u64;
        // (Plain refreshes there were: `from` is their lowest address.)
        if from <= to {
            // Why it asks (`crate::askwhy`).
            #[cfg(feature = "diagnostics")]
            let why = !gathered.members.is_empty();
            #[cfg(feature = "diagnostics")]
            if why {
                crate::askwhy::begin();
            }
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            let copied = shadow.update(*from, to - from);
            #[cfg(feature = "diagnostics")]
            {
                let us = started.elapsed().as_micros() as u64;
                if why {
                    crate::askwhy::end(
                        shadow,
                        *from,
                        *to,
                        &gathered.members,
                        crate::askwhy::Unit::Update,
                    );
                }
                crate::copystat::range(*from, to - from, us, 0);
            }
            total_copied += copied as u64;
        }
        if !gathered.exact.is_empty() {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            let (ranges, copied, busy) = shadow.take_exact(&gathered.exact);
            #[cfg(feature = "diagnostics")]
            {
                let us = started.elapsed().as_micros() as u64;
                crate::rootsize::taken_exact(ranges, copied as u64, busy as u64, us);
                if !gathered.exact_members.is_empty() {
                    let low = gathered.exact.iter().map(|r| r.0).min().unwrap_or(0);
                    let high = gathered.exact.iter().map(|r| r.1).max().unwrap_or(0);
                    crate::askwhy::end(
                        shadow,
                        low,
                        high,
                        &gathered.exact_members,
                        crate::askwhy::Unit::Exact,
                    );
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (ranges, busy);
            total_copied += copied as u64;
        }
        total_copied
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first.
    pub(crate) fn title_written(&mut self) {
        self.flush();
    }

    pub(crate) fn flush(&mut self) {
        let _zone = luna_tracy::zone!("flush: refreshes");
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        let _phase = crate::vmcalls::enter(if self.refreshes.len() >= WIDE_FROM {
            crate::vmcalls::Phase::RefreshWide
        } else {
            crate::vmcalls::Phase::RefreshSmall
        });
        // One write-watch asking for the copies that lie close together,
        // not one per copy (skipped when `ask_once` already covers the submission).
        let ahead = self.refreshes.len() > 1 && !crate::watch::kept();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.from <= r.to && !r.shadow.unwatched())
                .map(|r| (r.from, r.to))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if self.refreshes.len() >= WIDE_FROM {
            // Chunk refreshes into at most 32 coarse jobs so a 4,100-copy
            // submission spawns ~32 boxed jobs and ~32 timer/atomic updates
            // instead of 4,100 heap Boxes, 4,100 Arc clones, and 16,400 QPCs.
            let started = std::time::Instant::now();
            let me = std::thread::current().id();
            let times = std::sync::Arc::new([const { std::sync::atomic::AtomicU64::new(0) }; 4]);
            let total = self.refreshes.len();
            let n = total as u64;
            let chunk_len = total.div_ceil(32).max(4);
            let mut jobs: Vec<Box<dyn FnOnce() + Send>> =
                Vec::with_capacity(total.div_ceil(chunk_len));
            let mut all = std::mem::take(&mut self.refreshes);
            while !all.is_empty() {
                let split = all.len().saturating_sub(chunk_len);
                let chunk = all.split_off(split);
                let times = times.clone();
                jobs.push(Box::new(move || {
                    let at = std::time::Instant::now();
                    let mut copied = 0u64;
                    for gathered in chunk {
                        copied += Self::update(gathered);
                    }
                    let us = at.elapsed().as_micros() as u64;
                    times[0].fetch_add(us, Ordering::Relaxed);
                    times[1].fetch_max(us, Ordering::Relaxed);
                    if std::thread::current().id() == me {
                        times[2].fetch_add(us, Ordering::Relaxed);
                    }
                    if copied != 0 {
                        times[3].fetch_add(copied, Ordering::Relaxed);
                    }
                }));
            }
            crate::shadow::wide_run(jobs);
            let took = started.elapsed();
            let wall = took.as_micros() as u64;
            for (i, v) in [
                1,
                wall,
                n,
                times[0].load(Ordering::Relaxed),
                times[1].load(Ordering::Relaxed),
                times[2].load(Ordering::Relaxed),
            ]
            .into_iter()
            .enumerate()
            {
                WIDE_REFRESH[i].fetch_add(v, Ordering::Relaxed);
            }
            PREPARING[0].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
            let copied = times[3].load(Ordering::Relaxed);
            if copied != 0 {
                PREPARING[1].fetch_add(copied, Ordering::Relaxed);
            }
        } else {
            let started = std::time::Instant::now();
            let mut copied = 0u64;
            for gathered in self.refreshes.drain(..) {
                copied += Self::update(gathered);
            }
            PREPARING[0].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if copied != 0 {
                PREPARING[1].fetch_add(copied, Ordering::Relaxed);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}
