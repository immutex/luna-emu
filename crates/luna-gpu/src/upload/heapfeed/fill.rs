use super::feed::*;
use super::*;

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let direct = shadow.fed_data();
    if !direct.is_null() {
        let own = CARDS_OWN.read_or_poison();
        let mut feed = feed();
        if feed.heap.is_some() {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            let mut model = vec![0u8; end - start];
            write_direct_pieces(start, model.as_mut_ptr(), start, end, &own, take);
            feed.model = Some(model);
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        write_direct_pieces(start, direct, start, end, &own, take);
        wc_sfence();
        feed.heap = Some(Heap {
            start,
            end,
            shadow: shadow.clone(),
        });
        // Publish FED, DIRECT, and RANGE[0] before releasing RANGE[1].
        let _ = FED.set(shadow.clone());
        DIRECT.store(direct as usize, Ordering::Release);
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(own);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one CPU-mapped buffer in the card's memory (GPU_UPLOAD); \
             written directly at the title's announcements with no copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        if let Err(want) = feed.queue(start, end, start, end, &mut made) {
            #[cfg(feature = "diagnostics")]
            {
                feed.model = None;
            }
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap {
            start,
            end,
            shadow: shadow.clone(),
        });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
pub(super) static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

pub(super) const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
pub(super) struct OutsidePieces {
    pub(super) inline: [(usize, usize); OUTSIDE_INLINE],
    pub(super) inline_len: usize,
    pub(super) spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            inline: [(0, 0); OUTSIDE_INLINE],
            inline_len: 0,
            spilled: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    pub(super) fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len]
            .iter()
            .chain(self.spilled.iter())
    }
}

pub(super) struct OutsideIntoIter {
    pub(super) inline: [(usize, usize); OUTSIDE_INLINE],
    pub(super) inline_idx: usize,
    pub(super) inline_len: usize,
    pub(super) spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

impl Extend<(usize, usize)> for OutsidePieces {
    fn extend<T: IntoIterator<Item = (usize, usize)>>(&mut self, iter: T) {
        for piece in iter {
            self.push(piece);
        }
    }
}

impl std::iter::FromIterator<(usize, usize)> for OutsidePieces {
    fn from_iter<I: IntoIterator<Item = (usize, usize)>>(iter: I) -> Self {
        let mut out = OutsidePieces::new();
        out.extend(iter);
        out
    }
}

/// The parts of a queued copy at heap offset `at` of `len` bytes outside the
/// card's own ranges `own` (title addresses, `start` the heap's), as heap
/// offsets in order ([`outside`]): what of it is still sent.
pub(super) fn copy_parts(at: u64, len: u64, start: usize, own: &[(usize, usize)]) -> OutsidePieces {
    let from = start + at as usize;
    let mut parts = OutsidePieces::new();
    for (a, b) in crate::regions::gaps(from, from + len as usize, own) {
        parts.push((a - start, b - start));
    }
    parts
}
