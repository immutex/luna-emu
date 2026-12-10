use super::cardmem::*;
use super::*;

/// Diagnostics: the frame line of [`view_extent`] and of the windows
/// outside buffers in the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn padded_report(frames: f64) {
    padded::report(frames);
}

/// Diagnostics: the windows outside buffers alive whose lowest ask lies in
/// the two heaps, and their bytes.
#[cfg(feature = "diagnostics")]
pub(super) fn windows_in_heaps() -> (u64, u64) {
    let loose = LOOSE.lock_or_poison();
    loose
        .values()
        .filter(|s| crate::bufobj::counts_miss(s.asked[0].load(Ordering::Relaxed) as usize))
        .fold((0, 0), |(n, bytes), s| (n + 1, bytes + s.len))
}

/// Small copies asked for this frame, by placement ([`SMALL`]).
pub(super) fn note_small(shadow: &Shadow) {
    if !shadow.owned && !shadow.mapped && shadow.len.next_multiple_of(1 << 16) < CARD_LEAST {
        // Read first: most asks find it noted (a store each time made
        // every binding thread write the copy's line).
        let frame = crate::frame::current();
        if shadow.seen.load(Ordering::Relaxed) != frame
            && shadow.seen.swap(frame, Ordering::Relaxed) != frame
        {
            SMALL[if shadow.card.is_some() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How [`lookup`] makes a title buffer's copy: decided under the table's
/// read lock, made with no lock held.
pub(super) enum Plan {
    /// A buffer object in its class (`crate::bufobj`): its copy
    /// ([`Shadow::uploaded_copy`]), to which title memory's bytes go up
    /// ahead of the next submission.
    Uploaded(Arc<crate::bufobj::Object>),
    /// Memory the GPU owns (`crate::regions::owned`): a copy in the card's
    /// memory and nothing else ([`Shadow::owned_copy`]).
    Owned,
    /// The title's graphics heap while it is fed (`crate::heapfeed`): the
    /// fed heap's copy, which the heap's title buffer `[.0, .1)` is made
    /// and filled as if it is not yet ([`fed_for`]).
    Fed(u64, u64),
    /// Any other title memory: a copy of its own ([`mirrored`]).
    Mirrored,
}

/// What [`lookup`] read of a table entry when it decided its [`Plan`]:
/// the copy made is stored only in an entry that is still so.
pub(super) struct Seen {
    pub(super) end: u64,
    pub(super) taken: bool,
    pub(super) object: Option<Arc<crate::bufobj::Object>>,
    pub(super) in_class: bool,
}

impl Seen {
    pub(super) fn of(entry: &Entry) -> Seen {
        Seen {
            end: entry.end,
            taken: entry.taken,
            object: entry.object.clone(),
            in_class: entry.object.as_ref().is_some_and(|o| o.in_class()),
        }
    }

    pub(super) fn holds(&self, entry: &Entry) -> bool {
        entry.end == self.end
            && entry.taken == self.taken
            && match (&entry.object, &self.object) {
                (None, None) => true,
                (Some(now), Some(then)) => {
                    Arc::ptr_eq(now, then) && now.in_class() == self.in_class
                }
                _ => false,
            }
    }
}

/// Copies [`lookup`] made and let go because another thread stored one
/// first, or the entry changed meanwhile (diagnostics builds, for
/// [`kept_report`]).
#[cfg(feature = "diagnostics")]
pub(super) static LOST: AtomicU64 = AtomicU64::new(0);
