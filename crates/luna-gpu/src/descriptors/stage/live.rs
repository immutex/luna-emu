use super::consts::*;
use super::counts::*;
use super::frameset::*;
use super::heap::*;
use super::order::*;
use super::ranged::*;
use super::shared::*;
use super::table::*;
use super::*;

/// A draw state's place in the order of lists (the module notes, "The
/// order of lists"): its serial while it is live, 0 otherwise. Made live
/// at its first bind of tables through lists ([`Live::begin`], before any
/// look at a staged view), it ends when its submission has run or it is
/// reset or dropped ([`Live::end`]). While it is live, what [`take`] and
/// [`find`] gave it stands: the slots stay with their views, and the
/// views' records may be read.
#[derive(Default)]
pub(crate) struct Live(u64);

impl Live {
    /// Its serial, given now if it is not live: the next of the count, its
    /// place among the live lists taken under the same lock.
    pub(crate) fn begin(&mut self) -> u64 {
        if self.0 == 0 {
            let mut order = ORDER.lock_or_poison();
            order.serial += 1;
            self.0 = order.serial;
            let serial = self.0;
            order.live.insert(serial);
        }
        self.0
    }

    /// Its serial, 0 if it is not live.
    pub(crate) fn serial(&self) -> u64 {
        self.0
    }

    /// Removes and returns this state's serial (`0` if not live) without
    /// acquiring [`ORDER`], so a batch recycler (`crate::list::recycle`) can
    /// retire every landed list via [`Live::end_many`] in one lock hold.
    pub(crate) fn take_serial(&mut self) -> u64 {
        std::mem::replace(&mut self.0, 0)
    }

    /// It is live no more: what ended and waited only for it is given back.
    pub(crate) fn end(&mut self) {
        if self.0 == 0 {
            return;
        }
        let ready = {
            let mut order = ORDER.lock_or_poison();
            order.live.remove(&self.0);
            order.ready()
        };
        self.0 = 0;
        let_go(ready);
    }

    /// Ends all non-zero live serials in `serials` under a single [`ORDER`]
    /// lock hold, coalescing deferred cleanup outside the lock.
    pub(crate) fn end_many(serials: &[u64]) {
        if serials.is_empty() {
            return;
        }
        let ready = {
            let mut order = ORDER.lock_or_poison();
            for &s in serials {
                if s != 0 {
                    order.live.remove(&s);
                }
            }
            order.ready()
        };
        let_go(ready);
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.end();
    }
}

/// Changes of the host copies buffer views find by address: a count, and
/// the last [`LOG`] of them as (count after it, start, end).
pub(super) static SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static CHANGES: Mutex<VecDeque<(u64, u64, u64)>> = Mutex::new(VecDeque::new());

/// Clears the key of every entry of `table` whose ranged generation
/// answers and whose range meets `[start, end)` ([`changed`]): counted
/// under `looked` and [`N::Searched`].
fn clear_meeting(
    table: &Table,
    ranged: &Mutex<Option<Ranged<u32, u32>>>,
    looked: N,
    start: u64,
    end: u64,
) {
    if let Some(ranged) = ranged.lock_or_poison().as_ref() {
        let (seen, searched) = ranged.meeting(start, end, |i, &generation| {
            if let Some(e) = table.made(i) {
                let key = e.key.load(Acquire);
                if answers(key, generation)
                    && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok()
                {
                    moved_now();
                    count(N::Cleared);
                }
            }
        });
        count_n(looked, seen);
        count_n(N::Searched, searched);
    }
}

/// The host copy that answers for addresses in `[start, end)` may be
/// another from now on (`crate::shadow`): the staged buffer views there
/// answer no more and are made again at their next use, and the answers
/// the draw states keep (`crate::draw`'s `Memo`) are dropped. Called with
/// the copies' table locked: it takes no lock a making holds while it
/// finds a copy.
pub(crate) fn changed(start: u64, end: u64) {
    if end <= start {
        return;
    }
    {
        let mut log = CHANGES.lock_or_poison();
        // Under the lock: the log's counts are in order. (After the change
        // itself: a making that began after this count saw the change.)
        let seq = SEQ.fetch_add(1, SeqCst) + 1;
        log_change(&mut log, (seq, start, end));
    }
    // The kept views whose range it meets: their entries answer no more.
    // (After the count: a making that does not find this here sees it in
    // the log, [`take_kept`].)
    clear_meeting(&TABLE, &RANGED, N::Looked, start, end);
    // The same for the entries of placed textures and mip handles.
    clear_meeting(&PLACED_TABLE, &RANGED_ENTRIES, N::LookedPlaced, start, end);
    // The views kept by address whose range it meets: said on the view,
    // which answers no more ([`take_placed`] makes it again at its next
    // use), and counted after, as a cleared key is: a list whose word names
    // its slot is taken again at its next bind (`crate::draw`'s `Built`).
    // Once a view: one met already was counted by the change that met it.
    // (After the count, as above. Nothing is dropped here: the index lets
    // go of a view only where its map does.)
    if let Some(ranged) = RANGED_PLACED.lock_or_poison().as_ref() {
        let (looked, searched) = ranged.meeting(start, end, |_, kept| {
            if !kept.met.swap(true, AcqRel) {
                moved_now();
                count(N::MetPlaced);
            }
        });
        count_n(N::LookedPlaced, looked);
        count_n(N::Searched, searched);
    }
    // The views of per-frame memory it meets: their slots are their sets'
    // no more. None lies outside the memory the sets' views have lain in.
    // (Read after the count: a view made there meanwhile sees the change
    // in the log, [`FrameSet::add`].)
    if FRAMED_FROM.load(SeqCst) >= end || FRAMED_TO.load(SeqCst) <= start {
        count(N::PastFrames);
        return;
    }
    let Some(heap) = heap() else { return };
    let sets: Vec<Arc<FrameSet>> = {
        let mut open = OPEN_SETS.lock_or_poison();
        open.retain(|s| s.strong_count() > 0);
        open.iter().filter_map(Weak::upgrade).collect()
    };
    for set in sets {
        let inner = set.inner.lock_or_poison();
        if !inner
            .span
            .is_some_and(|(from, to)| from < end && start < to)
        {
            continue;
        }
        count_n(N::LookedFramed, inner.framed.len() as u64);
        for f in inner
            .framed
            .iter()
            .filter(|f| f.range.0 < end && start < f.range.1)
        {
            if heap.owner[f.slot as usize]
                .compare_exchange(set.serial, 0, AcqRel, Relaxed)
                .is_ok()
            {
                moved_now();
                count(N::Cleared);
            }
        }
    }
}

/// How often a record's staged slot as [`quick`] gives it, or as [`take`]
/// finds it by the record's words ([`SHARED`]), may have stopped being that
/// slot: an entry's key cleared or replaced, a slot's set owner cleared, a
/// view kept by address met by a change ([`changed`]), a view met by a
/// change while it was made (its bind's word), each counted after the
/// store. While the count is the same, a slot `quick` gave for a record
/// is the one it gives, and a view kept by address `take` found answers
/// still (`crate::draw`'s `Built`: a table's list walked again when it
/// moved). A set that ends clears its slots' owners uncounted, and a view
/// kept by address let go as idle ([`sweep`]) ends uncounted: a slot a live
/// list named shows the same view until the list ends ([`Live`]), and
/// nothing met it, so the list's word for it stands.
pub(super) static MOVED: AtomicU64 = AtomicU64::new(0);

pub(super) fn moved_now() {
    MOVED.fetch_add(1, Release);
}

/// [`MOVED`], read before the [`quick`] loads it is to stand for.
pub(crate) fn moved() -> u64 {
    MOVED.load(Acquire)
}

/// The count of changes told ([`changed`]): an answer of `crate::shadow`'s
/// `find` taken while it was this count is what `find` gives while it still
/// is.
pub(crate) fn seq() -> u64 {
    SEQ.load(SeqCst)
}

/// The changes told with counts in `(after, upto]` as (start, end); `None`
/// if the log no longer has them all. With `upto` a count read before a
/// copy was found ([`seq`]), the changes that copy does not show are those
/// of later counts.
pub(crate) fn changes_in(after: u64, upto: u64) -> Option<Vec<(u64, u64)>> {
    if upto <= after {
        return Some(Vec::new());
    }
    changes_from(&CHANGES.lock_or_poison(), after, upto)
}

/// Adds `change` (count, start, end) to `log`, which keeps the last [`LOG`].
pub(super) fn log_change(
    log: &mut std::collections::VecDeque<(u64, u64, u64)>,
    change: (u64, u64, u64),
) {
    super::super::log_push(log, LOG, change);
}

/// [`changes_in`] of `log`.
pub(super) fn changes_from(
    log: &std::collections::VecDeque<(u64, u64, u64)>,
    after: u64,
    upto: u64,
) -> Option<Vec<(u64, u64)>> {
    super::super::log_range(log, after, upto, |c| (c.0, (c.1, c.2)))
}

/// A buffer view's host copy as `super::super::host::buffer_copy` resolved it: the
/// copy, and the title range (address, bytes) the view reads there.
pub(crate) type Resolved = (Arc<crate::shadow::Shadow>, u64, u64);

/// A staged view's resolved copy (as [`Resolved`]), with the [`SEQ`] of its
/// making and the range whose changes make it again: what `readable` uses
/// in place of resolving the view again (`crate::draw`). It stands while
/// the view answers: a change that meets the range is told at its event.
pub(crate) type Answer<'a> = ((&'a Arc<crate::shadow::Shadow>, u64, u64), u64, (u64, u64));

/// Whether a change told after `stamp` met `[start, end)`; true too if the
/// log no longer has them all, or if more than [`MET_LOOK`] were told.
pub(crate) fn met_since(stamp: u64, range: (u64, u64)) -> bool {
    met_in(&CHANGES.lock_or_poison(), stamp, range)
}

/// [`met_since`] of `log`.
pub(super) fn met_in(
    log: &std::collections::VecDeque<(u64, u64, u64)>,
    stamp: u64,
    (start, end): (u64, u64),
) -> bool {
    log.back()
        .is_some_and(|c| c.0.saturating_sub(stamp) > MET_LOOK)
        || log.front().is_some_and(|c| c.0 > stamp + 1)
        || log
            .iter()
            .rev()
            .take_while(|c| c.0 > stamp)
            .any(|c| c.1 < end && start < c.2)
}

/// Hashes a record's two words and internal integer/pointer keys (no SipHash).
pub(crate) use luna_core::FastHasher as KeyHasher;

#[cfg(test)]
mod live_batch_tests {
    use super::{Live, ORDER};
    use luna_core::LockOrPoison as _;

    #[test]
    fn live_end_many_removes_all_taken_serials_in_one_order_lock() {
        let mut a = Live::default();
        let mut b = Live::default();
        let sa = a.begin();
        let sb = b.begin();
        assert_ne!(sa, 0);
        assert_ne!(sb, 0);
        assert!(ORDER.lock_or_poison().live.contains(&sa));
        assert!(ORDER.lock_or_poison().live.contains(&sb));

        let taken = [a.take_serial(), b.take_serial(), 0];
        assert_eq!(a.serial(), 0);
        assert_eq!(b.serial(), 0);
        Live::end_many(&taken);

        let order = ORDER.lock_or_poison();
        assert!(!order.live.contains(&sa));
        assert!(!order.live.contains(&sb));
    }
}
