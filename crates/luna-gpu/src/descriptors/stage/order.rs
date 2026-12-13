use super::counts::*;
use super::frameset::*;
use super::heap::*;
use super::kept::*;
use super::live::*;
use super::*;

/// A view of per-frame memory in a slot of a set ([`FrameSet`]).
pub(crate) struct Framed {
    pub(super) view: View,
    /// Its staging slot, and the slot's index in its heap.
    pub(super) slot: u32,
    pub(super) index: u32,
    /// The view's memory: a change told that meets it makes the view again.
    pub(super) range: (u64, u64),
    /// [`SEQ`] when its making began.
    pub(super) stamp: u64,
    /// The host copy it reads, resolved at its making after `stamp` was
    /// taken (as [`Kept::resolved`]).
    pub(super) resolved: Option<Resolved>,
    #[cfg(feature = "diagnostics")]
    pub(super) why: u8,
}

/// The count of lists made live, the live lists, and what ended and waits
/// for them ([`Live`], [`retire`]; the module notes, "The order of lists").
/// The serial is given and the stamp read under this lock, which is what
/// orders a list made live against a view that ended: whichever took the
/// lock first, the other sees what it did. It is taken once per live list
/// at each end of its life, and once per staged view or set that ends;
/// what is given back is dropped after it is let go.
pub(super) struct Order {
    /// The last serial given (0: none yet).
    pub(super) serial: u64,
    /// The serials of the live lists.
    pub(super) live: BTreeSet<u64>,
    /// What ended, with its stamp (`serial` when it ended), in the order of
    /// the stamps.
    pub(super) ended: VecDeque<(u64, Ended)>,
}

pub(super) static ORDER: Mutex<Order> = Mutex::new(Order {
    serial: 0,
    live: BTreeSet::new(),
    ended: VecDeque::new(),
});

/// Current monotonic command-list serial (`Order::serial`).
pub(crate) fn order_serial() -> u64 {
    ORDER.lock_or_poison().serial
}

/// Whether every command list that was live at or before `stamp` has finished
/// and been reset (`Order::live`'s oldest serial > `stamp`).
pub(crate) fn order_passed(stamp: u64) -> bool {
    let order = ORDER.lock_or_poison();
    order.live.first().copied().unwrap_or(u64::MAX) > stamp
}

impl Order {
    /// Stamps and records `ended` under `ORDER`, returning any entries whose
    /// stamp is already below every live list's serial.
    pub(super) fn retire_batch(&mut self, ended: impl IntoIterator<Item = Ended>) -> Vec<Ended> {
        let stamp = self.serial;
        for ended in ended {
            count(match ended {
                Ended::Kept(_) => N::EndedViews,
                Ended::Set(_) => N::EndedSets,
            });
            self.ended.push_back((stamp, ended));
        }
        self.ready()
    }

    /// What may be given back now: what ended with a stamp below every
    /// live list's serial (no list that could have found it is live).
    pub(super) fn ready(&mut self) -> Vec<Ended> {
        let oldest = self.live.first().copied().unwrap_or(u64::MAX);
        let mut ready = Vec::new();
        while self.ended.front().is_some_and(|(stamp, _)| *stamp < oldest) {
            if let Some((_, ended)) = self.ended.pop_front() {
                ready.push(ended);
            }
        }
        ready
    }
}

/// What ended and waits ([`retire`]): a kept view (its staged slot and host
/// resource go when it is dropped, [`Staged`]), or a set of views of
/// per-frame memory with its slots and resources. Dropped when the last
/// list that may name it has ended: the slots are given back and the
/// resources let go then.
pub(super) enum Ended {
    Kept(#[allow(dead_code)] Arc<Kept>),
    Set(SetInner),
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Ended {}

impl Drop for Ended {
    fn drop(&mut self) {
        let Ended::Set(inner) = self else { return };
        let SetInner {
            slots,
            resources,
            resource_ptrs: _,
            framed,
            span: _,
        } = std::mem::take(inner);
        SETS[1].fetch_add(1, Relaxed);
        SETS[2].fetch_add(slots.len() as u64, Relaxed);
        if let Some(heap) = heap()
            && !slots.is_empty()
        {
            for f in &framed {
                // Per-frame views describe placed memory inline. Their title object is never needed.
                super::super::host::null_for(&f.view, cpu(heap, f.slot));
                super::super::host::write_shift(heap.shifts.as_deref(), f.index, 0);
                super::super::host::write_view_addr(heap.view_addrs.as_deref(), f.index, 0);
                heap.framed[f.slot as usize].store(std::ptr::null_mut(), Relaxed);
            }
            heap.free.lock_or_poison().extend(slots);
        }
        drop(framed);
        // A running submission may still read them.
        for resource in resources {
            crate::host::retire_release(0, resource);
        }
    }
}

/// `ended`, which answers no more to any look begun from now on (the
/// caller made it so before this call: the module notes, "The order of
/// lists"), waits from now on: stamped with the last serial given, it is
/// given back once no live list has a serial at or below the stamp (at
/// once if none has). An `Arc<Kept>` that leaves the last place a look
/// finds it is let go here and nowhere else.
pub(super) fn retire(ended: Ended) {
    retire_all(std::iter::once(ended));
}

/// [`retire`] of each of `ended`, under one lock.
pub(super) fn retire_all(ended: impl IntoIterator<Item = Ended>) {
    let ready = {
        let mut order = ORDER.lock_or_poison();
        let ready = order.retire_batch(ended);
        // (A list that stays live holds back everything that ends after
        // it: said once.)
        if order.ended.len() > WAITING_MOST {
            static ONCE: std::sync::Once = std::sync::Once::new();
            let age = order.serial - order.live.first().copied().unwrap_or(order.serial);
            ONCE.call_once(|| {
                tracing::warn!(
                    waiting = order.ended.len(),
                    lists = age,
                    "staged views: ended views and sets wait for a list made live that many lists ago, their slots \
                     are not given back while it is live"
                )
            });
        }
        ready
    };
    let_go(ready);
}

/// Lets go the ended views and sets no live list can find any more: a
/// burst (a sweep's, #889: 65,537 waited at once) on the releasing thread,
/// not on the thread that records or submits.
pub(super) fn let_go(ready: Vec<Ended>) {
    if ready.len() >= REAPED_FROM {
        crate::host::reap_now(0, ready);
    } else {
        drop(ready);
    }
}

/// From this many at once the ended are released by the reaper ([`let_go`]).
pub(super) const REAPED_FROM: usize = 32;

/// Ended views and sets waiting past which [`retire`] says so once.
pub(super) const WAITING_MOST: usize = 1 << 16;
