use luna_core::RwLockOrPoison as _;

use super::access::*;
use super::counts::*;
use super::create::*;
use super::tables::*;
use super::*;

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
pub(crate) struct Detached {
    pub(super) host: crate::host::HostList,
    pub(super) _uploads: Vec<Vec<u8>>,
    /// The recording's draw state; none with an earlier part of a list cut
    /// at waits (the state goes with the list's last part).
    pub(super) _state: Option<crate::draw::State>,
}

impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    #[cfg(test)]
    pub(crate) fn for_test(host: crate::host::HostList) -> Self {
        Self {
            host,
            _uploads: Vec::new(),
            _state: None,
        }
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
pub(super) struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
unsafe impl Send for Idle {}

/// Host lists that have run, given back (`crate::host::HostList::release`:
/// closed, holding no allocator): the host side of a list a queue held, or
/// of a part of a list cut at a wait, is taken from the title's list at its
/// submission, and the title's list needs another. Each was made new and
/// thrown away after its run: a hundred a frame in gameplay, each two
/// command allocators and two lists, and for four in ten a budget and an
/// argument buffer (one run: "104 host lists made 21.2 ms" a frame, and the
/// graphics kernel's time to free them).
pub(super) static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps no scratch chunks over a reset). The count is
/// above what a frame's flights hold at once, not a budget: a list dropped
/// here is made again at the next need, with its prelude's list and its
/// budget and argument buffers, and on Microsoft's runtime each
/// of those is an allocation of the graphics kernel's own, mapped into the
/// card's address space and unmapped again (one run, native Windows, at
/// 128: 45 host lists made a frame, 250 allocations a second, the card
/// running packets 8% of the time; under vkd3d-proton they are pieces of
/// larger allocations and 7 lists a frame were made).
pub(super) const IDLE_MOST: (usize, u64) = (1024, 256 << 20);

/// Draw states of lists that have run, cleared (`State::clear`), for the
/// title's lists whose state goes with their submission ([`detach`]): a
/// state taken new there grew its vectors and maps again in every
/// recording. At most [`IDLE_MOST`]'s count of them.
pub(super) static SPARE_STATES: std::sync::Mutex<Vec<crate::draw::State>> =
    std::sync::Mutex::new(Vec::new());

/// A cleared draw state ([`SPARE_STATES`]), or a new one.
pub(super) fn spare_state() -> crate::draw::State {
    SPARE_STATES.lock_or_poison().pop().unwrap_or_default()
}

/// Pops up to `count` cleared draw states from [`SPARE_STATES`] under one lock hold.
fn take_spare_states(count: usize) -> Vec<crate::draw::State> {
    if count == 0 {
        return Vec::new();
    }
    let mut spare = SPARE_STATES.lock_or_poison();
    let keep = spare.len().saturating_sub(count);
    spare.split_off(keep)
}

/// Returns unused spare draw states to [`SPARE_STATES`] under one lock hold.
fn return_spare_states(states: Vec<crate::draw::State>) {
    if states.is_empty() {
        return;
    }
    let mut spare = SPARE_STATES.lock_or_poison();
    for state in states {
        if spare.len() >= IDLE_MOST.0 {
            break;
        }
        spare.push(state);
    }
}

/// A host list that has run and was given back ([`IDLE`]), if one is kept.
pub(super) fn idle_list() -> Option<crate::host::HostList> {
    let mut idle = IDLE.lock_or_poison();
    let Idle(list, bytes) = idle.0.pop()?;
    idle.1 -= bytes;
    Some(list)
}

/// Pops up to `count` idle host lists from [`IDLE`] under one lock hold.
fn take_idle_lists(count: usize) -> Vec<crate::host::HostList> {
    if count == 0 {
        return Vec::new();
    }
    let mut idle = IDLE.lock_or_poison();
    let (vec, total_bytes) = &mut *idle;
    let take = count.min(vec.len());
    let keep = vec.len() - take;
    let mut out = Vec::with_capacity(take);
    for Idle(list, bytes) in vec.drain(keep..) {
        *total_bytes -= bytes;
        out.push(list);
    }
    out
}

/// Returns unused idle host lists to [`IDLE`] under one lock hold.
fn return_idle_lists(lists: Vec<crate::host::HostList>) {
    if lists.is_empty() {
        return;
    }
    let mut idle = IDLE.lock_or_poison();
    for list in lists {
        let bytes = list.scratch_kept();
        if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            idle.0.push(Idle(list, bytes));
            idle.1 += bytes;
        }
    }
}

/// A newly created closed title host list (fallback when [`IDLE`] is empty).
fn new_spare_list() -> Option<crate::host::HostList> {
    crate::host::host().and_then(|h| {
        let mut list = h.new_closed_list().ok()?;
        list.mark_title();
        Some(list)
    })
}

/// A host list open for recording on one of this thread's allocators (for
/// the part after a cut): one that has run, or a new one.
pub(super) fn fresh_list() -> Option<crate::host::HostList> {
    match idle_list() {
        Some(list) => {
            list.open();
            Some(list)
        }
        None => crate::host::host().and_then(|h| {
            let mut list = h.new_list().ok()?;
            list.mark_title();
            Some(list)
        }),
    }
}

/// A closed host list on no allocator, for a title list whose host side a
/// submission takes: the title's next call on its list is a reset, which
/// opens it on the thread that records ([`reset`]). One that has run, or a
/// new one.
pub(super) fn spare_list() -> Option<crate::host::HostList> {
    idle_list().or_else(new_spare_list)
}

/// Reusable scratch buffers for [`recycle`] / [`recycle_batch`] (primarily on
/// `larp-land`), avoiding per-flight `Vec` churn and O(N²) `ran.contains` scans.
#[derive(Default)]
struct RecycleScratch {
    dynamic_batch: Vec<(usize, u32, u32)>,
    live_batch: Vec<u64>,
    ran_mask: Vec<bool>,
}

thread_local! {
    static RECYCLE_SCRATCH: std::cell::RefCell<RecycleScratch> =
        std::cell::RefCell::new(RecycleScratch::default());
}

/// Fills `mask` with `len` booleans marking every index present in `ran`.
fn build_ran_mask(len: usize, ran: &[usize], mask: &mut Vec<bool>) {
    mask.clear();
    mask.resize(len, false);
    for &idx in ran {
        if let Some(slot) = mask.get_mut(idx) {
            *slot = true;
        }
    }
}

/// Core batch recycler shared by [`recycle`] and [`recycle_batch`].
fn recycle_flights(mut flights: Vec<(Vec<Detached>, &[usize])>) {
    let total_lists: usize = flights.iter().map(|(lists, _)| lists.len()).sum();
    if total_lists == 0 {
        return;
    }
    RECYCLE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let RecycleScratch {
            dynamic_batch,
            live_batch,
            ran_mask,
        } = &mut *scratch;
        dynamic_batch.clear();
        live_batch.clear();

        // Release all landed lists' dynamic descriptor slots in a single
        // `SHADER_HEAPS` + `HostHeap::next` lock hold BEFORE clearing each
        // state's `held` resources (preserving State::clear's drop order while
        // cutting per-flight and per-range mutex acquisitions down to one).
        for (lists, _) in &mut flights {
            for detached in lists {
                if let Some(state) = detached._state.as_mut() {
                    state.take_dynamic_into(dynamic_batch);
                    state.take_live_into(live_batch);
                }
            }
        }
        crate::descriptor::release_dynamic_many(dynamic_batch);

        let mut states = Vec::with_capacity(total_lists);
        let mut to_idle = Vec::with_capacity(total_lists);
        let mut scratch_chunks = Vec::new();
        let mut leases = Vec::with_capacity(total_lists);
        let mut projected = IDLE.lock_or_poison().0.len();

        for (lists, ran) in flights {
            build_ran_mask(lists.len(), ran, ran_mask);
            for (
                i,
                Detached {
                    host,
                    _uploads,
                    _state,
                },
            ) in lists.into_iter().enumerate()
            {
                if let Some(mut state) = _state {
                    state.clear_for_recycle();
                    states.push(state);
                }
                drop(_uploads);
                if !ran_mask[i] {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
                    static WARNED: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            list = host.id(),
                            "recycle: a detached list was not run; its leases drop without a finish guarantee"
                        );
                    }
                    continue;
                }
                host.release_into(&mut scratch_chunks, &mut leases);
                if projected >= IDLE_MOST.0 {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                    continue;
                }
                // `release_into` already drained `host`'s scratch chunks into `scratch_chunks`.
                debug_assert_eq!(host.scratch_kept(), 0);
                to_idle.push((host, 0u64));
                projected += 1;
            }
        }

        crate::descriptors::stage::Live::end_many(live_batch);
        crate::host::give_chunks(scratch_chunks);
        crate::allocators::release_leases_batch(leases);
        if !states.is_empty() {
            let mut spare = SPARE_STATES.lock_or_poison();
            for state in states {
                if spare.len() >= IDLE_MOST.0 {
                    break;
                }
                spare.push(state);
            }
        }
        if !to_idle.is_empty() {
            let mut idle = IDLE.lock_or_poison();
            for (host, bytes) in to_idle {
                if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
                    idle.0.push(Idle(host, bytes));
                    idle.1 += bytes;
                } else {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                }
            }
        }
        dynamic_batch.clear();
        live_batch.clear();
        ran_mask.clear();
    });
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are given back
/// (their allocators with them) and kept for [`fresh_list`] and
/// [`spare_list`].
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    recycle_flights(vec![(lists, ran)]);
}

/// Batched version of [`recycle`] for `larp-land` and frame-reset draining:
/// releases dynamic descriptors, `Live` serials, scratch chunks, allocator
/// leases, spare states, and idle lists for all landed flights in one pass.
pub(crate) fn recycle_batch(landed: Vec<(std::time::Instant, Vec<Detached>, Vec<usize>)>) {
    if landed.is_empty() {
        return;
    }
    let mut lists_vec = Vec::with_capacity(landed.len());
    let mut orders_vec = Vec::with_capacity(landed.len());
    for (_, lists, order) in landed {
        lists_vec.push(lists);
        orders_vec.push(order);
    }
    let flights: Vec<(Vec<Detached>, &[usize])> = lists_vec
        .into_iter()
        .zip(orders_vec.iter().map(Vec::as_slice))
        .collect();
    recycle_flights(flights);
}

/// A wait for a memory value recorded into list `this`: the list is cut
/// there (`crate::queue`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
///
/// The host list after a wait begins with no barrier: what another queue
/// wrote before the value, ordered on the console by the signal and the
/// wait alone, ran in an earlier `ExecuteCommandLists` call, whose
/// completion orders it (`crate::barriers`, the module header).
///
/// A bottom-of-pipe value write that a queue may wait for ends its host
/// list too ([`end_at_write`]), so that a waiter goes behind what was
/// recorded before the write and nothing after it.
pub(super) fn cut(this: This, wait: ValueWait) {
    cut_with(this, wait, crate::pix::forward_enabled(), fresh_list);
}

/// Closes `list`'s current host list, pushes it onto `list.earlier` with its
/// prior gate waits, installs `fresh` with `next_gate`, and replays draw state,
/// open queries, and PIX markers onto the new host list.
fn close_part(
    list: &mut List,
    fresh: crate::host::HostList,
    next_gate: Vec<ValueWait>,
    end_at_write: bool,
    forward_pix: bool,
) {
    let Some(current) = list.host.as_ref() else {
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    if end_at_write {
        current.end_at_write();
    }
    current.close();
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, next_gate);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state.replay(host);
        crate::query::take_over(host, open);
        replay_open_pix_if(list, host, forward_pix);
    }
}

pub(super) fn cut_with(
    this: This,
    wait: ValueWait,
    forward_pix: bool,
    make_fresh: impl FnOnce() -> Option<crate::host::HostList>,
) {
    waited_at(&wait);
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = make_fresh() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("command lists: no host list for the part after a wait; the wait moves to the part's start (said once)"));
        list.gate.push(wait);
        return;
    };
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(
            parts = list.earlier.len() + 2,
            "command lists: a list is cut at a wait for a memory value"
        );
    }
    close_part(list, fresh, vec![wait], false, forward_pix);
}

/// The memory value waits have named, as the 8-byte words they read: a
/// bottom-of-pipe value write into one of them ends its host list
/// ([`end_at_write`]). The title waits for values in slots it keeps for
/// the purpose and writes them every frame (its cross-queue fences), so a
/// slot is named by the first frame's waits; a write into a slot no wait
/// has named yet counts when its flight has run, later than its place,
/// never earlier.
pub(super) static WAITED: std::sync::RwLock<Option<std::collections::HashSet<u64>>> =
    std::sync::RwLock::new(None);
static HAS_WAITED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Notes the memory `wait` reads ([`WAITED`]).
pub(super) fn waited_at(wait: &ValueWait) {
    let (address, bytes) = wait.place();
    if address == 0 {
        return;
    }
    let start = address as u64 & !7;
    let end = address as u64 + bytes as u64;
    if HAS_WAITED.load(std::sync::atomic::Ordering::Acquire) {
        let waited = WAITED.read_or_poison();
        if let Some(words) = waited.as_ref()
            && (start..end).step_by(8).all(|word| words.contains(&word))
        {
            return;
        }
    }
    let mut waited = WAITED.write_or_poison();
    let words = waited.get_or_insert_with(Default::default);
    for word in (start..end).step_by(8) {
        words.insert(word);
    }
    HAS_WAITED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether a value wait has named any of the `bytes` at `address`
/// ([`WAITED`]).
pub(super) fn waited(address: u64, bytes: usize) -> bool {
    if !HAS_WAITED.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let waited = WAITED.read_or_poison();
    let Some(words) = waited.as_ref() else {
        return false;
    };
    (address & !7..address + bytes as u64)
        .step_by(8)
        .any(|word| words.contains(&word))
}

/// A bottom-of-pipe value write into memory a value wait has named
/// ([`WAITED`]), recorded into list `this`: on the console it is made when
/// the work recorded before it in the queue has run, and a queue waiting
/// for it goes on from there, while the work recorded after it runs on.
/// So the host list so far takes the write as its last thing, is closed
/// and kept as a part of its own ([`Part`], with no wait before the part
/// after it), and the title's calls record into a new host list from here
/// on, which takes what the title set so far, as at a wait ([`cut`]). The
/// submission sends the lists in groups, a fence signal behind each list
/// that ends at such a write (`crate::host::Host::submit`), and a queue
/// waiting for the value goes behind that signal.
///
/// With nothing recorded since a part that ended at a write, and no wait
/// between, the write joins that part: nothing lies between the two
/// places. Without a new host list the write stays in the host list it was
/// recorded in and counts when that one has run (said once, counted).
pub(super) fn end_at_write(this: This, address: u64, what: Written, bytes: usize) {
    end_at_write_with(
        this,
        address,
        what,
        bytes,
        crate::pix::forward_enabled(),
        fresh_list,
    );
}

pub(super) fn end_at_write_with(
    this: This,
    address: u64,
    what: Written,
    bytes: usize,
    forward_pix: bool,
    make_fresh: impl FnOnce() -> Option<crate::host::HostList>,
) {
    use crate::queues::{WRITE_ENDED, WRITE_JOINED, WRITE_NO_LIST, write};
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if list.gate.is_empty()
        && current.untouched()
        && let Some(last) = list.earlier.last()
        && last.host.ends_at_write()
    {
        defer_write_on(&last.host, address, what, bytes);
        write(WRITE_JOINED);
        return;
    }
    defer_write_on(current, address, what, bytes);
    let Some(fresh) = make_fresh() else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "command lists: no host list for the part after a bottom-of-pipe write; it counts when its list has run \
                 (said once)"
            )
        });
        write(WRITE_NO_LIST);
        return;
    };
    static ENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(
            parts = list.earlier.len() + 2,
            address = format_args!("{address:#x}"),
            "command lists: a host list ends at a bottom-of-pipe write a queue may wait for"
        );
    }
    close_part(list, fresh, Vec::new(), true, forward_pix);
    write(WRITE_ENDED);
}

/// Whether title list `list` recorded a wait for a memory value: then a
/// submission gives it to its queue part by part ([`detach_parts`]).
pub(super) fn waits_in(list: &List) -> bool {
    !list.gate.is_empty() || list.earlier.iter().any(|p| !p.waits.is_empty())
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    waits_in(unsafe { &*this.cast::<List>() })
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has no wait and its host lists are in the entry being filled;
/// otherwise the second naming is dropped (logged once).
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its host lists are (entry, places), or none
    // for a list with a wait.
    let mut seen: Vec<(This, Option<(usize, Vec<usize>)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some((_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, places)) if entry + 1 == parts.len() => {
                    parts[*entry].2.extend_from_slice(places)
                }
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            "command lists: a list named twice by a submission that waits for memory values runs once \
                             (said once)"
                        )
                    });
                }
            }
            continue;
        }
        let Some(TakenHost {
            host,
            earlier,
            gate,
            uploads,
            state,
        }) = take_host(this, true, spare_list)
        else {
            continue;
        };
        let single = gate.is_empty() && earlier.iter().all(|part| part.waits.is_empty());
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: None,
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: Some(state),
            },
        ));
        let mut places = Vec::new();
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            places.push(place);
        }
        seen.push((this, single.then(|| (parts.len() - 1, places))));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// A submission takes `host`, the first host list of title list `list`:
/// it is told what the title's list holds that the host lists do not show
/// ([`crate::host::Repeat`]). A list submitted again with no reset since
/// (the title's setup lists, recorded once) has a host side given back by
/// then, holding nothing (it is not run): what its first submission ran is
/// not run again, but its pipeline syncs are ([`crate::host::Host`]'s
/// submission).
pub(super) struct TakenHost {
    pub(super) host: crate::host::HostList,
    pub(super) earlier: Vec<Part>,
    pub(super) gate: Vec<ValueWait>,
    pub(super) uploads: Vec<Vec<u8>>,
    pub(super) state: crate::draw::State,
}

/// Replaces `this`'s host list and draw state with fresh spares and returns its
/// recorded host list, earlier parts, uploads, draw state, and (when requested)
/// gate waits.
pub(super) fn take_host(
    this: This,
    take_gate: bool,
    make_fresh: impl FnOnce() -> Option<crate::host::HostList>,
) -> Option<TakenHost> {
    take_host_with(this, take_gate, make_fresh, spare_state)
}

fn take_host_with(
    this: This,
    take_gate: bool,
    make_fresh: impl FnOnce() -> Option<crate::host::HostList>,
    make_state: impl FnOnce() -> crate::draw::State,
) -> Option<TakenHost> {
    let fresh = make_fresh()?;
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it until the title resets it.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let host = list.host.replace(fresh)?;
    taking(list, list.earlier.first().map_or(&host, |part| &part.host));
    let earlier = std::mem::take(&mut list.earlier);
    let gate = if take_gate {
        std::mem::take(&mut list.gate)
    } else {
        Vec::new()
    };
    let uploads = std::mem::take(&mut list.uploads);
    let spare = make_state();
    let state = std::mem::replace(&mut list.state, spare);
    Some(TakenHost {
        host,
        earlier,
        gate,
        uploads,
        state,
    })
}

pub(super) fn taking(list: &List, host: &crate::host::HostList) {
    use std::sync::atomic::Ordering::Relaxed;
    let again = list.taken.swap(true, Relaxed);
    if !again {
        list.worked.store(!host.untouched(), Relaxed);
    }
    host.mark(crate::host::Repeat {
        syncs: list.syncs.load(Relaxed) > 0,
        again,
        worked: again && list.worked.load(Relaxed),
    });
}

/// Counts unique non-null list pointers in `lists` so [`detach`] can pop the
/// exact number of spare host lists and draw states in two batch lock holds.
fn count_unique_non_null(lists: &[This]) -> usize {
    let mut count = 0usize;
    for (i, &this) in lists.iter().enumerate() {
        if !this.is_null() && !lists[..i].contains(&this) {
            count += 1;
        }
    }
    count
}

/// Takes the host sides of submitted lists without waits for memory values
/// (each once, however often the submission names it) and leaves each list
/// a closed host list for its next reset ([`spare_list`]): what was taken,
/// and which of them run in what order. A list cut at its bottom-of-pipe
/// writes ([`end_at_write`]) gives its parts in order, its upload memory and
/// draw state going with the last.
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let unique = count_unique_non_null(lists);
    if unique == 0 {
        return (Vec::new(), Vec::new());
    }
    // Batch-pop spares in two lock holds instead of 2 per list (up to ~426/frame).
    let mut idle_batch = take_idle_lists(unique);
    let mut state_batch = take_spare_states(unique);
    let mut taken: Vec<Detached> = Vec::with_capacity(unique);
    // The lists taken, with their slice `(start, len)` inside `order` (zero per-list allocs).
    let mut seen: Vec<(This, usize, usize)> = Vec::with_capacity(unique);
    let mut order = Vec::with_capacity(lists.len());
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, start, len)) = seen.iter().find(|(t, _, _)| *t == this) {
            order.extend_from_within(start..start + len);
            continue;
        }
        let Some(TakenHost {
            host,
            earlier,
            gate: _,
            uploads,
            state,
        }) = take_host_with(
            this,
            false,
            || idle_batch.pop().or_else(new_spare_list),
            || state_batch.pop().unwrap_or_default(),
        )
        else {
            continue;
        };
        let start = order.len();
        for part in earlier {
            order.push(taken.len());
            taken.push(Detached {
                host: part.host,
                _uploads: Vec::new(),
                _state: None,
            });
        }
        order.push(taken.len());
        taken.push(Detached {
            host,
            _uploads: uploads,
            _state: Some(state),
        });
        seen.push((this, start, order.len() - start));
    }
    return_idle_lists(idle_batch);
    return_spare_states(state_batch);
    (taken, order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

#[cfg(test)]
mod detach_batch_tests {
    use super::*;

    #[test]
    fn count_unique_non_null_ignores_nulls_and_duplicates() {
        let a = 0x100usize as This;
        let b = 0x200usize as This;
        let null = std::ptr::null();
        assert_eq!(count_unique_non_null(&[]), 0);
        assert_eq!(count_unique_non_null(&[null, null]), 0);
        assert_eq!(count_unique_non_null(&[a, null, b, a, b, null]), 2);
    }

    #[test]
    fn spare_state_batch_roundtrip_preserves_available_count() {
        let mut states = Vec::new();
        for _ in 0..3 {
            states.push(crate::draw::State::default());
        }
        return_spare_states(states);
        let got = take_spare_states(2);
        assert_eq!(got.len(), 2);
        return_spare_states(got);
        let rest = take_spare_states(3);
        assert!(rest.len() >= 2);
    }

    #[test]
    fn build_ran_mask_handles_duplicates_and_out_of_bounds_indices() {
        let mut mask = vec![true, true, true, true];
        build_ran_mask(5, &[3, 0, 3, 99, 1], &mut mask);
        assert_eq!(mask, vec![true, true, false, true, false]);
        build_ran_mask(2, &[], &mut mask);
        assert_eq!(mask, vec![false, false]);
    }
}
