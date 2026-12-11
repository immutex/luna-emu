use super::counts::*;
use super::detach::*;
use super::vtable::*;
use super::*;

#[repr(C)]
pub(super) struct Allocator {
    pub(super) object: Object,
    pub(super) kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
pub(super) struct List {
    pub(super) object: Object,
    pub(super) kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    pub(super) put: [u64; 5],
    pub(super) reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    pub(super) graphics_root_headers: [u32; 128],
    pub(super) compute_root_headers: [u32; 128],
    pub(super) pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    pub(super) newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    /// Command lists are recorded by one thread at a time (same invariant as
    /// `earlier`, `gate`, `cut`, `detach`, and `reset`), so these avoid
    /// per-call OS mutex overhead.
    pub(super) uploads: Vec<Vec<u8>>,
    /// Commands recorded and not yet run on the host list ([`with_state`]),
    /// in order; empty unless `LARP_DEFER_RECORD` queues them. Its own
    /// mutex guards only this vec: `state` stays bare, as above.
    pub(super) queued: std::sync::Mutex<Vec<Op>>,
    /// A [`drain`] of this list is running (on the recording thread, or the
    /// submission thread after its close): a nested drain is skipped and
    /// the running one takes the nested batch next, in order.
    pub(super) draining: std::sync::atomic::AtomicBool,
    pub(super) host: Option<crate::host::HostList>,
    pub(super) state: crate::draw::State,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    pub(super) earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    pub(super) gate: Vec<ValueWait>,
    /// A submission took the host side since the title last reset the
    /// list; then whether what it took did work besides the title's
    /// pipeline syncs (`crate::host::HostList::untouched`).
    pub(super) taken: std::sync::atomic::AtomicBool,
    pub(super) worked: std::sync::atomic::AtomicBool,
    /// The title's waits for earlier work (pipeline sync 0x420) recorded
    /// since its last reset ([`sync_wait`]).
    pub(super) syncs: std::sync::atomic::AtomicU32,
    /// Open PIX `BeginEvent` names and overflow count currently active on this
    /// title list, kept when `pix::forward_enabled()` so host list splits
    /// (`cut` / `end_at_write`) preserve the event stack on the replacement host
    /// list and excess `EndEvent`s consume overflowed `BeginEvent`s first.
    pub(super) open_events: std::sync::Mutex<OpenEvents>,
}

#[derive(Default)]
pub(super) struct OpenEvents {
    pub(super) names: Vec<String>,
    pub(super) overflow: u32,
}

impl OpenEvents {
    pub(super) fn clear(&mut self) {
        self.names.clear();
        self.overflow = 0;
    }
}

impl Drop for List {
    fn drop(&mut self) {
        crate::dlssfg::discard_recording(std::ptr::from_ref(self).cast());
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
pub(super) struct Part {
    pub(super) waits: Vec<ValueWait>,
    pub(super) host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// A command of the title's for its host list, run later in order
/// ([`with_state`]).
type Op = Box<dyn FnOnce(&crate::host::HostList, &mut crate::draw::State) + Send>;

/// A title object handle a queued command carries as it is, unread until
/// the command runs: its lifetime is the command's run's to answer for.
pub(super) struct Carried(pub(super) This);
// SAFETY: a handle of the layer's objects (a raw pointer), used under the
// list's order.
unsafe impl Send for Carried {}
impl Carried {
    pub(super) fn take(self) -> This {
        self.0
    }
}

/// [`Carried`]s: the descriptor heaps a queued `set_heaps` carries.
pub(super) struct CarriedVec(pub(super) Vec<This>);
// SAFETY: as [`Carried`].
unsafe impl Send for CarriedVec {}
impl CarriedVec {
    pub(super) fn take(self) -> Vec<This> {
        self.0
    }
}

/// The `LARP_DEFER_RECORD` mode (see [`defer`]): off (the title's direct
/// calls, as without the switch), at-once (queued, run at once) or lazy
/// (run only when the host list is read).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Defer {
    /// The title's direct calls, as without the switch.
    Off,
    /// Queued, and run at once.
    AtOnce,
    /// Run only when the host list is read.
    Lazy,
}

/// The deferred-recording mode: `worker`/`3` (a future worker-pool stage)
/// fall back to lazy for now, said once here.
pub(super) fn defer() -> Defer {
    static MODE: std::sync::OnceLock<Defer> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let value = luna_core::config::env_var("DEFER_RECORD")
            .map(|v| v.trim().to_ascii_lowercase());
        let mode = match value.as_deref() {
            Some("1" | "on") => Defer::AtOnce,
            Some("lazy" | "2") => Defer::Lazy,
            Some("worker" | "3") => {
                tracing::info!(
                    "perf: LARP_DEFER_RECORD=worker: no worker pool yet; the queue runs lazily on the title thread"
                );
                Defer::Lazy
            }
            _ => Defer::Off,
        };
        if mode != Defer::Off {
            tracing::info!(
                mode = ?mode,
                "perf: title commands through a queue on their list (LARP_DEFER_RECORD; 1 at once, 2 lazy)"
            );
        }
        mode
    })
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU, marking the draw state dirty unless `mark_used` is
/// false (a reset that may skip a redundant clear on a recycled spare).
fn with_state_raw(
    this: This,
    mark_used: bool,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    if this.is_null() {
        return;
    }
    let ptr = this.cast_mut().cast::<List>();
    // SAFETY: the title passes one of our lists; a command list is recorded
    // by one thread at a time and `host` / `state` are disjoint fields.
    let Some(list) = (unsafe { (*ptr).host.as_ref() }) else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: disjoint from `host`; single-threaded per list while recording.
    let state = unsafe { &mut *std::ptr::addr_of_mut!((*ptr).state) };
    if mark_used {
        state.mark_used();
    }
    f(list, state);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU. With `LARP_DEFER_RECORD` the command is queued on the
/// list ([`List::queued`]) and run by [`drain`] — at once in mode 1, only
/// when the host list is read in mode 2; `f` owns all it reads of the
/// title's call.
// The `Send + 'static` bound is the queue's ownership requirement. With
// the switch off this is the direct call it was (`with_state_now`), and
// callers holding borrowed slices branch on [`defer`] to stay borrowed
// there (`list::state`), so the off path copies nothing for them.
pub(crate) fn with_state(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) + Send + 'static,
) {
    if defer() == Defer::Off {
        return with_state_now(this, f);
    }
    if host_list_raw(this).is_none() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let queued = unsafe { &(*this.cast::<List>()).queued };
    queued.lock_or_poison().push(Box::new(f));
    if defer() == Defer::AtOnce {
        drain(this);
    }
}

/// Runs the commands queued on a title list ([`with_state`]), in order:
/// before anything reads or records its host list but through the queue.
/// Off, there is nothing queued and this does nothing.
pub(super) fn drain(this: This) {
    if this.is_null() || defer() == Defer::Off {
        return;
    }
    let ptr = this.cast_mut().cast::<List>();
    // SAFETY: the title passes one of our lists; a command list is recorded
    // by one thread at a time and `host` / `state` are disjoint fields.
    let Some(list) = (unsafe { (*ptr).host.as_ref() }) else {
        return;
    };
    // An op that reaches a drain point again (a nested `host_list`) must
    // not run a second batch inside this one: the batch out is already
    // taken, and a nested `&mut State` would alias this one. The nested
    // drain returns; this loop takes what it queued next, in order.
    struct Guard(*const std::sync::atomic::AtomicBool);
    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: the flag this drain set, cleared as it leaves.
            unsafe { (*self.0).store(false, std::sync::atomic::Ordering::Release) };
        }
    }
    let draining = unsafe { &(*ptr).draining };
    if draining.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let _guard = Guard(draining);
    loop {
        // SAFETY: as above; the vec is taken whole (double-buffered), so
        // commands queued while these run go in the next batch, in order.
        let queued = unsafe { &(*ptr).queued };
        let ops = std::mem::take(&mut *queued.lock_or_poison());
        if ops.is_empty() {
            return;
        }
        // SAFETY: disjoint from `host`; single-threaded per list while
        // recording (a lazy drain at submission is after its close, as
        // `replay` already runs the state there).
        let state = unsafe { &mut *std::ptr::addr_of_mut!((*ptr).state) };
        state.mark_used();
        for op in ops {
            op(list, state);
        }
    }
}

/// [`with_state`] at once, after what is queued: for a call whose answer
/// the title waits for, or that reads the title's memory as it runs,
/// and for the work itself when the switch is off.
pub(crate) fn with_state_now(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    drain(this);
    with_state_raw(this, true, f);
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        drain(this);
        if this.is_null() {
            continue;
        }
        let ptr = this.cast_mut().cast::<List>();
        // SAFETY: the title passes our lists, closed during submission.
        let list = unsafe { &*ptr };
        if !waits_in(list) {
            // SAFETY: disjoint field, closed list during submission.
            unsafe { (*std::ptr::addr_of_mut!((*ptr).state)).tables_done() };
        }
    }
}

/// The host lists a title list was recorded into, as the addresses the
/// host knows them by: its earlier parts, then the one it records in.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_parts(this: This) -> Vec<usize> {
    use windows::core::Interface;
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    (list
        .earlier
        .iter()
        .map(|p| &p.host)
        .chain(list.host.as_ref()))
    .map(|h| h.list.as_raw() as usize)
    .collect()
}

/// The host list behind a title list, if there is a host GPU: what is
/// queued on it run first ([`drain`]).
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    drain(this);
    host_list_raw(this)
}

/// [`host_list`] without running the queue.
fn host_list_raw<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// All the host lists a closed title list was recorded into, in order: its
/// earlier parts (cut at its value writes and waits), then its current
/// one. For a submission that runs them at once, which takes only lists
/// without waits.
pub(crate) fn host_lists_of<'a>(this: This) -> Vec<&'a crate::host::HostList> {
    drain(this);
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    list.earlier
        .iter()
        .map(|p| &p.host)
        .chain(list.host.as_ref())
        .collect()
}

/// Runs `f` on the host list and draw state of the title's list `this`, if it is one of
/// ours (its function table is ours) and has a host list: for work of the layer's that a
/// hooked call of the title records in the middle of the list (`crate::rt`).
pub(crate) fn with_recording<R>(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) -> R,
) -> Option<R> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes a command list, ours or not: an object whose first field is
    // its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    if table != LIST_FUNCTIONS.0.as_ptr().cast() && table != NEWER_LIST_FUNCTIONS.0.as_ptr().cast()
    {
        return None;
    }
    drain(this);
    let ptr = this.cast_mut().cast::<List>();
    // SAFETY: one of our lists, by its table; single-threaded while recording.
    let host = unsafe { (*ptr).host.as_ref() }?;
    // SAFETY: disjoint field from `host`.
    let state = unsafe { &mut *std::ptr::addr_of_mut!((*ptr).state) };
    state.mark_used();
    Some(f(host, state))
}
