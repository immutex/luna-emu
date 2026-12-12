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

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU, marking the draw state used (a reset that may skip a
/// redundant clear on a recycled spare must not skip a mutated one).
fn with_state_raw(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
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
    f(list, state);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU: the direct call, as recording has always run it (the
/// deferred-queue experiment was removed: default off, unmeasured).
pub(crate) fn with_state(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    with_state_now(this, f);
}

/// Runs `f` at once with the host list and draw state: for a call whose
/// answer the title waits for, or that reads the title's memory as it runs.
pub(crate) fn with_state_now(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    with_state_raw(this, f);
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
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

/// The host list behind a title list, if there is a host GPU.
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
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
    let ptr = this.cast_mut().cast::<List>();
    // SAFETY: one of our lists, by its table; single-threaded while recording.
    let host = unsafe { (*ptr).host.as_ref() }?;
    // SAFETY: disjoint field from `host`.
    let state = unsafe { &mut *std::ptr::addr_of_mut!((*ptr).state) };
    Some(f(host, state))
}
