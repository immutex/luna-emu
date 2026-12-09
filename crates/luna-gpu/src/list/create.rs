use super::access::*;
use super::vtable::*;
use super::*;

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    pub(super) kind: u32,
    pub(super) flags: u32,
    pub(super) nodes: u32,
    pub(super) barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command lists: console command list made");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
pub(super) fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command lists: made");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        host: crate::host::host().and_then(|h| match h.new_list() {
            Ok(mut list) => {
                list.mark_title();
                Some(list)
            }
            Err(e) => {
                tracing::warn!(error = %e, "command lists: no host command list");
                None
            }
        }),
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        earlier: Vec::new(),
        gate: Vec::new(),
        taken: std::sync::atomic::AtomicBool::new(false),
        worked: std::sync::atomic::AtomicBool::new(false),
        syncs: std::sync::atomic::AtomicU32::new(0),
        open_events: std::sync::Mutex::new(OpenEvents::default()),
    });
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

pub(super) extern "system" fn allocator_query(
    this: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
pub(super) extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
pub(super) extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

pub(super) extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
pub(super) extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
pub(super) extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
pub(super) extern "system" fn close(this: This) -> HRESULT {
    let _zone = luna_tracy::zone!("list: close");
    if let Some(host) = host_list(this) {
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(host) as usize);
        host.close();
    }
    S_OK
}
pub(super) extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    luna_tracy::title_thread_name("title: records lists");
    recording_priority();
    let _zone = luna_tracy::zone!("list: reset");
    crate::dlssfg::discard_recording(this);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock_or_poison().clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
        list.taken
            .store(false, std::sync::atomic::Ordering::Relaxed);
        list.worked
            .store(false, std::sync::atomic::Ordering::Relaxed);
        list.syncs.store(0, std::sync::atomic::Ordering::Relaxed);
        list.open_events
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
    with_state(this, |host, state| {
        crate::descriptor::host::clear_list_memo(std::ptr::from_ref(host) as usize);
        host.reset();
        crate::cardzones::own(host, crate::cardzones::START);
        state.reset(pipeline);
    });
    S_OK
}

/// The title's recording threads (`LARP_OPT_RECORD_PRIORITY`, opt-in): a
/// thread that resets one of the title's lists, below
/// `THREAD_PRIORITY_HIGHEST`, is raised to it for as long as the setting
/// asks, and put back to the priority it had when it no longer does.
///
/// The title runs its fourteen job threads at `HIGHEST` and the threads
/// that record its lists at `NORMAL`. On the console each has a processor
/// of its own; on a host with fewer cores than the title keeps busy (an
/// 8-core Ryzen 7 3700X: the process held ~92% of all 16 hardware threads
/// in the city) the scheduler lets any ready job thread go first, and the
/// long recording tasks at the end of a frame wait. Measured there
/// (RTX 3080, A/B/A/B, frame time against draws): 2.3 ms less a frame
/// (+-0.45). Only the recording threads are touched: a thread already at
/// `HIGHEST` or above (the render thread) is left as it is, and nothing is
/// ever lowered below where it was.
///
/// `1` (or `on`) raises them for the run; `ab` switches the setting at
/// every frame-rate line of the log, which then says which way the frames
/// above it ran, for an A/B measurement in one run; unset, `0` or anything
/// else leaves every thread as the title made it.
pub(super) fn recording_priority() {
    if opt_record_priority() == 0 {
        return;
    }
    let want = record_priority_wanted();
    #[cfg(not(windows))]
    let _ = want;
    #[cfg(windows)]
    {
        use std::cell::Cell;
        use windows::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority,
            THREAD_PRIORITY, THREAD_PRIORITY_HIGHEST,
        };
        /// Not looked at yet.
        const UNSEEN: i32 = i32::MIN;
        /// At `HIGHEST` or above already, or its priority unreadable: left
        /// as it is for the run.
        const LEFT: i32 = i32::MAX;
        thread_local! {
            /// `UNSEEN`, `LEFT`, or the priority the thread had when it was
            /// raised.
            static RAISED_FROM: Cell<i32> = const { Cell::new(UNSEEN) };
            /// Whether this thread was named in the log yet.
            static NAMED: Cell<bool> = const { Cell::new(false) };
        }
        RAISED_FROM.with(|from| {
            let was = from.get();
            if was == LEFT || (!want && was == UNSEEN) {
                return;
            }
            // SAFETY: the pseudo-handle of this thread.
            unsafe {
                let thread = GetCurrentThread();
                if want && was == UNSEEN {
                    // `THREAD_PRIORITY_ERROR_RETURN` is i32::MAX: left alone.
                    let now = GetThreadPriority(thread);
                    let raised = now < THREAD_PRIORITY_HIGHEST.0
                        && SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST).is_ok();
                    from.set(if raised { now } else { LEFT });
                    // Once a thread (eight at most): which threads these
                    // are, for a trace of the scheduler beside the log.
                    if !NAMED.with(|n| n.replace(true)) {
                        tracing::info!(
                            thread = GetCurrentThreadId(),
                            priority = now,
                            "recording threads: a thread that records the title's lists {}",
                            if raised {
                                "raised to HIGHEST"
                            } else {
                                "left as it is"
                            },
                        );
                    }
                } else if !want
                    && was != UNSEEN
                    && SetThreadPriority(thread, THREAD_PRIORITY(was)).is_ok()
                {
                    from.set(UNSEEN);
                }
            }
        });
    }
}

pub(super) static RECORD_PRIORITY: std::sync::OnceLock<u8> = std::sync::OnceLock::new();

pub(super) fn record_priority_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") => 1,
        Some(v) if v.eq_ignore_ascii_case("ab") => 2,
        _ => 0,
    }
}

pub(super) fn opt_record_priority() -> u8 {
    *RECORD_PRIORITY.get_or_init(|| {
        let mode =
            record_priority_mode(luna_core::config::env_var("OPT_RECORD_PRIORITY").as_deref());
        tracing::info!(
            mode,
            "perf: title recording threads at HIGHEST priority (LUNA_OPT_RECORD_PRIORITY)"
        );
        mode
    })
}

/// `LUNA_OPT_RECORD_PRIORITY=ab`: whether the recording threads run raised
/// until the next frame-rate line.
pub(super) static RECORD_PRIORITY_PHASE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// Whether the recording threads are to run raised now ([`recording_priority`]).
pub(super) fn record_priority_wanted() -> bool {
    match opt_record_priority() {
        0 => false,
        1 => true,
        _ => RECORD_PRIORITY_PHASE.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// At each frame-rate line of the log: with `LUNA_OPT_RECORD_PRIORITY=ab`,
/// says how the recording threads ran over its frames and switches for the
/// next ones (each thread follows at its next list reset).
pub(crate) fn record_priority_line() {
    if RECORD_PRIORITY.get().copied().unwrap_or(0) != 2 {
        return;
    }
    let was = RECORD_PRIORITY_PHASE.fetch_xor(true, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        "recording threads (LUNA_OPT_RECORD_PRIORITY=ab): {} over the frames of the line above, {} from now",
        if was {
            "raised"
        } else {
            "as the title made them"
        },
        if was {
            "as the title made them"
        } else {
            "raised"
        },
    );
}
