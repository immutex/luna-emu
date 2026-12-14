use super::*;
use std::sync::Barrier;

fn manual_queue() -> *const Queue {
    let mut q = std::ptr::null();
    assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
    assert!(!q.is_null());
    q
}

#[test]
fn pending_with_cancel_before_worker_finishes_does_not_uaf_or_corrupt_reused_block() {
    let q = manual_queue();
    let mut block = Box::new(AsyncBlock {
        queue: q,
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    });
    let identity = 0x1111usize as *const c_void;
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();

    assert_eq!(
        pending_with(&mut *block, identity, move || {
            let _ = rx.recv();
            let _ = done_tx.send(());
            Ok(vec![1, 2, 3, 4])
        }),
        S_OK
    );
    assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);

    // Cancel while the worker is still blocked: triggers OP_CLEANUP immediately.
    XAsyncCancel(&mut *block);
    assert_eq!(XAsyncGetStatus(&mut *block, false), E_ABORT);

    // Immediately reuse the exact same AsyncBlock for a new pending call.
    let (tx2, rx2) = std::sync::mpsc::channel::<()>();
    let identity2 = 0x2222usize as *const c_void;
    assert_eq!(
        pending_with(&mut *block, identity2, move || {
            let _ = rx2.recv();
            Ok(vec![9, 8])
        }),
        S_OK
    );

    // Let the first (canceled) worker complete; it must not UAF or complete call #2.
    tx.send(()).unwrap();
    done_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);

    // Now complete call #2 and verify its exact result.
    tx2.send(()).unwrap();
    assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);
    let mut out = [0u8; 2];
    let mut used = 0usize;
    assert_eq!(
        XAsyncGetResult(
            &mut *block,
            identity2,
            out.len(),
            out.as_mut_ptr().cast(),
            &mut used
        ),
        S_OK
    );
    assert_eq!(used, 2);
    assert_eq!(out, [9, 8]);
    XTaskQueueCloseHandle(q);
}

#[test]
fn get_result_claims_call_exclusively_under_concurrent_callers() {
    let q = manual_queue();
    let identity = 0x3333usize as *const c_void;
    for _ in 0..32 {
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        assert_eq!(
            finished_with(&mut *block, identity, Ok(vec![0xDE, 0xAD, 0xBE, 0xEF])),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);

        // A too-small buffer must fail without consuming the call.
        let mut tiny = [0u8; 2];
        assert_eq!(
            XAsyncGetResult(
                &mut *block,
                identity,
                tiny.len(),
                tiny.as_mut_ptr().cast(),
                std::ptr::null_mut()
            ),
            E_NOT_SUFFICIENT_BUFFER
        );

        let block_addr = (&mut *block as *mut AsyncBlock) as usize;
        let id_addr = identity as usize;
        let barrier = Arc::new(Barrier::new(2));
        let b1 = barrier.clone();
        let t1 = std::thread::spawn(move || {
            let mut buf = [0u8; 4];
            b1.wait();
            let hr = XAsyncGetResult(
                block_addr as *mut AsyncBlock,
                id_addr as *const c_void,
                buf.len(),
                buf.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            );
            (hr, buf)
        });
        let mut buf2 = [0u8; 4];
        barrier.wait();
        let hr2 = XAsyncGetResult(
            &mut *block,
            identity,
            buf2.len(),
            buf2.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        );
        let (hr1, buf1) = t1.join().unwrap();

        assert!(
            (hr1 == S_OK && buf1 == [0xDE, 0xAD, 0xBE, 0xEF] && hr2 == E_ILLEGAL_METHOD_CALL)
                || (hr2 == S_OK
                    && buf2 == [0xDE, 0xAD, 0xBE, 0xEF]
                    && hr1 == E_ILLEGAL_METHOD_CALL),
            "unexpected results: hr1={hr1:#x} hr2={hr2:#x}"
        );
    }
    XTaskQueueCloseHandle(q);
}

#[test]
fn delayed_callback_on_terminated_queue_runs_canceled_and_is_not_enqueued() {
    extern "system" fn cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: points to an `AtomicUsize` kept alive until after terminate returns.
        let flag = unsafe { &*ctx.cast::<AtomicUsize>() };
        flag.store(if canceled { 2 } else { 1 }, Ordering::Release);
    }

    let q = manual_queue();
    let state = Box::new(AtomicUsize::new(0));
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(
            q,
            WORK,
            25,
            (&*state as *const AtomicUsize).cast_mut().cast(),
            Some(cb),
        ),
        S_OK
    );
    assert_eq!(
        XTaskQueueTerminate(q, true, std::ptr::null_mut(), None),
        S_OK
    );

    // With `wait = true`, the delayed callback must ALREADY have run canceled
    // before `XTaskQueueTerminate` returns.
    assert_eq!(
        state.load(Ordering::Acquire),
        2,
        "delayed callback must complete with canceled=true before wait=true returns"
    );
    assert!(
        !XTaskQueueDispatch(q, WORK, 0),
        "terminated queue must not enqueue delayed task"
    );
    XTaskQueueCloseHandle(q);
}

#[test]
fn terminate_wait_true_cancels_long_delayed_callback_before_termination_callback() {
    struct Ctx {
        events: Mutex<Vec<&'static str>>,
    }
    extern "system" fn delayed_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `Ctx` outlives `XTaskQueueTerminate(wait=true)`.
        let ctx = unsafe { &*ctx.cast::<Ctx>() };
        lock(&ctx.events).push(if canceled {
            "delayed_canceled"
        } else {
            "delayed_ran"
        });
    }
    extern "system" fn term_cb(ctx: *mut c_void) {
        // SAFETY: `Ctx` outlives `XTaskQueueTerminate(wait=true)`.
        let ctx = unsafe { &*ctx.cast::<Ctx>() };
        lock(&ctx.events).push("terminated");
    }

    let q = manual_queue();
    let ctx = Box::new(Ctx {
        events: Mutex::new(Vec::new()),
    });
    let raw_ctx = (&*ctx as *const Ctx).cast_mut().cast();

    // A multi-second delay must be woken promptly on termination rather than
    // blocking for the full delay duration.
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(q, WORK, 5_000, raw_ctx, Some(delayed_cb)),
        S_OK
    );
    let started = Instant::now();
    assert_eq!(XTaskQueueTerminate(q, true, raw_ctx, Some(term_cb)), S_OK);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "termination should wake delayed submissions promptly, took {:?}",
        started.elapsed()
    );
    assert_eq!(*lock(&ctx.events), vec!["delayed_canceled", "terminated"]);
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(q, WORK, 0, raw_ctx, Some(delayed_cb)),
        E_ABORT
    );
    XTaskQueueCloseHandle(q);
}

#[test]
fn terminate_wait_true_blocks_until_in_flight_manual_and_immediate_callbacks_finish() {
    struct InFlightCtx {
        entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        events: Mutex<Vec<&'static str>>,
    }
    extern "system" fn work_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `InFlightCtx` outlives both worker and terminate threads.
        let ctx = unsafe { &*ctx.cast::<InFlightCtx>() };
        assert!(!canceled, "in-flight callback started before termination");
        if let Some(tx) = lock(&ctx.entered_tx).take() {
            let _ = tx.send(());
        }
        if let Some(rx) = lock(&ctx.release_rx).take() {
            let _ = rx.recv();
        }
        lock(&ctx.events).push("in_flight_done");
    }
    extern "system" fn term_cb(ctx: *mut c_void) {
        // SAFETY: `InFlightCtx` outlives terminate.
        let ctx = unsafe { &*ctx.cast::<InFlightCtx>() };
        lock(&ctx.events).push("terminated");
    }

    // Exercise both Mode::Manual (0) and Mode::Immediate (3).
    for mode in [0u32, 3u32] {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(mode, 0, &mut q), S_OK);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let ctx = Arc::new(InFlightCtx {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            events: Mutex::new(Vec::new()),
        });
        let ctx_ptr = Arc::as_ptr(&ctx) as usize;
        let q_addr = q as usize;

        let runner = if mode == 0 {
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK, 0, ctx_ptr as *mut c_void, Some(work_cb)),
                S_OK
            );
            std::thread::spawn(move || {
                assert!(XTaskQueueDispatch(q_addr as *const Queue, WORK, INFINITE));
            })
        } else {
            std::thread::spawn(move || {
                assert_eq!(
                    XTaskQueueSubmitDelayedCallback(
                        q_addr as *const Queue,
                        WORK,
                        0,
                        ctx_ptr as *mut c_void,
                        Some(work_cb),
                    ),
                    S_OK
                );
            })
        };

        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let (term_done_tx, term_done_rx) = std::sync::mpsc::channel();
        let terminator = std::thread::spawn(move || {
            let hr = XTaskQueueTerminate(
                q_addr as *const Queue,
                true,
                ctx_ptr as *mut c_void,
                Some(term_cb),
            );
            let _ = term_done_tx.send(hr);
        });

        assert!(
            term_done_rx
                .recv_timeout(Duration::from_millis(50))
                .is_err(),
            "wait=true must block while mode={mode} callback is in flight"
        );
        assert!(
            lock(&ctx.events).is_empty(),
            "termination callback must not run while mode={mode} callback is in flight"
        );

        release_tx.send(()).unwrap();
        assert_eq!(
            term_done_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            S_OK
        );
        terminator.join().unwrap();
        runner.join().unwrap();

        assert_eq!(*lock(&ctx.events), vec!["in_flight_done", "terminated"]);
        XTaskQueueCloseHandle(q);
    }
}

#[test]
fn terminate_wait_true_tracks_thread_pool_and_serialized_ports() {
    struct PortCtx {
        entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        events: Mutex<Vec<&'static str>>,
    }
    extern "system" fn blocking_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `PortCtx` outlives termination.
        let ctx = unsafe { &*ctx.cast::<PortCtx>() };
        assert!(!canceled, "first callback started before termination");
        if let Some(tx) = lock(&ctx.entered_tx).take() {
            let _ = tx.send(());
        }
        if let Some(rx) = lock(&ctx.release_rx).take() {
            let _ = rx.recv();
        }
        lock(&ctx.events).push("in_flight_done");
    }
    extern "system" fn queued_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `PortCtx` outlives termination.
        let ctx = unsafe { &*ctx.cast::<PortCtx>() };
        lock(&ctx.events).push(if canceled {
            "queued_canceled"
        } else {
            "queued_ran"
        });
    }
    extern "system" fn term_cb(ctx: *mut c_void) {
        // SAFETY: `PortCtx` outlives termination.
        let ctx = unsafe { &*ctx.cast::<PortCtx>() };
        lock(&ctx.events).push("terminated");
    }

    // 1 = Mode::ThreadPool, 2 = Mode::Serialized
    for mode in [1u32, 2u32] {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(mode, mode, &mut q), S_OK);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let ctx = Arc::new(PortCtx {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            events: Mutex::new(Vec::new()),
        });
        let ctx_ptr = Arc::as_ptr(&ctx) as usize;
        let q_addr = q as usize;

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, ctx_ptr as *mut c_void, Some(blocking_cb)),
            S_OK
        );
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        if mode == 2 {
            // Serialized worker is blocked in `blocking_cb`, so this second task stays queued.
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(
                    q,
                    WORK,
                    0,
                    ctx_ptr as *mut c_void,
                    Some(queued_cb),
                ),
                S_OK
            );
        } else {
            // Delayed task on the thread-pool completion port must also cancel before termination ends.
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(
                    q,
                    COMPLETION,
                    5_000,
                    ctx_ptr as *mut c_void,
                    Some(queued_cb),
                ),
                S_OK
            );
        }

        let (term_done_tx, term_done_rx) = std::sync::mpsc::channel();
        let terminator = std::thread::spawn(move || {
            let hr = XTaskQueueTerminate(
                q_addr as *const Queue,
                true,
                ctx_ptr as *mut c_void,
                Some(term_cb),
            );
            let _ = term_done_tx.send(hr);
        });

        assert!(
            term_done_rx
                .recv_timeout(Duration::from_millis(50))
                .is_err(),
            "wait=true must wait for mode={mode} in-flight callback"
        );

        release_tx.send(()).unwrap();
        assert_eq!(
            term_done_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            S_OK
        );
        terminator.join().unwrap();

        let events = lock(&ctx.events).clone();
        assert_eq!(
            events.len(),
            3,
            "unexpected events for mode={mode}: {events:?}"
        );
        assert!(
            events.contains(&"queued_canceled"),
            "missing queued_canceled: {events:?}"
        );
        assert!(
            events.contains(&"in_flight_done"),
            "missing in_flight_done: {events:?}"
        );
        assert_eq!(
            events.last(),
            Some(&"terminated"),
            "terminated must run last: {events:?}"
        );
        XTaskQueueCloseHandle(q);
    }
}

#[test]
fn terminate_wait_false_returns_promptly_and_runs_callback_asynchronously() {
    // Case A: empty queue must NOT invoke the termination callback synchronously.
    struct AsyncOnlyCtx {
        caller_tid: std::thread::ThreadId,
        allow_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        done_tx: Mutex<Option<std::sync::mpsc::Sender<std::thread::ThreadId>>>,
    }
    extern "system" fn async_only_term_cb(ctx: *mut c_void) {
        // SAFETY: `AsyncOnlyCtx` lives until `done_rx` receives.
        let ctx = unsafe { &*ctx.cast::<AsyncOnlyCtx>() };
        if let Some(rx) = lock(&ctx.allow_rx).take() {
            let _ = rx.recv();
        }
        if let Some(tx) = lock(&ctx.done_tx).take() {
            let _ = tx.send(std::thread::current().id());
        }
    }

    let q = manual_queue();
    let (allow_tx, allow_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let ctx = Box::new(AsyncOnlyCtx {
        caller_tid: std::thread::current().id(),
        allow_rx: Mutex::new(Some(allow_rx)),
        done_tx: Mutex::new(Some(done_tx)),
    });
    let raw_ctx = (&*ctx as *const AsyncOnlyCtx).cast_mut().cast();

    // If `async_only_term_cb` were invoked synchronously, it would block on
    // `allow_rx` and never reach `allow_tx.send(())`.
    assert_eq!(
        XTaskQueueTerminate(q, false, raw_ctx, Some(async_only_term_cb)),
        S_OK
    );
    allow_tx.send(()).unwrap();
    let cb_tid = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_ne!(
        cb_tid, ctx.caller_tid,
        "wait=false callback must run asynchronously"
    );
    XTaskQueueCloseHandle(q);

    // Case B: with in-flight work, `wait=false` returns promptly and defers the
    // termination callback until after the in-flight callback completes.
    struct DeferredCtx {
        entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        term_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        events: Mutex<Vec<&'static str>>,
    }
    extern "system" fn in_flight_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `DeferredCtx` lives until after `term_rx` receives.
        let ctx = unsafe { &*ctx.cast::<DeferredCtx>() };
        assert!(!canceled);
        if let Some(tx) = lock(&ctx.entered_tx).take() {
            let _ = tx.send(());
        }
        if let Some(rx) = lock(&ctx.release_rx).take() {
            let _ = rx.recv();
        }
        lock(&ctx.events).push("in_flight_done");
    }
    extern "system" fn deferred_term_cb(ctx: *mut c_void) {
        // SAFETY: `DeferredCtx` lives until after `term_rx` receives.
        let ctx = unsafe { &*ctx.cast::<DeferredCtx>() };
        lock(&ctx.events).push("terminated");
        if let Some(tx) = lock(&ctx.term_tx).take() {
            let _ = tx.send(());
        }
    }

    let mut q2 = std::ptr::null();
    assert_eq!(XTaskQueueCreate(1, 1, &mut q2), S_OK);
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (term_tx, term_rx) = std::sync::mpsc::channel();
    let ctx2 = Box::new(DeferredCtx {
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
        term_tx: Mutex::new(Some(term_tx)),
        events: Mutex::new(Vec::new()),
    });
    let raw_ctx2 = (&*ctx2 as *const DeferredCtx).cast_mut().cast();

    assert_eq!(
        XTaskQueueSubmitDelayedCallback(q2, WORK, 0, raw_ctx2, Some(in_flight_cb)),
        S_OK
    );
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    assert_eq!(
        XTaskQueueTerminate(q2, false, raw_ctx2, Some(deferred_term_cb)),
        S_OK
    );
    assert!(
        term_rx.recv_timeout(Duration::from_millis(50)).is_err(),
        "termination callback must wait for in-flight work even with wait=false"
    );

    release_tx.send(()).unwrap();
    term_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(*lock(&ctx2.events), vec!["in_flight_done", "terminated"]);
    XTaskQueueCloseHandle(q2);
}

/// Reentrant `Terminate`: called from the queue's own work or
/// termination callbacks (the contexts below), under channel
/// timeouts so a wait on itself fails the test instead of hanging.
struct ReenterCtx {
    queue: AtomicUsize,
    events: Mutex<Vec<&'static str>>,
    done: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    inner_ran: AtomicBool,
    term_hr: std::sync::atomic::AtomicI32,
}

fn reenter_ctx() -> Box<ReenterCtx> {
    Box::new(ReenterCtx {
        queue: AtomicUsize::new(0),
        events: Mutex::new(Vec::new()),
        done: Mutex::new(None),
        inner_ran: AtomicBool::new(false),
        term_hr: std::sync::atomic::AtomicI32::new(0),
    })
}

fn reenter_signal(ctx: &ReenterCtx) {
    if let Some(tx) = lock(&ctx.done).as_ref() {
        let _ = tx.send(());
    }
}

extern "system" fn reenter_work_cb(ctx: *mut c_void, _canceled: bool) {
    // SAFETY: `ReenterCtx` lives until the test joins the submitter.
    let ctx = unsafe { &*ctx.cast::<ReenterCtx>() };
    let q = ctx.queue.load(Ordering::Acquire) as *const Queue;
    let hr = XTaskQueueTerminate(q, true, std::ptr::null_mut(), None);
    ctx.term_hr.store(hr, Ordering::Release);
    lock(&ctx.events).push("terminate_returned");
    reenter_signal(ctx);
}

extern "system" fn reenter_outer_term_cb(ctx: *mut c_void) {
    // SAFETY: `ReenterCtx` lives until `done` receives.
    let ctx = unsafe { &*ctx.cast::<ReenterCtx>() };
    lock(&ctx.events).push("outer_enter");
    let q = ctx.queue.load(Ordering::Acquire) as *const Queue;
    extern "system" fn inner(ctx_ptr: *mut c_void) {
        // SAFETY: as above.
        let ctx = unsafe { &*ctx_ptr.cast::<ReenterCtx>() };
        lock(&ctx.events).push("inner");
    }
    let hr = XTaskQueueTerminate(
        q,
        true,
        ctx as *const ReenterCtx as *mut c_void,
        Some(inner),
    );
    ctx.term_hr.store(hr, Ordering::Release);
    lock(&ctx.events).push("outer_exit");
    reenter_signal(ctx);
}

extern "system" fn reenter_outer_defer_cb(ctx: *mut c_void) {
    // SAFETY: `ReenterCtx` lives until `done` receives.
    let ctx = unsafe { &*ctx.cast::<ReenterCtx>() };
    extern "system" fn inner(ctx: *mut c_void) {
        // SAFETY: as above.
        let ctx = unsafe { &*ctx.cast::<ReenterCtx>() };
        ctx.inner_ran.store(true, Ordering::Release);
        lock(&ctx.events).push("inner");
        reenter_signal(ctx);
    }
    lock(&ctx.events).push("outer_enter");
    let q = ctx.queue.load(Ordering::Acquire) as *const Queue;
    let hr = XTaskQueueTerminate(
        q,
        false,
        ctx as *const ReenterCtx as *mut c_void,
        Some(inner),
    );
    ctx.term_hr.store(hr, Ordering::Release);
    lock(&ctx.events).push(if ctx.inner_ran.load(Ordering::Acquire) {
        "inner_ran_early"
    } else {
        "deferred"
    });
    lock(&ctx.events).push("outer_exit");
}

#[test]
fn terminate_wait_true_inside_an_immediate_work_callback_returns() {
    // Work port 3 is Immediate: the callback runs on the submitting
    // thread, which is the thread `Terminate` would wait on.
    let mut q = std::ptr::null();
    assert_eq!(XTaskQueueCreate(3, 0, &mut q), S_OK);
    let ctx = reenter_ctx();
    ctx.queue.store(q as usize, Ordering::Release);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    *lock(&ctx.done) = Some(done_tx);
    let raw: *mut c_void = (&*ctx as *const ReenterCtx).cast_mut().cast();
    let (q_addr, ctx_addr) = (q as usize, raw as usize);
    let submitter = std::thread::spawn(move || {
        XTaskQueueSubmitDelayedCallback(
            q_addr as *const Queue,
            WORK,
            0,
            ctx_addr as *mut c_void,
            Some(reenter_work_cb),
        )
    });
    assert!(
        done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
        "Terminate(true) inside the work callback did not return"
    );
    assert_eq!(submitter.join().unwrap(), S_OK);
    assert_eq!(ctx.term_hr.load(Ordering::Acquire), S_OK);
    assert_eq!(*lock(&ctx.events), vec!["terminate_returned"]);
    XTaskQueueCloseHandle(q);
}

#[test]
fn terminate_wait_true_inside_a_termination_callback_runs_inner_first() {
    let q = manual_queue();
    let ctx = reenter_ctx();
    ctx.queue.store(q as usize, Ordering::Release);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    *lock(&ctx.done) = Some(done_tx);
    let raw = (&*ctx as *const ReenterCtx).cast_mut().cast();
    // `wait=false` parks the outer callback; it runs on its own thread.
    assert_eq!(
        XTaskQueueTerminate(q, false, raw, Some(reenter_outer_term_cb)),
        S_OK
    );
    assert!(
        done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
        "nested Terminate(true) in a termination callback did not return"
    );
    assert_eq!(ctx.term_hr.load(Ordering::Acquire), S_OK);
    assert_eq!(
        *lock(&ctx.events),
        vec!["outer_enter", "inner", "outer_exit"]
    );
    XTaskQueueCloseHandle(q);
}

#[test]
fn terminate_wait_false_inside_a_termination_callback_defers_until_outer_exit() {
    let q = manual_queue();
    let ctx = reenter_ctx();
    ctx.queue.store(q as usize, Ordering::Release);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    *lock(&ctx.done) = Some(done_tx);
    let raw = (&*ctx as *const ReenterCtx).cast_mut().cast();
    assert_eq!(
        XTaskQueueTerminate(q, false, raw, Some(reenter_outer_defer_cb)),
        S_OK
    );
    assert!(
        done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
        "the deferred inner callback did not run after the outer exit"
    );
    assert_eq!(ctx.term_hr.load(Ordering::Acquire), S_OK);
    assert_eq!(
        *lock(&ctx.events),
        vec!["outer_enter", "deferred", "outer_exit", "inner"]
    );
    XTaskQueueCloseHandle(q);
}

#[test]
fn terminate_composite_queue_only_cancels_terminating_queues_tasks() {
    struct Record {
        events: Mutex<Vec<(&'static str, bool)>>,
    }
    extern "system" fn base_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `Record` outlives all callbacks and queues.
        let rec = unsafe { &*ctx.cast::<Record>() };
        lock(&rec.events).push(("base", canceled));
    }
    extern "system" fn comp_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `Record` outlives all callbacks and queues.
        let rec = unsafe { &*ctx.cast::<Record>() };
        lock(&rec.events).push(("comp", canceled));
    }

    // Manual shared ports: terminating the composite queue cancels only its own tasks
    // and leaves the base queue's tasks queued and runnable.
    let base = manual_queue();
    let mut work_port = std::ptr::null();
    let mut comp_port = std::ptr::null();
    assert_eq!(XTaskQueueGetPort(base, WORK, &mut work_port), S_OK);
    assert_eq!(XTaskQueueGetPort(base, COMPLETION, &mut comp_port), S_OK);
    let mut composite = std::ptr::null();
    assert_eq!(
        XTaskQueueCreateComposite(work_port, comp_port, &mut composite),
        S_OK
    );

    let rec = Box::new(Record {
        events: Mutex::new(Vec::new()),
    });
    let raw_rec = (&*rec as *const Record).cast_mut().cast();

    assert_eq!(
        XTaskQueueSubmitDelayedCallback(base, WORK, 0, raw_rec, Some(base_cb)),
        S_OK
    );
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(composite, WORK, 0, raw_rec, Some(comp_cb)),
        S_OK
    );
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(base, WORK, 0, raw_rec, Some(base_cb)),
        S_OK
    );
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(composite, COMPLETION, 0, raw_rec, Some(comp_cb)),
        S_OK
    );

    assert_eq!(
        XTaskQueueTerminate(composite, true, std::ptr::null_mut(), None),
        S_OK
    );
    assert_eq!(
        *lock(&rec.events),
        vec![("comp", true), ("comp", true)],
        "only composite queue tasks should be canceled on terminate"
    );
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(composite, WORK, 0, raw_rec, Some(comp_cb)),
        E_ABORT
    );
    assert!(!XTaskQueueDispatch(composite, WORK, 0));

    // Base queue's two tasks must still be intact and run uncanceled.
    assert!(XTaskQueueDispatch(base, WORK, 0));
    assert!(XTaskQueueDispatch(base, WORK, 0));
    assert!(!XTaskQueueDispatch(base, WORK, 0));
    assert_eq!(
        *lock(&rec.events),
        vec![
            ("comp", true),
            ("comp", true),
            ("base", false),
            ("base", false)
        ]
    );

    XTaskQueueCloseHandle(composite);
    XTaskQueueCloseHandle(base);

    // Serialized shared port: while a base task is running, terminating a composite
    // queue cancels only the composite task queued behind it and leaves a subsequent
    // base task intact to execute uncanceled.
    struct SerCtx {
        entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        done_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        events: Mutex<Vec<(&'static str, bool)>>,
    }
    extern "system" fn ser_blocker(ctx: *mut c_void, canceled: bool) {
        let ctx = unsafe { &*ctx.cast::<SerCtx>() };
        if let Some(tx) = lock(&ctx.entered_tx).take() {
            let _ = tx.send(());
        }
        if let Some(rx) = lock(&ctx.release_rx).take() {
            let _ = rx.recv();
        }
        lock(&ctx.events).push(("base_first", canceled));
    }
    extern "system" fn ser_comp(ctx: *mut c_void, canceled: bool) {
        let ctx = unsafe { &*ctx.cast::<SerCtx>() };
        lock(&ctx.events).push(("comp_queued", canceled));
    }
    extern "system" fn ser_base_second(ctx: *mut c_void, canceled: bool) {
        let ctx = unsafe { &*ctx.cast::<SerCtx>() };
        lock(&ctx.events).push(("base_second", canceled));
        if let Some(tx) = lock(&ctx.done_tx).take() {
            let _ = tx.send(());
        }
    }

    let mut ser_base = std::ptr::null();
    assert_eq!(XTaskQueueCreate(2, 2, &mut ser_base), S_OK);
    let mut ser_w = std::ptr::null();
    let mut ser_c = std::ptr::null();
    assert_eq!(XTaskQueueGetPort(ser_base, WORK, &mut ser_w), S_OK);
    assert_eq!(XTaskQueueGetPort(ser_base, COMPLETION, &mut ser_c), S_OK);
    let mut ser_comp_q = std::ptr::null();
    assert_eq!(
        XTaskQueueCreateComposite(ser_w, ser_c, &mut ser_comp_q),
        S_OK
    );

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let ser_ctx = Box::new(SerCtx {
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
        done_tx: Mutex::new(Some(done_tx)),
        events: Mutex::new(Vec::new()),
    });
    let raw_ser = (&*ser_ctx as *const SerCtx).cast_mut().cast();

    assert_eq!(
        XTaskQueueSubmitDelayedCallback(ser_base, WORK, 0, raw_ser, Some(ser_blocker)),
        S_OK
    );
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    assert_eq!(
        XTaskQueueSubmitDelayedCallback(ser_comp_q, WORK, 0, raw_ser, Some(ser_comp)),
        S_OK
    );
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(ser_base, WORK, 0, raw_ser, Some(ser_base_second)),
        S_OK
    );

    // Terminating `ser_comp_q` must NOT block on `ser_base`'s in-flight task, and must
    // cancel only `ser_comp_q`'s queued task.
    assert_eq!(
        XTaskQueueTerminate(ser_comp_q, true, std::ptr::null_mut(), None),
        S_OK
    );
    assert_eq!(*lock(&ser_ctx.events), vec![("comp_queued", true)]);

    // Now release `ser_base`'s first task; its second task must still run uncanceled.
    release_tx.send(()).unwrap();
    done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        *lock(&ser_ctx.events),
        vec![
            ("comp_queued", true),
            ("base_first", false),
            ("base_second", false)
        ]
    );

    XTaskQueueCloseHandle(ser_comp_q);
    XTaskQueueCloseHandle(ser_base);
}

#[test]
fn closing_last_handle_with_queued_work_does_not_leak_queue() {
    extern "system" fn noop_cb(_ctx: *mut c_void, _canceled: bool) {}

    // 1. Manual queue closed without terminating or draining queued tasks:
    //    Queue, its Port, and QueueAccounting must all be freed immediately.
    let q = Queue::new([Port::new(Mode::Manual), Port::new(Mode::Manual)]);
    let weak_q = Arc::downgrade(&q);
    let weak_port = Arc::downgrade(&q.ports[WORK as usize]);
    let weak_acc = Arc::downgrade(&q.accounting);
    let handle = Arc::into_raw(q);

    assert_eq!(
        XTaskQueueSubmitDelayedCallback(handle, WORK, 0, std::ptr::null_mut(), Some(noop_cb)),
        S_OK
    );
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(handle, WORK, 0, std::ptr::null_mut(), Some(noop_cb)),
        S_OK
    );
    XTaskQueueCloseHandle(handle);

    assert!(
        weak_q.upgrade().is_none(),
        "closing the last handle with queued manual tasks must not leak Queue"
    );
    assert!(
        weak_port.upgrade().is_none(),
        "closing the last handle with queued manual tasks must not leak Port"
    );
    assert!(
        weak_acc.upgrade().is_none(),
        "closing the last handle with queued manual tasks must not leak QueueAccounting"
    );

    // 2. Serialized queue closed without terminating while a task is in flight
    //    and another is queued behind it: Queue drops immediately (no cycle),
    //    and QueueAccounting drops once the queued work completes.
    struct SerCloseCtx {
        entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        second_done_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    }
    extern "system" fn ser_block(ctx: *mut c_void, _canceled: bool) {
        let ctx = unsafe { &*ctx.cast::<SerCloseCtx>() };
        if let Some(tx) = lock(&ctx.entered_tx).take() {
            let _ = tx.send(());
        }
        if let Some(rx) = lock(&ctx.release_rx).take() {
            let _ = rx.recv();
        }
    }
    extern "system" fn ser_second(ctx: *mut c_void, _canceled: bool) {
        let ctx = unsafe { &*ctx.cast::<SerCloseCtx>() };
        if let Some(tx) = lock(&ctx.second_done_tx).take() {
            let _ = tx.send(());
        }
    }

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (second_done_tx, second_done_rx) = std::sync::mpsc::channel();
    let ser_ctx = Box::new(SerCloseCtx {
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
        second_done_tx: Mutex::new(Some(second_done_tx)),
    });
    let raw_ser = (&*ser_ctx as *const SerCloseCtx).cast_mut().cast();

    let ser_q = Queue::new([Port::new(Mode::Serialized), Port::new(Mode::Manual)]);
    let weak_ser_q = Arc::downgrade(&ser_q);
    let weak_ser_acc = Arc::downgrade(&ser_q.accounting);
    let ser_handle = Arc::into_raw(ser_q);

    assert_eq!(
        XTaskQueueSubmitDelayedCallback(ser_handle, WORK, 0, raw_ser, Some(ser_block)),
        S_OK
    );
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(ser_handle, WORK, 0, raw_ser, Some(ser_second)),
        S_OK
    );

    // Close the final handle while task 1 is in flight and task 2 is queued.
    XTaskQueueCloseHandle(ser_handle);
    assert!(
        weak_ser_q.upgrade().is_none(),
        "closing the last handle with queued serialized tasks must free Queue immediately"
    );

    release_tx.send(()).unwrap();
    second_done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while weak_ser_acc.upgrade().is_some() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        weak_ser_acc.upgrade().is_none(),
        "QueueAccounting must drop once the serialized worker finishes queued tasks"
    );
}

#[test]
fn terminate_wait_false_then_close_still_runs_callback_and_frees_state() {
    struct CloseAfterTermCtx {
        entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        term_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    }
    extern "system" fn in_flight(ctx: *mut c_void, _canceled: bool) {
        let ctx = unsafe { &*ctx.cast::<CloseAfterTermCtx>() };
        if let Some(tx) = lock(&ctx.entered_tx).take() {
            let _ = tx.send(());
        }
        if let Some(rx) = lock(&ctx.release_rx).take() {
            let _ = rx.recv();
        }
    }
    extern "system" fn term_cb(ctx: *mut c_void) {
        let ctx = unsafe { &*ctx.cast::<CloseAfterTermCtx>() };
        if let Some(tx) = lock(&ctx.term_tx).take() {
            let _ = tx.send(());
        }
    }

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (term_tx, term_rx) = std::sync::mpsc::channel();
    let ctx = Box::new(CloseAfterTermCtx {
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
        term_tx: Mutex::new(Some(term_tx)),
    });
    let raw_ctx = (&*ctx as *const CloseAfterTermCtx).cast_mut().cast();

    let q = Queue::new([Port::new(Mode::ThreadPool), Port::new(Mode::ThreadPool)]);
    let weak_q = Arc::downgrade(&q);
    let weak_acc = Arc::downgrade(&q.accounting);
    let handle = Arc::into_raw(q);

    assert_eq!(
        XTaskQueueSubmitDelayedCallback(handle, WORK, 0, raw_ctx, Some(in_flight)),
        S_OK
    );
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    assert_eq!(
        XTaskQueueTerminate(handle, false, raw_ctx, Some(term_cb)),
        S_OK
    );
    XTaskQueueCloseHandle(handle);
    assert!(
        weak_q.upgrade().is_none(),
        "Queue must drop immediately when closed after wait=false terminate"
    );

    release_tx.send(()).unwrap();
    term_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while weak_acc.upgrade().is_some() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        weak_acc.upgrade().is_none(),
        "QueueAccounting must drop once the async termination callback finishes"
    );
}

#[test]
fn get_status_wait_never_returns_e_pending_during_cleanup_window_and_allows_reuse() {
    struct CleanupGate {
        in_cleanup_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        saw_status_in_cleanup: AtomicUsize,
    }
    extern "system" fn gated_provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: valid provider data; context points to `CleanupGate` kept alive for the test.
        let data = unsafe { &*data };
        if op == OP_CLEANUP {
            let gate = unsafe { &*data.context.cast::<CleanupGate>() };
            // Re-entrantly querying status and attempting completion inside OP_CLEANUP
            // must neither deadlock nor observe a prematurely published terminal status.
            let st = XAsyncGetStatus(data.block, false);
            gate.saw_status_in_cleanup
                .store(st as u32 as usize, Ordering::Release);
            XAsyncComplete(data.block, E_INVALIDARG, 0);
            if let Some(tx) = lock(&gate.in_cleanup_tx).take() {
                let _ = tx.send(());
            }
            if let Some(rx) = lock(&gate.release_rx).take() {
                let _ = rx.recv();
            }
        }
        S_OK
    }
    extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
        S_OK
    }

    let q = manual_queue();
    // Exercise both zero-size success (`S_OK`, 0) and failure (`E_ABORT`, 0) paths.
    for terminal in [S_OK, E_ABORT] {
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        let (in_cleanup_tx, in_cleanup_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let gate = Box::new(CleanupGate {
            in_cleanup_tx: Mutex::new(Some(in_cleanup_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            saw_status_in_cleanup: AtomicUsize::new(0),
        });
        let raw_gate = (&*gate as *const CleanupGate).cast_mut().cast();

        assert_eq!(
            XAsyncBegin(
                &mut *block,
                raw_gate,
                std::ptr::null(),
                std::ptr::null(),
                Some(gated_provider)
            ),
            S_OK
        );

        let block_addr = (&mut *block as *mut AsyncBlock) as usize;
        let completer = std::thread::spawn(move || {
            XAsyncComplete(block_addr as *mut AsyncBlock, terminal, 0);
        });
        in_cleanup_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            gate.saw_status_in_cleanup.load(Ordering::Acquire) as u32 as i32,
            E_PENDING,
            "status must stay E_PENDING while OP_CLEANUP runs"
        );
        assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);

        let (waiter_tx, waiter_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let hr = XAsyncGetStatus(block_addr as *mut AsyncBlock, true);
            let _ = waiter_tx.send(hr);
        });
        assert!(
            waiter_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "XAsyncGetStatus(wait=true) must block during OP_CLEANUP instead of returning E_PENDING"
        );

        release_tx.send(()).unwrap();
        let got = waiter_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            got, terminal,
            "wait=true must observe exact terminal status"
        );
        waiter.join().unwrap();
        completer.join().unwrap();

        // Immediately reusing the same AsyncBlock address after wait=true returns must succeed.
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(noop_provider)
            ),
            S_OK
        );
        XAsyncComplete(&mut *block, S_OK, 0);
        assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);
    }
    XTaskQueueCloseHandle(q);
}

#[test]
fn get_status_wait_concurrent_stress_never_returns_e_pending() {
    extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
        S_OK
    }

    let q = manual_queue();
    for round in 0..128usize {
        let terminal = if round % 2 == 0 { S_OK } else { E_ABORT };
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(noop_provider)
            ),
            S_OK
        );

        let block_addr = (&mut *block as *mut AsyncBlock) as usize;
        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let completer = std::thread::spawn(move || {
            b1.wait();
            XAsyncComplete(block_addr as *mut AsyncBlock, terminal, 0);
        });
        barrier.wait();
        let hr = XAsyncGetStatus(&mut *block, true);
        completer.join().unwrap();
        assert_eq!(
            hr, terminal,
            "round {round}: wait=true must never return E_PENDING"
        );
    }
    XTaskQueueCloseHandle(q);
}

#[test]
fn work_queued_by_a_canceled_call_is_not_run_for_the_next_call_on_its_block() {
    use std::sync::atomic::AtomicU32;
    static FIRST_WORK: AtomicU32 = AtomicU32::new(0);
    static SECOND_WORK: AtomicU32 = AtomicU32::new(0);
    // Schedules its work at begin; cancel does nothing of its own.
    extern "system" fn first(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                FIRST_WORK.fetch_add(1, Ordering::SeqCst);
                S_OK
            }
            _ => S_OK,
        }
    }
    // Completes later, from elsewhere; it never schedules work.
    extern "system" fn second(op: u32, _: *const ProviderData) -> HRESULT {
        if op == OP_DO_WORK {
            SECOND_WORK.fetch_add(1, Ordering::SeqCst);
        }
        S_OK
    }

    for terminate in [false, true] {
        FIRST_WORK.store(0, Ordering::SeqCst);
        SECOND_WORK.store(0, Ordering::SeqCst);
        let q = manual_queue();
        let mut boxed = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        let block: *mut AsyncBlock = &mut *boxed;
        assert_eq!(
            XAsyncBegin(
                block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(first)
            ),
            S_OK
        );
        XAsyncCancel(block);
        assert_eq!(XAsyncGetStatus(block, false), E_ABORT);

        // The block is reused while the canceled call's work is queued.
        assert_eq!(
            XAsyncBegin(
                block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(second)
            ),
            S_OK
        );
        if terminate {
            // The queued work runs canceled; it must not abort the new call.
            assert_eq!(
                XTaskQueueTerminate(q, true, std::ptr::null_mut(), None),
                S_OK
            );
        } else {
            assert!(
                XTaskQueueDispatch(q, WORK, 0),
                "the stale work is dispatched"
            );
        }
        assert_eq!(
            FIRST_WORK.load(Ordering::SeqCst),
            0,
            "terminate={terminate}"
        );
        assert_eq!(
            SECOND_WORK.load(Ordering::SeqCst),
            0,
            "terminate={terminate}"
        );
        assert_eq!(
            XAsyncGetStatus(block, false),
            E_PENDING,
            "terminate={terminate}"
        );

        XAsyncComplete(block, S_OK, 0);
        assert_eq!(XAsyncGetStatus(block, false), S_OK);
        XTaskQueueCloseHandle(q);
        // Nothing refers to the block now; its Box drops here, once.
        drop(boxed);
    }
}

#[test]
fn scheduled_work_runs_once_for_its_own_call_and_a_refused_schedule_is_not_run() {
    use std::sync::atomic::AtomicU32;
    static WORK_RUNS: AtomicU32 = AtomicU32::new(0);
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                WORK_RUNS.fetch_add(1, Ordering::SeqCst);
                XAsyncComplete(data.block, S_OK, 0);
                S_OK
            }
            _ => S_OK,
        }
    }
    let q = manual_queue();
    let mut block = AsyncBlock {
        queue: q,
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    };
    assert_eq!(
        XAsyncBegin(
            &mut block,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            Some(provider)
        ),
        S_OK
    );
    assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
    assert!(XTaskQueueDispatch(q, WORK, 0));
    assert_eq!(WORK_RUNS.load(Ordering::SeqCst), 1);
    assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);

    // A schedule on a terminated queue is refused, and its call fails.
    assert_eq!(
        XTaskQueueTerminate(q, true, std::ptr::null_mut(), None),
        S_OK
    );
    assert_eq!(
        XAsyncBegin(
            &mut block,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            Some(provider)
        ),
        S_OK
    );
    assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
    assert_eq!(WORK_RUNS.load(Ordering::SeqCst), 1);
    XTaskQueueCloseHandle(q);
}

#[test]
fn complete_call_uses_captured_callback_after_block_callback_is_cleared() {
    extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
        S_OK
    }
    extern "system" fn on_complete(block: *mut AsyncBlock) {
        // SAFETY: `context` points to `hits` for the duration of this test.
        let hits = unsafe { &*(*block).context.cast::<AtomicUsize>() };
        hits.fetch_add(1, Ordering::SeqCst);
    }

    let hits = AtomicUsize::new(0);
    let q = manual_queue();
    let mut block = Box::new(AsyncBlock {
        queue: q,
        context: (&raw const hits).cast_mut().cast(),
        callback: Some(on_complete),
        internal: [0; 4],
    });
    assert_eq!(
        XAsyncBegin(
            &mut *block,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            Some(noop_provider)
        ),
        S_OK
    );
    XAsyncComplete(&mut *block, S_OK, 0);
    assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);

    // Clearing `block.callback` after terminal status is published must not
    // suppress or race with the already-queued completion routine.
    block.callback = None;
    assert!(XTaskQueueDispatch(q, COMPLETION, 0));
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    XTaskQueueCloseHandle(q);
}

#[test]
fn complete_call_retains_queue_reference_across_status_publish() {
    extern "system" fn close_queue_on_cleanup(op: u32, data: *const ProviderData) -> HRESULT {
        if op == OP_CLEANUP {
            // SAFETY: `data` and `block` are live during `OP_CLEANUP`.
            let block = unsafe { (*data).block };
            let q = unsafe { (*block).queue };
            // Closing the caller's only handle before `status.store` and
            // `queue.submit` must not free `Queue` because `complete_call`
            // already retained its own `Arc<Queue>` reference.
            XTaskQueueCloseHandle(q);
            unsafe { (*block).callback = None };
        }
        S_OK
    }
    extern "system" fn on_complete(block: *mut AsyncBlock) {
        // SAFETY: `context` points to `hits` for the duration of this test.
        let hits = unsafe { &*(*block).context.cast::<AtomicUsize>() };
        hits.fetch_add(1, Ordering::SeqCst);
    }

    let mut q: *const Queue = std::ptr::null();
    // Immediate work and completion ports (mode 3).
    assert_eq!(XTaskQueueCreate(3, 3, &mut q), S_OK);

    let hits = AtomicUsize::new(0);
    let mut block = Box::new(AsyncBlock {
        queue: q,
        context: (&raw const hits).cast_mut().cast(),
        callback: Some(on_complete),
        internal: [0; 4],
    });
    assert_eq!(
        XAsyncBegin(
            &mut *block,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            Some(close_queue_on_cleanup),
        ),
        S_OK
    );
    XAsyncComplete(&mut *block, S_OK, 0);
    assert_eq!(XAsyncGetStatus(&mut *block, false), S_OK);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}
