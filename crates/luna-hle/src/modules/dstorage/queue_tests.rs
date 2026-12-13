use super::command::*;
use super::factory::*;
use super::file::*;
use super::queue::*;
use super::request::*;
use super::scratch::*;
use super::status::*;
use super::unpack::*;
use super::workers::*;
use super::workfn::*;
use super::*;

/// The queue's table has spare slots past the 2020 ones, each its own
/// logging stub, so a newer method never jumps past the table.
#[test]
fn the_queue_table_has_room_after_its_last_method() {
    let table = &QUEUE_VTABLE.0;
    assert!(table.len() >= 16, "{} slots", table.len());
    let spares = &table[12..];
    assert!(spares.iter().all(|f| !f.is_null()));
    for (i, f) in spares.iter().enumerate() {
        assert!(!spares[..i].contains(f), "spare slot {} repeats", 12 + i);
    }
}

#[test]
fn the_staging_gate_charges_plain_files_and_the_overlapping_decode_buffers() {
    let base = Request {
        options: 0,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: 64 << 20,
        source: std::ptr::null(),
        offset: 0,
        source_size: 8 << 20,
        intermediate_size: 24 << 20,
        tag: 0,
        name: std::ptr::null(),
    };
    let size = |options| staging_bytes(&Request { options, ..base });
    assert_eq!(size(0) * 4, STAGING);
    assert_eq!(size(MEMORY_SOURCE), 0);
    assert_eq!(size(ZLIB), 8 << 20);
    assert_eq!(size(ZLIB | 2), STAGING);
    assert_eq!(size(MEMORY_SOURCE | ZLIB | 2), 24 << 20);
}

/// Workers reading one file at once each read through a handle of
/// their own, which is kept for the next read.
#[test]
fn concurrent_reads_of_a_file_take_handles_of_their_own() {
    let path = std::env::temp_dir().join(format!("larp-dstorage-readers-{}", std::process::id()));
    let bytes: Vec<u8> = (0..64u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    let state = File {
        file: std::fs::File::open(&path).unwrap(),
        readers: Mutex::new(Vec::new()),
        no_readers: AtomicBool::new(false),
        id: None,
    };
    let (mut a, mut b) = (state.reader().unwrap(), state.reader().unwrap());
    let handles = [
        state.file.as_raw_handle(),
        a.as_raw_handle(),
        b.as_raw_handle(),
    ];
    assert!(handles[0] != handles[1] && handles[0] != handles[2] && handles[1] != handles[2]);
    // Each its own file object (a duplicated handle would share one, and
    // its reads would still wait for each other): positions are apart.
    use std::io::Seek;
    a.seek(std::io::SeekFrom::Start(9)).unwrap();
    assert_eq!(b.stream_position().unwrap(), 0);
    state.readers.lock().unwrap().extend([a, b]);

    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
    let request = Request {
        options: 0,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: 16,
        source: file.cast_const(),
        offset: 40,
        source_size: 16,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    let mut out = [0u8; 16];
    assert_eq!(read_from(&request, &mut out), Ok(()));
    assert_eq!(out[..], bytes[40..56]);
    let mut past = [0u8; 32];
    assert_eq!(read_from(&request, &mut past), Err(END_OF_FILE));
    // SAFETY: created above and not shared.
    assert_eq!(
        unsafe { &*file.cast::<Instance<File>>() }
            .state
            .readers
            .lock()
            .unwrap()
            .len(),
        2
    );
    release::<File>(file.cast());
    std::fs::remove_file(&path).unwrap();
}

/// Only a drive known not to seek reads side by side: one that seeks,
/// or one the host can't tell, keeps reading through its one handle.
#[test]
fn only_a_drive_known_not_to_seek_reads_side_by_side() {
    let path = std::env::temp_dir().join(format!("larp-dstorage-seeks-{}", std::process::id()));
    let bytes: Vec<u8> = (0..64u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    for (seeks, side_by_side) in [(Some(false), true), (Some(true), false), (None, false)] {
        let state = File::new(std::fs::File::open(&path).unwrap(), seeks, None);
        assert_eq!(state.reader().is_some(), side_by_side, "{seeks:?}");
        let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
        let request = Request {
            options: 0,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: 16,
            source: file.cast_const(),
            offset: 8,
            source_size: 16,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        let mut out = [0u8; 16];
        assert_eq!(read_from(&request, &mut out), Ok(()));
        assert_eq!(out[..], bytes[8..24]);
        // A reopened handle is kept for the next read; none is opened otherwise.
        // SAFETY: created above and not shared.
        let kept = unsafe { &*file.cast::<Instance<File>>() }
            .state
            .readers
            .lock()
            .unwrap()
            .len();
        assert_eq!(kept, usize::from(side_by_side), "{seeks:?}");
        release::<File>(file.cast());
    }

    // The real query, through `open_file`: the file starts the way
    // `File::new` says for whatever this drive answers.
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut raw = std::ptr::null_mut();
    assert_eq!(
        open_file(std::ptr::null(), wide.as_ptr(), std::ptr::null(), &mut raw),
        0
    );
    // SAFETY: just created and not shared.
    let state = &unsafe { &*raw.cast::<Instance<File>>() }.state;
    assert_eq!(
        state.no_readers.load(Ordering::Relaxed),
        seek_penalty(&state.file) != Some(false)
    );
    release::<File>(raw.cast());
    std::fs::remove_file(&path).unwrap();
}

/// A file the host refuses to reopen (here: held without sharing)
/// stops trying and reads through its own handle, to the end and past.
#[test]
fn a_file_that_cannot_be_reopened_reads_through_its_own_handle() {
    use std::os::windows::fs::OpenOptionsExt;
    let path = std::env::temp_dir().join(format!("larp-dstorage-unshared-{}", std::process::id()));
    let bytes: Vec<u8> = (0..64u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    let state = File {
        file: std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap(),
        readers: Mutex::new(Vec::new()),
        no_readers: AtomicBool::new(false),
        id: None,
    };
    assert!(state.reader().is_none());
    assert!(state.no_readers.load(Ordering::Relaxed));

    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
    let request = |offset| Request {
        options: 0,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: 16,
        source: file.cast_const(),
        offset,
        source_size: 16,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    for _ in 0..2 {
        let mut out = [0u8; 16];
        assert_eq!(read_from(&request(48), &mut out), Ok(()));
        assert_eq!(out[..], bytes[48..64]);
        assert_eq!(read_from(&request(56), &mut out), Err(END_OF_FILE));
    }
    // SAFETY: created above and not shared.
    assert!(
        unsafe { &*file.cast::<Instance<File>>() }
            .state
            .readers
            .lock()
            .unwrap()
            .is_empty()
    );
    release::<File>(file.cast());
    std::fs::remove_file(&path).unwrap();
}

fn queue_for_test() -> *mut Instance<Queue> {
    let desc = QueueDesc {
        source_type: 0,
        capacity: 8,
        priority: 0,
        name: std::ptr::null(),
        unknown: 1,
    };
    let mut raw = std::ptr::null_mut();
    assert_eq!(
        create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut raw),
        S_OK
    );
    raw.cast()
}

#[test]
fn cancelling_a_queue_leaves_an_overlapping_running_read_protected() {
    let (a, b) = (queue_for_test(), queue_for_test());
    let mut bytes = [0u8; 96];
    let source = [1u8; 32];
    let at = bytes.as_ptr() as usize;
    let r = Request {
        options: MEMORY_SOURCE,
        destination: bytes.as_mut_ptr().cast(),
        _page_offset: 0,
        destination_size: 32,
        source: source.as_ptr().cast(),
        offset: 0,
        source_size: 32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(a, &r);
    enqueue_request(b, &r);
    enqueue_request(
        b,
        &Request {
            destination: bytes[64..].as_mut_ptr().cast(),
            ..r
        },
    );
    assert!(destination_in_flight(at + 64, 32));

    let scheduler = scheduler().unwrap();
    let job = {
        let mut lanes = scheduler.lock();
        // SAFETY: the test holds its newly created queue until `release`.
        let id = unsafe { (*a).state.id };
        lanes.submit(id);
        assert!(lanes.destinations.meets(at, 32));
        let job = lanes.start().expect("the submitted read");
        assert_eq!(job.lane, id);
        job
    };
    close(b);
    assert!(!destination_in_flight(at + 64, 32));
    assert!(destination_in_flight(at + 31, 1));
    scheduler.lock().finish(&job, Err(E_INVALIDARG));
    assert!(!destination_in_flight(at, 32));
    release(a);
    release(b);
}

#[test]
fn worker_scratch_reuses_buffers_keeps_slots_disjoint_and_drops_outliers() {
    let _guard = SCRATCH_TEST_LOCK.lock_or_poison();
    // Run on a fresh thread so TLS starts completely empty.
    std::thread::spawn(|| {
        // 1. Initial take allocates power-of-two capacity and returns on drop.
        let ptr_64k = {
            let mut s = ScratchBuf::take(ScratchSlot::Source, 64 << 10);
            assert_eq!(s.len(), 64 << 10);
            s.as_mut_slice()[0] = 0xAA;
            s.as_ptr()
        };

        // 2. Smaller subsequent request reuses the exact allocation without reallocation.
        {
            let mut s = ScratchBuf::take(ScratchSlot::Source, 32 << 10);
            assert_eq!(s.len(), 32 << 10);
            assert_eq!(s.as_ptr(), ptr_64k);
            s.truncate(12 << 10);
            assert_eq!(s.len(), 12 << 10);
            assert_eq!(s.buf.len(), 64 << 10);
        }

        // 3. Zero-length request must not evict the retained buffer.
        {
            let z = ScratchBuf::take(ScratchSlot::Source, 0);
            assert!(z.is_empty());
        }
        {
            let s = ScratchBuf::take(ScratchSlot::Source, 48 << 10);
            assert_eq!(s.as_ptr(), ptr_64k);
        }

        // 4. Growth near SCRATCH_RETAIN_CAP (2.5 MiB -> 3.5 MiB) stays within cap and reuses buffer.
        let ptr_4m = {
            let s = ScratchBuf::take(ScratchSlot::Source, 2_560 << 10);
            assert_eq!(s.len(), 2_560 << 10);
            assert!(s.buf.capacity() <= SCRATCH_RETAIN_CAP);
            s.as_ptr()
        };
        {
            let s = ScratchBuf::take(ScratchSlot::Source, 3_584 << 10);
            assert_eq!(s.len(), 3_584 << 10);
            assert_eq!(s.as_ptr(), ptr_4m);
        }

        // 5. Outlier above SCRATCH_RETAIN_CAP allocates independently and leaves warm buffer intact.
        {
            let big = ScratchBuf::take(ScratchSlot::Source, SCRATCH_RETAIN_CAP + (1 << 20));
            assert_eq!(big.len(), SCRATCH_RETAIN_CAP + (1 << 20));
            assert_ne!(big.as_ptr(), ptr_4m);
        }
        {
            let s = ScratchBuf::take(ScratchSlot::Source, 2 << 20);
            assert_eq!(s.as_ptr(), ptr_4m);
        }

        // 6. Source and Intermediate slots can be held simultaneously (two-stage zlib -> BCPack).
        {
            let src = ScratchBuf::take(ScratchSlot::Source, 128 << 10);
            let mut mid = ScratchBuf::take(ScratchSlot::Intermediate, 256 << 10);
            assert_eq!(src.as_ptr(), ptr_4m);
            assert_ne!(src.as_ptr(), mid.as_ptr());
            mid.as_mut_slice()[0] = 0x55;
            mid.truncate(100);
            assert_eq!(mid.len(), 100);
        }
    })
    .join()
    .unwrap();
}

static SCRATCH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn failed_read_returns_scratch_safely_and_process_budget_caps_retention() {
    let _guard = SCRATCH_TEST_LOCK.lock_or_poison();
    // Baseline-relative: scheduler workers of other tests retain scratch for
    // the process's life; this test's own threads must return to it.
    let retained_at_start = RETAINED_BYTES.load(Ordering::Acquire);
    // 1. A failed read (returning Err mid-use) returns the scratch buffer safely via Drop,
    // and oversized requests never retain or increment RETAINED_BYTES.
    std::thread::spawn(|| {
        fn simulated_read(fail: bool, size: usize) -> Result<(*const u8, usize), ()> {
            let mut scratch = ScratchBuf::take(ScratchSlot::Source, size);
            let ptr = scratch.as_ptr();
            let cap = scratch.buf.capacity();
            scratch.as_mut_slice().fill(if fail { 0xCC } else { 0x42 });
            if fail {
                return Err(());
            }
            Ok((ptr, cap))
        }

        let (ptr1, cap1) = simulated_read(false, 256 << 10).unwrap();
        assert!(RETAINED_BYTES.load(Ordering::Acquire) >= cap1);
        // Failed read checks out the warm buffer, dirties it, and returns Err -> Drop returns it cleanly.
        assert!(simulated_read(true, 256 << 10).is_err());
        let (ptr2, _) = simulated_read(false, 256 << 10).unwrap();
        assert_eq!(
            ptr2, ptr1,
            "failed read must return the scratch buffer safely for reuse"
        );

        // Oversized request (> SCRATCH_RETAIN_CAP) is never retained and leaves retained bytes unchanged.
        let retained_before = RETAINED_BYTES.load(Ordering::Acquire);
        assert!(simulated_read(true, SCRATCH_RETAIN_CAP + (512 << 10)).is_err());
        assert!(simulated_read(false, SCRATCH_RETAIN_CAP + (512 << 10)).is_ok());
        assert_eq!(RETAINED_BYTES.load(Ordering::Acquire), retained_before);
    })
    .join()
    .unwrap();

    // 2. Process-wide byte budget caps total retained memory across many worker threads
    // even when workers * 2 * SCRATCH_RETAIN_CAP (20 * 8 MiB = 160 MiB) exceeds the 64 MiB budget.
    let threads = 20usize;
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let b = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            {
                let mut src = ScratchBuf::take(ScratchSlot::Source, SCRATCH_RETAIN_CAP);
                let mut mid = ScratchBuf::take(ScratchSlot::Intermediate, SCRATCH_RETAIN_CAP);
                src.as_mut_slice()[0] = 1;
                mid.as_mut_slice()[0] = 2;
            }
            // Wait while all 20 threads hold whatever fit under PROCESS_SCRATCH_BUDGET.
            b.wait();
            assert!(
                RETAINED_BYTES.load(Ordering::Acquire) <= PROCESS_SCRATCH_BUDGET,
                "retained bytes {} exceeded process budget {}",
                RETAINED_BYTES.load(Ordering::Acquire),
                PROCESS_SCRATCH_BUDGET
            );
            b.wait();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    // After all worker threads exit, WorkerScratch::drop releases their retained bytes.
    assert_eq!(RETAINED_BYTES.load(Ordering::Acquire), retained_at_start);
}

#[test]
#[ignore = "benchmark"]
fn benchmark_worker_scratch_vs_fresh_alloc() {
    use std::time::Instant;

    let sizes = [512 << 10, 1 << 20, 2 << 20, 768 << 10];
    let threads = 8usize;
    let iters = 250usize;

    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut sum = 0u64;
                for i in 0..iters {
                    let size = sizes[i & 3];
                    let mut buf = vec![0u8; size];
                    buf[0] = i as u8;
                    buf[size - 1] = (i >> 2) as u8;
                    sum = sum.wrapping_add(u64::from(buf[0]) + u64::from(buf[size - 1]));
                }
                std::hint::black_box(sum);
            });
        }
    });
    let old_dt = t0.elapsed();

    let t1 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut sum = 0u64;
                for i in 0..iters {
                    let size = sizes[i & 3];
                    let mut buf = ScratchBuf::take(ScratchSlot::Source, size);
                    let slice = buf.as_mut_slice();
                    slice[0] = i as u8;
                    slice[size - 1] = (i >> 2) as u8;
                    sum = sum.wrapping_add(u64::from(slice[0]) + u64::from(slice[size - 1]));
                }
                std::hint::black_box(sum);
            });
        }
    });
    let new_dt = t1.elapsed();

    eprintln!(
        "8T x {iters} scratch buffers (512 KiB–2 MiB): old(vec![0; size])={:.2} ms -> new(ScratchBuf TLS)={:.2} ms, speedup={:.2}x",
        old_dt.as_secs_f64() * 1e3,
        new_dt.as_secs_f64() * 1e3,
        old_dt.as_secs_f64() / new_dt.as_secs_f64(),
    );
}

#[test]
fn dstorage_workers_are_capped_by_installed_memory() {
    assert_eq!(dstorage_workers_for(Some(15), 16), 4);
    assert_eq!(dstorage_workers_for(Some(16), 16), 4);
    assert_eq!(dstorage_workers_for(Some(17), 16), 6);
    assert_eq!(dstorage_workers_for(Some(23), 16), 6);
    assert_eq!(dstorage_workers_for(Some(24), 16), 6);
    assert_eq!(dstorage_workers_for(Some(25), 16), 12);
    assert_eq!(dstorage_workers_for(Some(31), 24), 12);
    assert_eq!(dstorage_workers_for(Some(32), 16), 12);
    assert_eq!(dstorage_workers_for(Some(33), 32), 16);
    assert_eq!(dstorage_workers_for(Some(63), 32), 16);
    assert_eq!(dstorage_workers_for(Some(64), 32), 16);
    assert_eq!(dstorage_workers_for(Some(65), 32), 24);
    assert_eq!(dstorage_workers_for(Some(128), 32), 24);
    assert_eq!(dstorage_workers_for(None, 12), 8);
    assert_eq!(dstorage_workers_for(Some(32), 4), 4);
    assert_eq!(dstorage_workers_for(Some(16), 0), 1);
}

fn test_lanes(staging: u64) -> Lanes {
    Lanes {
        lanes: HashMap::new(),
        destinations: Default::default(),
        next_id: 0,
        next_seq: 0,
        staged: 0,
        staging,
        starved: false,
        blocked: None,
        clock: [0; PRIORITY_CLASSES],
        now: 0,
        lane_now: [0; PRIORITY_CLASSES],
    }
}

fn test_req(source_size: u32, options: u64) -> Request {
    Request {
        options,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: source_size,
        source: std::ptr::null(),
        offset: 0,
        source_size,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

#[test]
fn submit_keeps_command_capacity_and_global_read_order_across_batches() {
    let mut lanes = test_lanes(32 << 20);
    lanes.lanes.insert(1, Lane::new(0, 8));
    lanes.lanes.insert(2, Lane::new(0, 8));
    let mut capacity = None;
    let mut address = None;
    for (batch, id) in [1, 2, 1].into_iter().enumerate() {
        let lane = lanes.lanes.get_mut(&id).unwrap();
        for item in 0..4 {
            let mut request = test_req(16, 0);
            request.tag = (batch * 4 + item) as u64;
            lane.unsubmitted
                .push(Command::Read(QueuedRequest::new(request), None));
        }
        if id == 1 {
            let held = *capacity.get_or_insert(lane.unsubmitted.capacity());
            let at = *address.get_or_insert(lane.unsubmitted.as_ptr());
            assert_eq!(lane.unsubmitted.capacity(), held);
            assert_eq!(lane.unsubmitted.as_ptr(), at);
        }
        lanes.submit(id);
        let lane = &lanes.lanes[&id];
        assert!(lane.unsubmitted.is_empty());
        if id == 1 {
            assert_eq!(lane.unsubmitted.capacity(), capacity.unwrap());
            assert_eq!(lane.unsubmitted.as_ptr(), address.unwrap());
        }
    }
    assert_eq!(lanes.next_seq, 12);
    let mut reads: Vec<_> = lanes
        .lanes
        .values()
        .flat_map(|lane| {
            lane.reads
                .iter()
                .map(|(seq, request, _, _)| (*seq, request.tag))
        })
        .collect();
    reads.sort_unstable();
    assert_eq!(reads, (0..12).map(|n| (n, n)).collect::<Vec<_>>());
    lanes.submit(1);
    assert_eq!(lanes.next_seq, 12);
    assert_eq!(lanes.lanes[&1].unsubmitted.capacity(), capacity.unwrap());
}

fn status_array_for_test(count: u32) -> Array {
    let mut raw = std::ptr::null_mut();
    assert_eq!(
        create_status_array(
            std::ptr::null(),
            count,
            std::ptr::null(),
            std::ptr::null(),
            &mut raw
        ),
        S_OK
    );
    raw.cast()
}

fn test_status(array: Array, index: u32) -> Command {
    add_ref_instance(array);
    unsafe { &*array }.state.entries[index as usize].store(E_PENDING, Ordering::Release);
    Command::Status(Status {
        array,
        index,
        submitted: Stamp::now(),
    })
}

#[test]
fn repeated_submit_preserves_status_boundaries_and_releases_status_ownership() {
    let array = status_array_for_test(2);
    let mut lanes = test_lanes(32 << 20);
    lanes.lanes.insert(1, Lane::new(0, 8));
    for _ in 0..3 {
        let lane = lanes.lanes.get_mut(&1).unwrap();
        lane.unsubmitted
            .push(Command::Read(QueuedRequest::new(test_req(16, 0)), None));
        lane.unsubmitted.push(test_status(array, 0));
        lane.unsubmitted
            .push(Command::Read(QueuedRequest::new(test_req(16, 0)), None));
        lane.unsubmitted.push(test_status(array, 1));
        lanes.submit(1);
        assert_eq!(unsafe { &*array }.refs.load(Ordering::Acquire), 3);
        let first = lanes.start().unwrap();
        let second = lanes.start().unwrap();
        lanes.finish(&second, Err(E_INVALIDARG));
        assert_eq!(status_result(array, 0), E_PENDING);
        assert_eq!(status_result(array, 1), E_PENDING);
        lanes.finish(&first, Ok(()));
        assert_eq!(status_result(array, 0), S_OK);
        assert_eq!(status_result(array, 1), E_INVALIDARG);
        assert_eq!(unsafe { &*array }.refs.load(Ordering::Acquire), 1);
        assert!(lanes.lanes[&1].statuses.is_empty());
        assert!(lanes.lanes[&1].running.is_empty());
    }
    release(array);
}

#[test]
fn closing_unsubmitted_status_releases_ownership_and_aborts_it() {
    let queue = queue_for_test();
    let array = status_array_for_test(1);
    enqueue_status(queue, array, 0);
    assert_eq!(unsafe { &*array }.refs.load(Ordering::Acquire), 2);
    close(queue);
    assert_eq!(status_result(array, 0), E_ABORT);
    assert_eq!(unsafe { &*array }.refs.load(Ordering::Acquire), 1);
    release(queue);
    release(array);
}

#[test]
fn closing_submitted_unstarted_status_aborts_it() {
    let queue = queue_for_test();
    let array = status_array_for_test(1);
    let scheduler = scheduler().unwrap();
    // A read ahead of the status, kept unstarted by reserving staging
    // (as in `close_lane_releases_submitted_unstarted_mip_destinations`:
    // 1 byte staged + a read needing all of it cannot start), so the
    // submitted status stays pending in `lane.statuses` — a lone
    // status would flush `S_OK` at submit, there being no read
    // ahead of it to wait for.
    let source_size = {
        let mut lanes = scheduler.lock();
        lanes.staged += 1;
        u32::try_from(lanes.staging.max(1)).unwrap_or(u32::MAX)
    };
    let req = Request {
        options: 0,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: 64,
        source: std::ptr::null(),
        offset: 0,
        source_size,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(queue, &req);
    enqueue_status(queue, array, 0);
    submit(queue);
    assert_eq!(unsafe { &*array }.refs.load(Ordering::Acquire), 2);
    close(queue);
    {
        let mut lanes = scheduler.lock();
        lanes.staged -= 1;
        scheduler.work.notify_all();
    }
    assert_eq!(status_result(array, 0), E_ABORT);
    assert_eq!(unsafe { &*array }.refs.load(Ordering::Acquire), 1);
    release(queue);
    release(array);
}

include!("submit_bench.rs");

fn push_read(lanes: &mut Lanes, id: u64, source_size: u32) {
    lanes
        .lanes
        .get_mut(&id)
        .unwrap()
        .unsubmitted
        .push(Command::Read(
            QueuedRequest::new(test_req(source_size, 0)),
            None,
        ));
    lanes.submit(id);
}

#[test]
fn queue_priority_preserves_all_four_console_classes() {
    let classes = [-1, 0, 1, 2].map(|priority| Lane::new(priority, 8).class);
    assert_eq!(classes, [0, 1, 2, 3]);
    assert_eq!(Lane::new(i8::MIN, 8).class, 0);
    assert_eq!(Lane::new(i8::MAX, 8).class, 3);
}

#[test]
fn realtime_lane_has_its_own_virtual_clock_after_high_starts() {
    let mut lanes = test_lanes(32 << 20);
    lanes.lanes.insert(1, Lane::new(1, 8));
    lanes.lanes.insert(2, Lane::new(1, 8));
    lanes.lanes.insert(3, Lane::new(2, 8));
    push_read(&mut lanes, 1, 1 << 20);
    push_read(&mut lanes, 2, 1 << 20);
    push_read(&mut lanes, 3, 1 << 20);

    // The first high-priority request ties at virtual time zero and starts
    // before real-time. Once high advances its class clock, real-time must
    // win before another high lane; the old three-class clamp merged them.
    let high = lanes.start().expect("high-priority request starts");
    assert_eq!(high.lane, 1);
    lanes.finish(&high, Ok(()));

    let realtime = lanes.start().expect("real-time request starts next");
    assert_eq!(realtime.lane, 3);
    lanes.finish(&realtime, Ok(()));
}

#[test]
fn start_bypasses_head_of_line_blocking_across_lanes_and_allows_first_large_request() {
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 8));
    lanes.lanes.insert(2, Lane::new(0, 8));

    // First large request (> staging) is still allowed when staged == 0.
    push_read(&mut lanes, 1, 20 << 20);
    let mut large = lanes.start().expect("first large request allowed");
    assert_eq!(large.lane, 1);
    assert_eq!(lanes.staged, 20 << 20);
    lanes.release_staging(&mut large);
    assert_eq!(lanes.staged, 0);
    assert_eq!(large.staging, 0);
    lanes.finish(&large, Ok(()));
    assert_eq!(lanes.staged, 0);

    // Hold 10 MiB in flight; high-priority lane 1 wants 12 MiB (doesn't fit),
    // normal-priority lane 2 wants 4 MiB (fits) -> lane 2 starts instead of HoL blocking.
    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB request fits");
    assert_eq!(lanes.staged, 10 << 20);

    push_read(&mut lanes, 1, 12 << 20);
    push_read(&mut lanes, 2, 4 << 20);

    let small = lanes.start().expect("smaller lane 2 request bypasses HoL");
    assert_eq!(small.lane, 2);
    assert_eq!(lanes.staged, 14 << 20);
    assert!(!lanes.starved);

    // Now only lane 1's 12 MiB remains and doesn't fit -> starved.
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&hold, Ok(()));
    lanes.finish(&small, Ok(()));
    assert_eq!(lanes.staged, 0);
    let now_fits = lanes.start().expect("lane 1 fits once staging freed");
    assert_eq!(now_fits.lane, 1);
    lanes.finish(&now_fits, Ok(()));
}

#[test]
fn start_prevents_hol_starvation_under_sustained_small_requests() {
    // 1. Sustained stream of small requests while a holding job keeps staging > 0.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB hold starts");
    assert_eq!(lanes.staged, 10 << 20);

    push_read(&mut lanes, 1, 12 << 20);
    for _ in 0..8 {
        push_read(&mut lanes, 2, 2 << 20);
    }

    let mut bypasses = 0usize;
    for _ in 0..(MAX_HOL_BYPASS + 4) {
        if let Some(job) = lanes.start() {
            assert_eq!(job.lane, 2, "only small fitting requests may bypass hold");
            bypasses += 1;
            lanes.finish(&job, Ok(()));
            push_read(&mut lanes, 2, 2 << 20);
        } else {
            assert!(lanes.starved);
            break;
        }
    }
    assert_eq!(bypasses, MAX_HOL_BYPASS);

    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 0);
    let large = lanes
        .start()
        .expect("blocked large winner starts immediately after drain");
    assert_eq!(large.lane, 1);
    assert_eq!(large.staging, 12 << 20);
    lanes.finish(&large, Ok(()));

    // 2. Partial drain where hold finishes while a 6 MiB bypass stays in flight:
    //    subsequent 6 MiB requests cannot keep staged >= 6 MiB forever.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 8 << 20);
    let hold = lanes.start().expect("8 MiB hold starts");
    push_read(&mut lanes, 1, 12 << 20);
    push_read(&mut lanes, 2, 6 << 20);
    push_read(&mut lanes, 2, 6 << 20);

    let mut in_flight = lanes.start().expect("first 6 MiB bypasses hold");
    assert_eq!(in_flight.lane, 2);
    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 6 << 20);

    let mut total_bypasses = 1usize;
    for _ in 0..MAX_HOL_BYPASS {
        push_read(&mut lanes, 2, 6 << 20);
        if let Some(next) = lanes.start() {
            assert_eq!(next.lane, 2);
            total_bypasses += 1;
            lanes.finish(&in_flight, Ok(()));
            in_flight = next;
        } else {
            assert!(lanes.starved);
            break;
        }
    }
    assert_eq!(total_bypasses, MAX_HOL_BYPASS);
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&in_flight, Ok(()));
    assert_eq!(lanes.staged, 0);
    let large = lanes
        .start()
        .expect("12 MiB winner starts once remaining bypass drains");
    assert_eq!(large.lane, 1);
    lanes.finish(&large, Ok(()));

    // 3. Oversized winner (> staging) still starts at staged == 0 even with small stream.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB hold starts");
    push_read(&mut lanes, 1, 20 << 20);
    for _ in 0..8 {
        push_read(&mut lanes, 2, 2 << 20);
    }

    for _ in 0..MAX_HOL_BYPASS {
        let job = lanes.start().expect("bypass within budget");
        assert_eq!(job.lane, 2);
        lanes.finish(&job, Ok(()));
        push_read(&mut lanes, 2, 2 << 20);
    }
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 0);
    let oversized = lanes
        .start()
        .expect("oversized request starts when staged == 0");
    assert_eq!(oversized.lane, 1);
    assert_eq!(lanes.staged, 20 << 20);
    lanes.finish(&oversized, Ok(()));

    let resumed = lanes
        .start()
        .expect("small stream resumes once oversized finishes");
    assert_eq!(resumed.lane, 2);
    lanes.finish(&resumed, Ok(()));
}

/// One at a time for the tests that hand out a mip buffer. They ask
/// `luna_gpu::mips` what lies at their buffer's address after it is
/// freed, and that table is the process's: run together, one test's new
/// buffer can be given the address another's has just left, which then
/// reads as a buffer where the test expects the title's own memory.
fn mip_buffers() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock_or_poison()
}

fn mip_handle_with_buffer(len: u64) -> (u64, *mut u8) {
    let handle = luna_gpu::mips::hand_out(&luna_gpu::mips::Range {
        kind: luna_gpu::mips::Kind::Whole,
        texinfo: 0x1000,
        class: 0,
        desc: [0; 14],
        first: 0,
        size: len,
        cpu_read: true,
        shifted: false,
        content: None,
    });
    let ptr = luna_gpu::mips::read_into(handle, 0, len);
    luna_gpu::mips::issued(handle);
    assert!(luna_gpu::mips::reads_pending(handle));
    assert!(matches!(
        luna_gpu::mips::destination(ptr as usize, len as usize),
        Destination::Buffer(_)
    ));
    (handle, ptr)
}

#[test]
fn close_lane_releases_unsubmitted_mip_destinations() {
    let _one = mip_buffers();
    let q = queue_for_test();
    let (handle, ptr) = mip_handle_with_buffer(64);
    let req = Request {
        options: MEMORY_SOURCE,
        destination: ptr.cast(),
        _page_offset: 0,
        destination_size: 64,
        source: std::ptr::null(),
        offset: 0,
        source_size: 64,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(q, &req);
    close(q);

    assert!(
        !luna_gpu::mips::reads_pending(handle),
        "closing a queue with an unsubmitted mip read must land it failed"
    );
    assert!(
        matches!(
            luna_gpu::mips::destination(ptr as usize, 64),
            Destination::Title
        ),
        "transient mip buffer must be removed after unsubmitted read is dropped"
    );
    luna_gpu::mips::release(handle);
    release(q);
}

#[test]
fn close_lane_releases_submitted_unstarted_mip_destinations() {
    let _one = mip_buffers();
    let q = queue_for_test();
    let (handle, ptr) = mip_handle_with_buffer(64);
    let scheduler = scheduler().unwrap();

    // Reserve 1 byte of staging while submitting a read whose staging size
    // equals `lanes.staging`, so workers cannot start it before `close(q)`
    // drains `lane.reads` (without blocking other tests' 0-staging reads).
    let source_size = {
        let mut lanes = scheduler.lock();
        lanes.staged += 1;
        u32::try_from(lanes.staging.max(1)).unwrap_or(u32::MAX)
    };

    let req = Request {
        options: 0,
        destination: ptr.cast(),
        _page_offset: 0,
        destination_size: 64,
        source: std::ptr::null(),
        offset: 0,
        source_size,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(q, &req);
    {
        let mut lanes = scheduler.lock();
        // SAFETY: test holds `q` until `release(q)`.
        let q_id = unsafe { (*q).state.id };
        lanes.submit(q_id);
        assert_eq!(lanes.lanes[&q_id].reads.len(), 1);
    }

    close(q);
    {
        let mut lanes = scheduler.lock();
        lanes.staged -= 1;
        scheduler.work.notify_all();
    }

    assert!(
        !luna_gpu::mips::reads_pending(handle),
        "closing a queue with a submitted unstarted mip read must land it failed"
    );
    assert!(
        matches!(
            luna_gpu::mips::destination(ptr as usize, 64),
            Destination::Title
        ),
        "transient mip buffer must be removed after queued read is dropped"
    );
    luna_gpu::mips::release(handle);
    release(q);
}

#[test]
fn enqueue_on_closed_queue_releases_mip_destination() {
    let _one = mip_buffers();
    let q = queue_for_test();
    close(q);

    let (handle, ptr) = mip_handle_with_buffer(64);
    let req = Request {
        options: MEMORY_SOURCE,
        destination: ptr.cast(),
        _page_offset: 0,
        destination_size: 64,
        source: std::ptr::null(),
        offset: 0,
        source_size: 64,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(q, &req);

    assert!(
        !luna_gpu::mips::reads_pending(handle),
        "enqueueing onto an already-closed queue must land the mip destination failed"
    );
    assert!(
        matches!(
            luna_gpu::mips::destination(ptr as usize, 64),
            Destination::Title
        ),
        "transient mip buffer must be removed when enqueue drops a read on a closed queue"
    );
    luna_gpu::mips::release(handle);
    release(q);
}

fn open_file_for_test(path: &std::path::Path) -> *mut Instance<File> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut raw = std::ptr::null_mut();
    assert_eq!(
        open_file(std::ptr::null(), wide.as_ptr(), std::ptr::null(), &mut raw),
        S_OK
    );
    raw.cast()
}

#[test]
fn file_read_completes_after_title_releases_file_handle() {
    // Real read: scheduler workers retain scratch; serialize against the
    // scratch-budget test's process-global accounting.
    let _guard = SCRATCH_TEST_LOCK.lock_or_poison();
    let path =
        std::env::temp_dir().join(format!("luna-dstorage-file-addref-{}", std::process::id()));
    let expected: Vec<u8> = (0..64u8)
        .map(|b| b.wrapping_mul(3).wrapping_add(7))
        .collect();
    std::fs::write(&path, &expected).unwrap();

    let file = open_file_for_test(&path);
    // SAFETY: newly created file with refcount 1.
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);

    let q = queue_for_test();
    let array = status_array_for_test(1);
    let mut out = [0u8; 32];
    let req = Request {
        options: 0,
        destination: out.as_mut_ptr().cast(),
        _page_offset: 0,
        destination_size: out.len() as u32,
        source: file.cast(),
        offset: 16,
        source_size: out.len() as u32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(q, &req);
    // SAFETY: queue now holds a second reference on `file`.
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 2);

    // Title drops its own reference immediately after enqueueing, before Submit.
    assert_eq!(release::<File>(file), 1);

    enqueue_status(q, array, 0);
    submit(q);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !is_complete(array, 0) {
        assert!(
            std::time::Instant::now() < deadline,
            "file read did not complete in time"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    assert_eq!(status_result(array, 0), S_OK);
    assert_eq!(&out[..], &expected[16..48]);
    // `open_file` opens without `FILE_SHARE_DELETE`; immediate removal proves
    // the worker released the last `IDStorageFile` reference and closed its
    // OS handles before publishing status completion.
    std::fs::remove_file(&path).unwrap();

    release(array);
    release(q);
}

#[test]
fn closing_queue_and_closed_enqueue_release_file_reference() {
    let _guard = SCRATCH_TEST_LOCK.lock_or_poison();
    let path =
        std::env::temp_dir().join(format!("luna-dstorage-file-close-{}", std::process::id()));
    std::fs::write(&path, [0x5Au8; 64]).unwrap();
    let file = open_file_for_test(&path);

    let make_req = |options: u64, source_size: u32| Request {
        options,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: source_size,
        source: file.cast(),
        offset: 0,
        source_size,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };

    // 1. Unsubmitted file read dropped by `close(q)` releases its reference.
    let q1 = queue_for_test();
    enqueue_request(q1, &make_req(0, 16));
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 2);
    close(q1);
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);
    release(q1);

    // 2. Submitted-but-unstarted file read dropped by `close(q)` releases its reference.
    let q2 = queue_for_test();
    let scheduler = scheduler().unwrap();
    let source_size = {
        let mut lanes = scheduler.lock();
        lanes.staged += 1;
        u32::try_from(lanes.staging.max(1)).unwrap_or(u32::MAX)
    };
    enqueue_request(q2, &make_req(0, source_size));
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 2);
    {
        let mut lanes = scheduler.lock();
        // SAFETY: test holds `q2` until `release(q2)`.
        let q_id = unsafe { (*q2).state.id };
        lanes.submit(q_id);
        assert_eq!(lanes.lanes[&q_id].reads.len(), 1);
    }
    close(q2);
    {
        let mut lanes = scheduler.lock();
        lanes.staged -= 1;
        scheduler.work.notify_all();
    }
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);
    release(q2);

    // 3. Enqueueing onto an already-closed queue releases its reference immediately.
    let q3 = queue_for_test();
    close(q3);
    enqueue_request(q3, &make_req(0, 16));
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);

    // 4. Memory-source and unsupported-option requests do not touch `file`'s refcount.
    let q4 = queue_for_test();
    enqueue_request(q4, &make_req(MEMORY_SOURCE, 16));
    enqueue_request(q4, &make_req(PAGE_DESTINATION, 16));
    enqueue_request(q4, &make_req(1 << 23, 16));
    assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);
    close(q4);
    release(q3);
    release(q4);

    assert_eq!(release::<File>(file), 0);
    std::fs::remove_file(&path).unwrap();
}
