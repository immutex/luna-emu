use super::changed::changed_runs_scalar;
use super::idle::{idle_wait_ms, windows_held};
use super::winlookup::window_of;
use super::*;

#[test]
fn snapshot_pool_caps_at_kept_and_rejects_oversized_single_buffers() {
    let _drain = std::mem::take(&mut *POOL.lock_or_poison());
    // Single buffer > 64 MiB must be refused, not kept.
    give_back(Vec::with_capacity(SNAPSHOT_POOL_KEPT + 4096));
    assert!(POOL.lock_or_poison().is_empty());

    // Returning 3 * 30 MiB = 90 MiB keeps total <= 64 MiB (at most 2 buffers = 60 MiB).
    for _ in 0..3 {
        give_back(Vec::with_capacity(30 << 20));
    }
    {
        let pool = POOL.lock_or_poison();
        let total: usize = pool.iter().map(Vec::capacity).sum();
        assert!(
            total <= SNAPSHOT_POOL_KEPT,
            "total {total} exceeded {SNAPSHOT_POOL_KEPT}"
        );
        assert_eq!(pool.len(), 2);
    }

    // Reuse pops a matching buffer.
    let reused = pooled(20 << 20);
    assert!(reused.capacity() >= (20 << 20));
    assert_eq!(POOL.lock_or_poison().len(), 1);
    drop(reused);
    let _drain = std::mem::take(&mut *POOL.lock_or_poison());
}

/// The memory line's count of windows: each copy once, and apart those
/// the sweep cannot let go, by what keeps them.
#[test]
fn windows_are_counted_once_and_by_what_keeps_them() {
    const MIB: u64 = 1 << 20;
    // Copy, bytes, holders of the `Arc`, references on the host buffer.
    let windows = [
        // Held by the table alone, shown by no slot: the sweep's to take.
        (0x1000, 4 * MIB, 1, 1),
        // A list, a pass or a numbering holds it too.
        (0x2000, 4 * MIB, 2, 1),
        // A view slot shows its buffer.
        (0x3000, 8 * MIB, 1, 2),
        // Both.
        (0x4000, 4 * MIB, 3, 5),
        // The first again, under another key.
        (0x1000, 4 * MIB, 1, 1),
    ];
    assert_eq!(
        windows_held(windows.into_iter()),
        [4, 20 * MIB, 2, 8 * MIB, 2, 12 * MIB]
    );
    assert_eq!(windows_held(std::iter::empty()), [0; 6]);
}

/// A window's place and size follow from the ask alone, so the same
/// memory asked for again finds the same window and the table gains no
/// entry: it grows only with the memory the title's asks reach.
#[test]
fn asks_in_one_window_share_its_key() {
    let first = window_of(0x4000_1000, 0x4000_1001, WINDOW);
    assert_eq!(first, (0x4000_0000, WINDOW));
    assert_eq!(window_of(0x403f_ff00, 0x4040_0000, WINDOW), first);
    // An ask that crosses the window's end takes the next one too,
    // under a key of its own.
    assert_eq!(
        window_of(0x403f_ff00, 0x4040_0001, WINDOW),
        (0x4000_0000, 2 * WINDOW)
    );
}

#[test]
fn changed_runs_matches_scalar_across_edge_cases_and_fuzz() {
    // Empty, short, and exact-boundary lengths.
    for len in [
        0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 95, 96, 128, 257,
    ] {
        let a = vec![0x5Au8; len];
        let b = vec![0x5Au8; len];
        assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));

        let c = vec![0xA5u8; len];
        assert_eq!(changed_runs(&a, &c), changed_runs_scalar(&a, &c));
    }

    // Single-byte diff at every offset 0..72 and unaligned sub-slice offsets 0..32.
    let base = [0x11u8; 104];
    for start in 0..32 {
        let a = &base[start..start + 72];
        for pos in 0..72 {
            let mut b = a.to_vec();
            b[pos] ^= 0xFF;
            assert_eq!(changed_runs(a, &b), changed_runs_scalar(a, &b));
            assert_eq!(changed_runs(a, &b), vec![(pos, 1)]);
        }
    }

    // Unequal slice lengths: must stop at min(now.len(), was.len()).
    let short = vec![1u8; 40];
    let long = vec![2u8; 96];
    assert_eq!(
        changed_runs(&short, &long),
        changed_runs_scalar(&short, &long)
    );
    assert_eq!(
        changed_runs(&long, &short),
        changed_runs_scalar(&long, &short)
    );

    // Deterministic fuzz across 4 KiB buffers with sparse, dense, and alternating runs.
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..64 {
        let len = 4096 - (case % 33);
        let mut a = vec![0u8; len];
        for byte in &mut a {
            *byte = (next() & 0xFF) as u8;
        }
        let mut b = a.clone();
        match case % 4 {
            0 => {
                // Sparse 1..64 byte runs.
                for _ in 0..12 {
                    let off = (next() as usize) % len;
                    let run = 1 + ((next() as usize) % 64).min(len - off);
                    for j in off..off + run {
                        b[j] ^= 1;
                    }
                }
            }
            1 => {
                // Alternating equal/diff every few bytes (float-like pattern).
                for j in (0..len).step_by(4) {
                    b[j] ^= 0x0F;
                    if j + 1 < len {
                        b[j + 1] ^= 0xF0;
                    }
                }
            }
            2 => {
                // Long contiguous diff crossing multiple 32-byte boundaries.
                let off = 17 + (case % 31);
                let end = (len - 19).max(off);
                for j in off..end {
                    b[j] = b[j].wrapping_add(1);
                }
            }
            _ => {
                // Identical buffer (hot unchanged-page fast path).
            }
        }
        assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));
    }
}

#[test]
fn wide_executes_empty_single_chunked_and_concurrent_batches() {
    wide(Vec::new());

    let one = Arc::new(AtomicUsize::new(0));
    let one_ref = one.clone();
    wide(vec![Box::new(move || {
        one_ref.fetch_add(1, Ordering::Relaxed);
    })]);
    assert_eq!(one.load(Ordering::Relaxed), 1);

    const N: usize = 96;
    let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..N).map(|_| AtomicUsize::new(0)).collect());
    let jobs = (0..N)
        .map(|i| {
            let seen = seen.clone();
            Box::new(move || {
                seen[i].fetch_add(1, Ordering::Relaxed);
            }) as Job
        })
        .collect();
    wide(jobs);
    for (i, c) in seen.iter().enumerate() {
        assert_eq!(c.load(Ordering::Relaxed), 1, "job {i} ran unexpected count");
    }

    std::thread::scope(|s| {
        for t in 0..4 {
            s.spawn(move || {
                let count = Arc::new(AtomicUsize::new(0));
                let jobs = (0..32)
                    .map(|_| {
                        let count = count.clone();
                        Box::new(move || {
                            count.fetch_add(1, Ordering::Relaxed);
                        }) as Job
                    })
                    .collect();
                wide(jobs);
                assert_eq!(count.load(Ordering::Relaxed), 32, "thread {t}");
            });
        }
    });
}

#[test]
fn wide_handles_zero_and_one_job_batches() {
    for _ in 0..32 {
        wide(Vec::new());

        let ran = Arc::new(AtomicUsize::new(0));
        let ran_ref = ran.clone();
        wide(vec![Box::new(move || {
            ran_ref.fetch_add(1, Ordering::Relaxed);
        })]);
        assert_eq!(ran.load(Ordering::Relaxed), 1);
    }

    let single_ran = Arc::new(AtomicUsize::new(0));
    let single_ran_ref = single_ran.clone();
    let single_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wide(vec![Box::new(move || {
            if single_ran_ref.fetch_add(1, Ordering::Relaxed) == 0 {
                panic!("single-job panic");
            }
        }) as Job]);
    }));
    assert!(single_panic.is_err());
    assert_eq!(single_ran.load(Ordering::Relaxed), 1);

    let both = Arc::new(AtomicUsize::new(0));
    let jobs = (0..2)
        .map(|_| {
            let both = both.clone();
            Box::new(move || {
                both.fetch_add(1, Ordering::Relaxed);
            }) as Job
        })
        .collect();
    wide(jobs);
    assert_eq!(both.load(Ordering::Relaxed), 2);
}

#[test]
fn wide_stress_many_workers_tiny_batches_execute_once() {
    let warmup = Arc::new(AtomicUsize::new(0));
    let (w1, w2) = (warmup.clone(), warmup.clone());
    wide(vec![
        Box::new(move || {
            w1.fetch_add(1, Ordering::Relaxed);
        }),
        Box::new(move || {
            w2.fetch_add(1, Ordering::Relaxed);
        }),
    ]);
    assert_eq!(warmup.load(Ordering::Relaxed), 2);

    const WORKERS: usize = 8;
    const ROUNDS: usize = 500;
    std::thread::scope(|s| {
        for t in 0..WORKERS {
            s.spawn(move || {
                for round in 0..ROUNDS {
                    let n = 1 + ((round + t) % 8);
                    let seen: Arc<Vec<AtomicUsize>> =
                        Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
                    let jobs = (0..n)
                        .map(|i| {
                            let seen = seen.clone();
                            Box::new(move || {
                                seen[i].fetch_add(1, Ordering::Relaxed);
                            }) as Job
                        })
                        .collect();
                    wide(jobs);
                    for (i, count) in seen.iter().enumerate() {
                        assert_eq!(
                            count.load(Ordering::Relaxed),
                            1,
                            "worker {t} round {round} job {i}/{n} ran unexpected count"
                        );
                    }
                }
            });
        }
    });
}

#[test]
fn wide_panic_runs_same_chunk_siblings_and_wakes_submitter() {
    // 64 jobs => chunk_size() == 4, so each 4-job slice is one claimed chunk.
    // Panics at 0, 5, 18, 63 cover first, middle, and last positions in a chunk.
    const N: usize = 64;
    let panic_indices = [0usize, 5, 18, 63];
    let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..N).map(|_| AtomicUsize::new(0)).collect());
    let threads: Arc<Vec<Mutex<Option<std::thread::ThreadId>>>> =
        Arc::new((0..N).map(|_| Mutex::new(None)).collect());

    let jobs: Vec<Job> = (0..N)
        .map(|i| {
            let seen = seen.clone();
            let threads = threads.clone();
            let should_panic = panic_indices.contains(&i);
            Box::new(move || {
                *threads[i].lock_or_poison() = Some(std::thread::current().id());
                seen[i].fetch_add(1, Ordering::Relaxed);
                if should_panic {
                    panic!("intentional wide job panic at {i}");
                }
            }) as Job
        })
        .collect();

    let concurrent_seen: Arc<Vec<AtomicUsize>> =
        Arc::new((0..N).map(|_| AtomicUsize::new(0)).collect());
    let concurrent_jobs: Vec<Job> = (0..N)
        .map(|i| {
            let concurrent_seen = concurrent_seen.clone();
            Box::new(move || {
                concurrent_seen[i].fetch_add(1, Ordering::Relaxed);
            }) as Job
        })
        .collect();

    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wide(jobs)));
        let _ = tx.send(res);
    });
    let (tx_other, rx_other) = std::sync::mpsc::channel();
    let handle_other = std::thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wide(concurrent_jobs)));
        let _ = tx_other.send(res);
    });

    let res = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("wide() submitter hung after panicking chunk jobs");
    let err = res.expect_err("wide() should propagate the first job panic");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&'static str>().copied())
        .unwrap_or("");
    assert!(
        msg.starts_with("intentional wide job panic at "),
        "unexpected panic: {msg:?}"
    );
    handle.join().expect("submitter wrapper thread failed");

    let res_other = rx_other
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("concurrent wide() submitter hung");
    assert!(
        res_other.is_ok(),
        "concurrent healthy batch should not inherit foreign panic"
    );
    handle_other
        .join()
        .expect("concurrent wrapper thread failed");

    for (i, count) in seen.iter().enumerate() {
        assert_eq!(
            count.load(Ordering::Relaxed),
            1,
            "job {i} ran unexpected count"
        );
    }
    for (i, count) in concurrent_seen.iter().enumerate() {
        assert_eq!(
            count.load(Ordering::Relaxed),
            1,
            "concurrent job {i} ran unexpected count"
        );
    }

    // Verify all 4 jobs in each panicking chunk shared the same thread and still ran.
    for chunk_start in [0usize, 4, 16, 60] {
        let first = threads[chunk_start]
            .lock_or_poison()
            .expect("chunk start ran");
        for offset in 1..4 {
            let sibling = threads[chunk_start + offset]
                .lock_or_poison()
                .expect("chunk sibling ran");
            assert_eq!(
                sibling,
                first,
                "job {} should share chunk thread with {}",
                chunk_start + offset,
                chunk_start
            );
        }
    }

    // Verify pool workers survived and continue serving new batches without hanging.
    let after = Arc::new(AtomicUsize::new(0));
    let follow_up: Vec<Job> = (0..16)
        .map(|_| {
            let after = after.clone();
            Box::new(move || {
                after.fetch_add(1, Ordering::Relaxed);
            }) as Job
        })
        .collect();
    let (tx2, rx2) = std::sync::mpsc::channel();
    let handle2 = std::thread::spawn(move || {
        wide(follow_up);
        let _ = tx2.send(());
    });
    rx2.recv_timeout(std::time::Duration::from_secs(5))
        .expect("worker pool hung on follow-up batch after panic");
    handle2.join().expect("follow-up wrapper thread failed");
    assert_eq!(after.load(Ordering::Relaxed), 16);
}

#[test]
fn next_batch_and_run_batch_drain_claimed_and_count_individual_jobs() {
    let make_batch = |id: u64, jobs: Vec<Job>| -> Arc<WideBatch> {
        let total = jobs.len();
        let slots = jobs
            .into_iter()
            .map(|j| std::cell::UnsafeCell::new(Some(j)))
            .collect();
        Arc::new(WideBatch {
            id,
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(total),
            slots,
            done: (Mutex::new(false), std::sync::Condvar::new()),
            panic: Mutex::new(None),
        })
    };

    let first_ran = Arc::new(AtomicUsize::new(0));
    let first_jobs: Vec<Job> = (0..8)
        .map(|_| {
            let first_ran = first_ran.clone();
            Box::new(move || {
                first_ran.fetch_add(1, Ordering::Relaxed);
            }) as Job
        })
        .collect();
    let first = make_batch(1, first_jobs);
    first.next.store(8, Ordering::Relaxed);

    let second_ran = Arc::new(AtomicUsize::new(0));
    let stop_after_chunk = Arc::new(AtomicUsize::new(1));
    let second_jobs: Vec<Job> = (0..32)
        .map(|_| {
            let second_ran = second_ran.clone();
            let stop_after_chunk = stop_after_chunk.clone();
            Box::new(move || {
                second_ran.fetch_add(1, Ordering::Relaxed);
                stop_after_chunk.store(0, Ordering::Release);
            }) as Job
        })
        .collect();
    let second = make_batch(2, second_jobs);

    let mut batches = std::collections::VecDeque::from([first, second.clone()]);
    let picked = next_batch(&mut batches).expect("unclaimed second batch should remain");
    assert_eq!(picked.id, 2);
    assert_eq!(batches.len(), 1);

    // chunk_size() for 32 jobs is 2; stopping after the first chunk must count
    // the 2 individual jobs executed rather than 1 chunk claim.
    assert_eq!(run_batch(&picked, Some(&stop_after_chunk)), 2);
    assert_eq!(second_ran.load(Ordering::Relaxed), 2);
    assert_eq!(run_batch(&picked, Some(&stop_after_chunk)), 0);

    // Drain the remaining 30 jobs and verify a stale advisory hit on an already-claimed
    // batch is harmless and next_batch clears it once visible.
    assert_eq!(run_batch(&picked, None), 30);
    assert_eq!(second_ran.load(Ordering::Relaxed), 32);
    assert_eq!(second.remaining.load(Ordering::Acquire), 0);
    assert_eq!(run_batch(&second, None), 0);
    assert_eq!(first_ran.load(Ordering::Relaxed), 0);
    assert!(next_batch(&mut batches).is_none());
    assert!(batches.is_empty());
}

/// A relay's reference takes the card's bytes where their run was
/// stored and keeps its own where it was not, also for a part that
/// starts inside the merged stretch or cuts a failed run.
#[test]
fn a_reference_keeps_its_bytes_where_the_store_failed() {
    let now: Vec<u8> = (0..32).map(|i| 100 + i).collect();
    let mut held = vec![0u8; 32];
    take_stored(&mut held, &now, 0, &[(4, 4), (20, 2)]);
    for (i, &b) in held.iter().enumerate() {
        let failed = (4..8).contains(&i) || (20..22).contains(&i);
        assert_eq!(b, if failed { 0 } else { now[i] }, "byte {i}");
    }
    // A part of the stretch from offset 6 on (offsets 6..16).
    let mut held = vec![0u8; 10];
    take_stored(&mut held, &now[6..16], 6, &[(4, 4), (14, 8)]);
    assert_eq!(held, [0, 0, 108, 109, 110, 111, 112, 113, 0, 0]);
    // Nothing failed: the whole of it.
    let mut held = vec![0u8; 32];
    take_stored(&mut held, &now, 0, &[]);
    assert_eq!(held, now);
}

/// A store into memory that cannot be written says so; one into our
/// own memory says it is whole.
#[test]
fn a_store_into_memory_not_there_is_reported() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    let bytes = [7u8; 64];
    // SAFETY: memory of the test's own, reserved and then committed in part.
    unsafe {
        let region = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE);
        assert!(!region.is_null());
        assert!(!VirtualAlloc(region, 0x1000, MEM_COMMIT, PAGE_READWRITE).is_null());
        let at = region.cast::<u8>();
        assert!(crate::host::write_mapped(at, bytes.as_ptr(), 64));
        assert_eq!(std::slice::from_raw_parts(at, 64), &bytes);
        // Across the end of the committed page: its last 32 bytes are
        // written, the reserved page's are not, and it is not whole.
        assert!(!crate::host::write_mapped(
            at.add(0x1000 - 32),
            bytes.as_ptr(),
            64
        ));
        assert!(!crate::host::write_mapped(
            at.add(0x1000),
            bytes.as_ptr(),
            64
        ));
        assert_ne!(VirtualFree(region, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn relief_takes_the_shortest_idle_wait_and_does_not_ask_for_free_memory() {
    assert_eq!(
        idle_wait_ms(true, || panic!("free memory is not asked for under relief")),
        2_000
    );
    assert_eq!(idle_wait_ms(false, || 30_000), 30_000);
    assert_eq!(idle_wait_ms(false, || 2_000), 2_000);
}

/// What [`Shadow::uploaded_copy`] takes its buffer through: a copy that
/// fits a piece is placed and nothing is committed for it; only a copy
/// past the largest piece (32 MiB) falls to the committed buffer.
/// Skipped without a D3D12 device.
#[test]
fn an_uploaded_copy_is_placed_and_committed_only_past_the_largest_piece() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the default adapter.
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
        assert!(
            std::env::var_os("CI").is_none(),
            "D3D12 device unavailable in CI"
        );
        eprintln!("no D3D12 device: skipped");
        return;
    }
    let device = device.expect("a device");
    for size in [1u64 << 16, 3 << 16, 32 << 20] {
        let mut committed = false;
        let buffer = super::upcopy::uploaded_buffer(&device, size, || {
            committed = true;
            None
        });
        let buffer = buffer.expect("a placed copy");
        assert!(
            !committed,
            "a copy of {size} bytes is placed, not committed"
        );
        assert!(super::upcopy::UPLOADED_PLACED.load(Ordering::Relaxed));
        // SAFETY: a live buffer.
        assert_eq!(unsafe { buffer.GetDesc() }.Width, size);
    }
    let mut committed = false;
    let none = super::upcopy::uploaded_buffer(&device, (32 << 20) + (1 << 16), || {
        committed = true;
        None
    });
    assert!(
        committed && none.is_none(),
        "past the largest piece the copy is the committed one"
    );
}

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use super::lookup1::unregister_from;
use super::registry::{Entry, insert_entry, window_snapshot};

struct TrackDrop(Arc<AtomicBool>);

impl Drop for TrackDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn test_entry(end: u64, shadow: Option<TrackDrop>) -> Entry<TrackDrop> {
    Entry {
        end,
        shadow,
        taken: false,
        upload: false,
        object: None,
    }
}

#[test]
fn unregister_retires_shadow_after_releasing_buffers_lock() {
    let dropped = Arc::new(AtomicBool::new(false));
    let table = RwLock::new(BTreeMap::from([(
        (0x1000, 0x2000),
        test_entry(0x1400, Some(TrackDrop(Arc::clone(&dropped)))),
    )]));

    let mut changed_range = None;
    let mut retired = None;
    unregister_from(
        || table.write().unwrap(),
        0x2000,
        0x1000,
        |start, end| {
            assert!(
                table.try_read().is_err(),
                "stage::changed must still run while BUFFERS write lock is held"
            );
            assert!(
                !dropped.load(Ordering::SeqCst),
                "shadow must not drop under BUFFERS write lock"
            );
            changed_range = Some((start, end));
        },
        |shadow| {
            assert!(
                table.try_write().is_ok(),
                "BUFFERS write lock must be released before retiring shadow"
            );
            assert!(
                !dropped.load(Ordering::SeqCst),
                "shadow must reach retire alive"
            );
            retired = Some(shadow);
        },
    );

    assert_eq!(changed_range, Some((0x1000, 0x1400)));
    assert!(retired.is_some());
    assert!(table.read().unwrap().is_empty());
    assert!(!dropped.load(Ordering::SeqCst));
    drop(retired);
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn insert_entry_collects_replaced_shadow_for_retirement() {
    let dropped = Arc::new(AtomicBool::new(false));
    let mut map = BTreeMap::from([(
        (0x4000, 0x5000),
        test_entry(0x4800, Some(TrackDrop(Arc::clone(&dropped)))),
    )]);
    let mut told = 0x4400;
    let mut stale = Vec::new();

    insert_entry(
        &mut map,
        (0x4000, 0x5000),
        test_entry(0x4400, None),
        &mut told,
        &mut stale,
    );

    assert_eq!(told, 0x4800);
    assert_eq!(stale.len(), 1);
    assert!(
        !dropped.load(Ordering::SeqCst),
        "replaced shadow must not drop inline under BUFFERS.write()"
    );
    drop(stale);
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn the_257th_entry_below_end_is_invisible_to_the_insert_window() {
    // 300 taken entries, each ending past the new buffer's start, keyed
    // upward from 0x1000: the window is the 256 nearest below the new end
    // (the highest keys), so the 257th down -- and every entry below it --
    // cannot be evicted by a registration over them.
    let start = 0x10_000u64;
    let mut map = BTreeMap::new();
    for i in 0..300u64 {
        let mut e = test_entry(0x20_000, None);
        e.taken = true;
        map.insert((0x1000 + i * 0x10, 7), e);
    }
    let (past_cap, near) = window_snapshot(&map, start + 0x1000, start);
    assert!(past_cap, "a 257th entry lay beyond the window");
    assert_eq!(near.len(), 256);
    let keys: Vec<(u64, usize)> = near.iter().map(|&(k, _, _, _)| k).collect();
    // The nearest entry is in, the 257th down is out.
    assert!(keys.contains(&(0x1000 + 299 * 0x10, 7)));
    assert!(!keys.contains(&(0x1000 + 43 * 0x10, 7)), "257th down");
    assert!(!keys.contains(&(0x1000, 7)), "the furthest down");
    // Exactly the top 256 keys, each taken, ending past `start`.
    assert!(near.iter().all(|&(_, end, taken, _)| end > start && taken));
}

/// The same window through [`super::registry::insert`] itself: a mirrored
/// registration over 300 taken entries (seeded straight into the table, as
/// registering them would evict each other) lets go only the 256 nearest
/// below its end; the 257th down and below stay registered. Past the cap
/// is counted at `CAP_HITS[1]` (diagnostics builds).
#[test]
fn a_registration_over_300_taken_buffers_evicts_only_the_256_nearest() {
    const BASE: u64 = 0x7e00_0600_0000;
    const RESOURCE: usize = 0xE100;
    {
        let mut map = super::registry::buffers_mut();
        for i in 0..300u64 {
            map.insert(
                (BASE + i * 0x10, RESOURCE + i as usize),
                Entry {
                    end: BASE + 0x3000,
                    shadow: None,
                    taken: true,
                    upload: false,
                    object: None,
                },
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    let before = super::registry::CAP_HITS[1].load(Ordering::Relaxed);
    super::registry::insert(
        0xE300,
        BASE + 0x1000,
        0x1000,
        super::registry::Registered::Mirrored,
    );
    #[cfg(feature = "diagnostics")]
    assert!(
        super::registry::CAP_HITS[1].load(Ordering::Relaxed) > before,
        "a 257th entry below the new end was counted at cap site 1"
    );
    {
        let map = super::registry::buffers();
        assert!(
            !map.contains_key(&(BASE + 299 * 0x10, RESOURCE + 299)),
            "the nearest taken entry was let go"
        );
        assert!(
            map.contains_key(&(BASE + 43 * 0x10, RESOURCE + 43)),
            "the 257th down stays registered"
        );
        assert!(
            map.contains_key(&(BASE, RESOURCE)),
            "the furthest seeded entry stays registered"
        );
        assert!(map.contains_key(&(BASE + 0x1000, 0xE300)), "the new entry");
    }
    // No trace for other tests: the survivors and the new entry go.
    let mut map = super::registry::buffers_mut();
    for i in 0..44u64 {
        map.remove(&(BASE + i * 0x10, RESOURCE + i as usize));
    }
    map.remove(&(BASE + 0x1000, 0xE300));
}

#[test]
fn runs_from_groups_stale_pages_as_a_reference_scan_does() {
    use super::update::{decide, runs_from};
    // Reference: extend the last run where the next stale page is
    // adjacent, else open a new one.
    fn reference(flags: &[Option<bool>], first: usize) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (i, flag) in flags.iter().enumerate() {
            if flag.is_some() {
                let page = first + i;
                match runs.last_mut() {
                    Some(last) if last.1 == page => last.1 = page + 1,
                    _ => runs.push((page, page + 1)),
                }
            }
        }
        runs
    }
    let patterns: &[&[Option<bool>]] = &[
        &[],
        &[None, None],
        &[Some(true), Some(false), Some(true)],
        &[
            Some(false),
            None,
            Some(true),
            Some(true),
            None,
            None,
            Some(false),
        ],
        &[None, Some(true), None],
        &[None, None, Some(false), Some(false)],
    ];
    for flags in patterns {
        assert_eq!(
            runs_from(flags, 10),
            reference(flags, 10),
            "flags {flags:?}"
        );
    }

    // `decide` over a snapshot: never-copied and written-after-copy pages
    // are stale (why kept), a page written at its copy time is fresh, and
    // only pages whole in the range stamp.
    let page = crate::watch::PAGE;
    let copied = [0, 5, 9];
    let written = [(100usize, 3u64), (101, 7), (102, 9)];
    let buf = (100 * page, 103 * page);
    let (flags, stamps) = decide(&copied, 100, 100, 102, &written, buf, buf);
    assert_eq!(flags, [Some(true), Some(false), None]);
    assert_eq!(stamps, [100, 101]);
    let (flags, stamps) = decide(
        &copied,
        100,
        100,
        102,
        &written,
        (100 * page + 1, 102 * page),
        buf,
    );
    assert_eq!(flags, [Some(true), Some(false), None]);
    assert_eq!(stamps, [101], "a partly-in-range page is not stamped");
}
