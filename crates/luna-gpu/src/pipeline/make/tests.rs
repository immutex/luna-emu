use super::boost::*;
use super::budget::*;
use super::done::*;
use super::leaveout::*;
use super::preconfig::*;
use super::progress::*;
use super::queues::*;
use super::residency::*;
use super::runwait::*;
use super::shared::*;
use super::watchdog::*;
use super::workers::*;
use super::*;

#[test]
fn the_world_load_marks_at_most_its_cap_and_none_when_commit_is_low() {
    assert!(world_load_may_mark(0, false));
    assert!(world_load_may_mark(WORLD_LOAD_MAX - 1, false));
    assert!(!world_load_may_mark(WORLD_LOAD_MAX, false));
    assert!(!world_load_may_mark(0, true));
}

#[test]
fn a_warmed_pipeline_is_queued_again_only_for_the_world_load() {
    assert!(!queue_skips_warmed(false, false));
    assert!(!queue_skips_warmed(false, true));
    assert!(queue_skips_warmed(true, false));
    assert!(!queue_skips_warmed(true, true));
}

#[test]
fn world_load_window_needs_the_detour_and_closes() {
    let ended = 10_000;
    // Open: detour placed, hold over, phases not built, within the window.
    assert!(in_world_load(true, false, false, ended, ended + 5_000));
    // No detour (no hook for this build, or not placed): never opens.
    assert!(!in_world_load(false, false, false, ended, ended + 5_000));
    // Still at the menu's hold, or the hold never ended.
    assert!(!in_world_load(true, true, false, ended, ended + 5_000));
    assert!(!in_world_load(true, false, false, 0, 5_000));
    // The render phases are built: closed.
    assert!(!in_world_load(true, false, true, ended, ended + 5_000));
    // Past the time limit: closed.
    assert!(in_world_load(
        true,
        false,
        false,
        ended,
        ended + WORLD_LOAD_WINDOW_MS - 1
    ));
    assert!(!in_world_load(
        true,
        false,
        false,
        ended,
        ended + WORLD_LOAD_WINDOW_MS
    ));
}

#[test]
fn asked_workers_names_the_modes_and_clamps_a_number() {
    assert_eq!(asked_workers(Some("low"), 16), Some(4));
    assert_eq!(asked_workers(Some(" LOW "), 16), Some(4));
    assert_eq!(asked_workers(Some("medium"), 16), Some(8));
    assert_eq!(asked_workers(Some("med"), 16), Some(8));
    assert_eq!(asked_workers(Some("high"), 16), Some(12));
    assert_eq!(asked_workers(Some("max"), 16), Some(16));
    assert_eq!(asked_workers(Some("full"), 16), Some(16));
    assert_eq!(asked_workers(Some("3"), 16), Some(3));
    assert_eq!(asked_workers(Some("0"), 16), Some(1));
    assert_eq!(asked_workers(Some("99"), 16), Some(32));
    assert_eq!(asked_workers(Some("default"), 16), None);
    assert_eq!(asked_workers(Some("garbage"), 16), None);
    assert_eq!(asked_workers(None, 16), None);
}

#[test]
fn the_environment_wins_over_the_settings_file_asked_workers() {
    assert_eq!(resolve_asked_workers(Some("low"), Some("max"), 16), Some(4));
    assert_eq!(
        resolve_asked_workers(Some("garbage"), Some("low"), 16),
        Some(4)
    );
    assert_eq!(resolve_asked_workers(None, Some("3"), 16), Some(3));
    assert_eq!(resolve_asked_workers(None, None, 16), None);
}

#[test]
fn keep_world_load_is_off_unless_one() {
    assert!(!parse_keep_world_load(None));
    assert!(parse_keep_world_load(Some("1")));
    assert!(parse_keep_world_load(Some(" 1 ")));
    assert!(!parse_keep_world_load(Some("")));
    assert!(!parse_keep_world_load(Some("junk")));
    assert!(!parse_keep_world_load(Some("0")));
    assert!(!parse_keep_world_load(Some(" 0 ")));
}

#[test]
fn commit_headroom_saturates_at_zero() {
    let commit = SystemCommit {
        used: 60 << 30,
        limit: 64 << 30,
        ceiling: 64 << 30,
    };
    assert_eq!(commit.headroom(), 4 << 30);
    let over_limit = SystemCommit {
        used: 65 << 30,
        ..commit
    };
    assert_eq!(over_limit.headroom(), 0);
}

#[test]
fn only_disk_warmed_unasked_pipelines_become_eligible_for_recreation() {
    let base = Arc::new(Pending::new(Vec::new(), None));
    let quad = Pending::quad_of(&base);
    for pipeline in [&*base, &quad] {
        pipeline.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(!pipeline.release_if_unasked(true));
        assert!(!pipeline.warmed.load(Ordering::Relaxed));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

        pipeline.asked.store(0, Ordering::Relaxed);
        assert!(!pipeline.release_if_unasked(false));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

        pipeline.asked.store(u64::MAX, Ordering::Relaxed);
        assert!(pipeline.release_if_unasked(false));
        assert!(pipeline.warmed.load(Ordering::Relaxed));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    }
}

#[test]
fn preload_runs_only_when_asked_for() {
    assert!(!preload_asked(None));
    // `set LARP_PRELOAD=0 && larp ...` in cmd keeps the space before `&&`.
    for off in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
        assert!(!preload_asked(Some(off)), "{off:?}");
    }
    for on in ["1", " 1 ", "on", "True", "yes"] {
        assert!(preload_asked(Some(on)), "{on:?}");
    }
}

#[test]
fn flush_limit_reads_a_padded_number() {
    assert_eq!(flush_limit_s(None), PRELOAD_FLUSH_S);
    assert_eq!(flush_limit_s(Some("30")), 30);
    assert_eq!(flush_limit_s(Some("30 ")), 30);
    assert_eq!(flush_limit_s(Some("soon")), PRELOAD_FLUSH_S);
}

#[test]
fn new_pipeline_skips_last_only_their_window() {
    use super::budget::skip_window_open;
    // No skip yet: open, whatever the time.
    assert!(skip_window_open(u64::MAX, 0, 2000));
    assert!(skip_window_open(u64::MAX, u64::MAX - 1, 2000));
    // Within the window from the first skip, and not past it.
    assert!(skip_window_open(10_000, 10_000, 2000));
    assert!(skip_window_open(10_000, 11_999, 2000));
    assert!(!skip_window_open(10_000, 12_000, 2000));
    assert!(!skip_window_open(10_000, 50_000, 2000));
    // A clock read before the first skip (another thread's) stays open.
    assert!(skip_window_open(10_000, 9_000, 2000));
}

#[test]
fn parse_wait_budget_handles_opt_in_values() {
    assert_eq!(parse_wait_budget(None), None);
    assert_eq!(parse_wait_budget(Some("")), None);
    assert_eq!(parse_wait_budget(Some("0")), None);
    assert_eq!(parse_wait_budget(Some(" 0 ")), None);
    assert_eq!(parse_wait_budget(Some("-5")), None);
    assert_eq!(parse_wait_budget(Some("invalid")), None);
    assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
    assert_eq!(
        parse_wait_budget(Some(" 12 ")),
        Some(Duration::from_millis(12))
    );
}

#[test]
fn parse_quad_prewarm_is_on_only_for_one() {
    assert!(!parse_quad_prewarm(None));
    assert!(!parse_quad_prewarm(Some("")));
    assert!(!parse_quad_prewarm(Some("0")));
    assert!(!parse_quad_prewarm(Some("true")));
    assert!(!parse_quad_prewarm(Some("11")));
    assert!(parse_quad_prewarm(Some("1")));
    assert!(parse_quad_prewarm(Some(" 1 ")));
}

#[test]
fn default_workers_are_capped_by_memory_and_never_exceed_the_processors_share() {
    // 12 threads: 9 by the processors, 8 with 32 GiB (reported as 31).
    assert_eq!(default_workers_for(12, Some(31)), 9);
    assert_eq!(default_workers_for(12, Some(32)), 9);
    assert_eq!(default_workers_for(24, Some(31)), 12);
    assert_eq!(default_workers_for(12, Some(15)), 4);
    assert_eq!(default_workers_for(12, Some(23)), 6);
    assert_eq!(default_workers_for(12, Some(63)), 9);
    assert_eq!(default_workers_for(12, None), 8);
    // A large PC keeps what it had without the cap.
    assert_eq!(default_workers_for(32, Some(63)), 16);
    assert_eq!(default_workers_for(32, Some(127)), 24);
    assert_eq!(default_workers_for(64, Some(255)), 24);
    // Never fewer than 2, and memory never raises the count.
    assert_eq!(default_workers_for(1, Some(7)), 2);
    assert_eq!(default_workers_for(4, Some(127)), 3);
}

/// A mesh and pixel pipeline whose programs store (`true`) or not.
fn graphics(stores: [bool; 2]) -> Pending {
    let shaders = [("mesh", stores[0]), ("pixel", stores[1])].map(|(stage, stores)| {
        Arc::new(Shader {
            stage,
            cull: false,
            hash: stage.to_owned(),
            full_hash: *blake3::hash(stage.as_bytes()).as_bytes(),
            container: crate::pipeline::ContainerSlot::empty(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            stores_any: OnceLock::from(stores),
            builder_shader: OnceLock::new(),
            translation_state: std::sync::atomic::AtomicU8::new(2),
            prequeued: std::sync::atomic::AtomicBool::new(false),
            lists: OnceLock::new(),
        })
    });
    Pending::new(shaders.into(), None)
}

/// A pipeline of `(stage, hash, stores)` programs.
fn with_stores(programs: &[(&'static str, &str, bool)]) -> Pending {
    let shaders = programs.iter().map(|&(stage, hash, stores)| {
        Arc::new(Shader {
            stage,
            cull: false,
            hash: hash.to_owned(),
            full_hash: *blake3::hash(hash.as_bytes()).as_bytes(),
            container: crate::pipeline::ContainerSlot::empty(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            stores_any: OnceLock::from(stores),
            builder_shader: OnceLock::new(),
            translation_state: std::sync::atomic::AtomicU8::new(2),
            prequeued: std::sync::atomic::AtomicBool::new(false),
            lists: OnceLock::new(),
        })
    });
    Pending::new(shaders.collect(), None)
}

#[test]
fn only_new_draws_that_store_nothing_may_be_skipped() {
    use super::budget::may_skip;
    // New to the cache, and neither program stores: a skip loses pixels only.
    assert!(may_skip(&graphics([false, false])));
    // A program that can store (a UAV, title memory, an image) keeps the wait.
    assert!(!may_skip(&graphics([false, true])));
    assert!(!may_skip(&graphics([true, false])));
    // Known to the cache: made from its blob, it waits as before.
    let warmed = graphics([false, false]);
    warmed.warmed.store(true, Ordering::Relaxed);
    assert!(!may_skip(&warmed));
    // A program whose code is unknown counts as storing (`stores_anything`).
    assert!(!may_skip(&Pending::new(
        vec![pending("pixel", "unknown").shaders[0].clone()],
        None
    )));
    // Lasting (a dispatch, a bake's pixel program): never skipped, even
    // when nothing it runs stores.
    assert!(!may_skip(&with_stores(&[("compute", "c", false)])));
    let bake = crate::draw::BAKE_PIXEL_SHADERS[0];
    assert!(!may_skip(&with_stores(&[
        ("vertex", "v", false),
        ("pixel", bake, false)
    ])));
    assert!(may_skip(&with_stores(&[
        ("vertex", "v", false),
        ("pixel", "p", false)
    ])));
}

fn pending_with_size(stage: &'static str, name: &str, bytes: usize) -> Arc<Pending> {
    let shader = Arc::new(Shader {
        stage,
        cull: false,
        hash: name.to_owned(),
        full_hash: *blake3::hash(name.as_bytes()).as_bytes(),
        stores_any: OnceLock::new(),
        builder_shader: OnceLock::new(),
        container: crate::pipeline::ContainerSlot::new(&vec![0xab; bytes]),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        translation_state: AtomicU8::new(super::super::TRANSLATION_UNTRANSLATED),
        prequeued: AtomicBool::new(false),
        lists: OnceLock::new(),
    });
    Arc::new(Pending::new(vec![shader], None))
}

fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
    pending_with_size(stage, name, 0)
}

fn drained(queue: &mut Queue) -> Vec<String> {
    std::iter::from_fn(|| {
        queue
            .pop_with_cap(
                0,
                heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
            )
            .map(|j| j.pending)
    })
    .map(|p| p.shaders[0].hash.clone())
    .collect()
}

#[test]
fn queue_makes_asked_first_then_compute_then_graphics() {
    let mut queue = Queue::new();
    let [v1, c1, v2, c2] = [
        pending("vertex", "v1"),
        pending("compute", "c1"),
        pending("vertex", "v2"),
        pending("compute", "c2"),
    ];
    for p in [&v1, &c1, &v2, &c2] {
        assert_eq!(
            queue.push_classified(p, QUEUED, p.is_resident_candidate()),
            Some(true)
        );
    }
    // Queued again changes nothing; asked for, it goes ahead of all.
    assert_eq!(
        queue.push_classified(&v1, QUEUED, v1.is_resident_candidate()),
        None
    );
    assert_eq!(
        queue.push_classified(&v2, REQUESTED, v2.is_resident_candidate()),
        Some(false)
    );
    assert_eq!(drained(&mut queue), ["v2", "c1", "c2", "v1"]);
    assert_eq!(v1.queue_state.load(Ordering::Relaxed), MAKING);
}

fn shader(stage: &'static str, name: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        cull: false,
        hash: name.to_owned(),
        full_hash: *blake3::hash(name.as_bytes()).as_bytes(),
        stores_any: OnceLock::new(),
        builder_shader: OnceLock::new(),
        container: crate::pipeline::ContainerSlot::empty(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        translation_state: AtomicU8::new(0),
        prequeued: AtomicBool::new(false),
        lists: OnceLock::new(),
    })
}

/// What worker `worker` pops, by its shaders' names.
fn took(queue: &mut Queue, worker: usize) -> String {
    let p = queue
        .pop_with_cap(
            worker,
            heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
        )
        .map(|j| j.pending)
        .expect("a pipeline queued");
    p.shaders
        .iter()
        .map(|s| s.hash.as_str())
        .collect::<Vec<_>>()
        .join("+")
}

#[test]
fn graphics_lane_passes_over_a_shader_another_worker_compiles_first() {
    let [m1, m2, m3, m4] = ["m1", "m2", "m3", "m4"].map(|n| shader("mesh", n));
    let [pa, pb, pc, pd, pe, pf, pg] =
        ["pa", "pb", "pc", "pd", "pe", "pf", "pg"].map(|n| shader("pixel", n));
    let of =
        |m: &Arc<Shader>, p: &Arc<Shader>| Arc::new(Pending::new(vec![m.clone(), p.clone()], None));
    let mut queue = Queue::new();
    let [a1, a2, b1, c1] = [of(&m1, &pa), of(&m1, &pb), of(&m2, &pc), of(&m3, &pd)];
    for p in [&a1, &a2, &b1, &c1] {
        queue.push_classified(p, QUEUED, p.is_resident_candidate());
    }
    assert_eq!(took(&mut queue, 0), "m1+pa");
    // m1 is being compiled by worker 0: a2 waits, not compiled twice.
    assert_eq!(took(&mut queue, 1), "m2+pc");
    // One asked for by a draw goes first all the same.
    let asked = of(&m1, &pe);
    queue.push_classified(&asked, REQUESTED, asked.is_resident_candidate());
    assert_eq!(took(&mut queue, 2), "m1+pe");
    // Worker 0 made a1: m1 is compiled, a2 is next again, in order.
    assert_eq!(took(&mut queue, 0), "m1+pb");
    assert_eq!(took(&mut queue, 1), "m3+pd");
    // With none to pass to, the front one is made anyway.
    let [e1, e2] = [of(&m4, &pf), of(&m4, &pg)];
    queue.push_classified(&e1, QUEUED, e1.is_resident_candidate());
    queue.push_classified(&e2, QUEUED, e2.is_resident_candidate());
    assert_eq!(took(&mut queue, 0), "m4+pf");
    assert_eq!(took(&mut queue, 1), "m4+pg");
    assert!(
        queue
            .pop_with_cap(
                2,
                heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize)
            )
            .map(|j| j.pending)
            .is_none()
    );
    // A quad mask variant shares its base's mesh program, not its pixel one.
    let quad = Pending::quad_of(&a1);
    let [base, variant] = [
        a1.stage_keys().collect::<Vec<_>>(),
        quad.stage_keys().collect::<Vec<_>>(),
    ];
    assert_eq!(base[0], variant[0]);
    assert_ne!(base[1], variant[1]);
}

#[test]
fn queue_passes_over_one_a_title_thread_claimed() {
    let mut queue = Queue::new();
    let [a, b] = [pending("compute", "a"), pending("compute", "b")];
    queue.push_classified(&a, QUEUED, a.is_resident_candidate());
    queue.push_classified(&b, QUEUED, b.is_resident_candidate());
    a.queue_state.store(MAKING, Ordering::Relaxed);
    assert_eq!(drained(&mut queue), ["b"]);
}

#[test]
fn hold_priority_switch_parses() {
    assert!(parse_raise_in_hold(Some("normal")));
    assert!(parse_raise_in_hold(Some(" 1 ")));
    assert!(!parse_raise_in_hold(Some("Below")));
    assert!(!parse_raise_in_hold(Some(" 0 ")));
    // The default is below normal on every host: `normal` is opt-in only.
    // Literals, not `RAISE_IN_HOLD_DEFAULT`, so flipping the default fails.
    assert!(!parse_raise_in_hold(None));
    assert!(!parse_raise_in_hold(Some("")));
    assert!(!parse_raise_in_hold(Some("other")));
    assert!(!raised_now(true, parse_raise_in_hold(None)));
}

#[test]
fn the_hold_has_a_worker_for_each_processor_within_the_memory_and_the_extra_leave_after() {
    assert_eq!(hold_workers_for(12, Some(31)), 12);
    assert_eq!(hold_workers_for(12, Some(15)), 4);
    assert_eq!(hold_workers_for(12, Some(23)), 6);
    assert_eq!(hold_workers_for(16, Some(31)), 12);
    assert_eq!(hold_workers_for(32, Some(63)), 16);
    assert_eq!(hold_workers_for(64, Some(255)), 24);
    assert_eq!(hold_workers_for(1, None), 2);
    for (logical, ram) in [
        (1, None),
        (4, Some(7)),
        (12, Some(31)),
        (32, Some(127)),
        (128, Some(15)),
    ] {
        assert!(
            hold_workers_for(logical, ram) >= default_workers_for(logical, ram),
            "{logical} {ram:?}"
        );
    }
}

#[test]
fn in_play_worker_cap_retires_extra_workers_only_after_phases_done() {
    assert_eq!(in_play_workers_for(1), 1);
    assert_eq!(in_play_workers_for(2), 2);
    assert_eq!(in_play_workers_for(9), 2);
    // While holding: all workers stay.
    assert!(!leaves_for_phase(11, 9, 2, true, false));
    assert!(!leaves_for_phase(11, 9, 2, true, true));
    // During world load (!holding && !phases_done): 0..9 stay, 9+ leave.
    assert!(!leaves_for_phase(2, 9, 2, false, false));
    assert!(!leaves_for_phase(8, 9, 2, false, false));
    assert!(leaves_for_phase(9, 9, 2, false, false));
    // In play (!holding && phases_done): only 0..2 stay, 2+ retire.
    assert!(!leaves_for_phase(0, 9, 2, false, true));
    assert!(!leaves_for_phase(1, 9, 2, false, true));
    assert!(leaves_for_phase(2, 9, 2, false, true));
    assert!(leaves_for_phase(8, 9, 2, false, true));
}

#[test]
fn in_play_cap_applies_even_with_an_explicit_startup_override() {
    // Bundled launchers set LARP_PRELOAD_THREADS=high; the in-play count
    // must be capped independently of that startup override.
    assert_eq!(in_play_workers_for(12), 2);
    assert_eq!(in_play_workers_for(24), 2);
    assert_eq!(in_play_workers_for(1), 1);
}

#[test]
fn sleeping_excess_workers_retire_on_phase_done_with_no_subsequent_work() {
    use std::collections::VecDeque;
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    let queue = Arc::new(Mutex::new(VecDeque::<u32>::new()));
    let available = Arc::new(Condvar::new());
    let phases_done = Arc::new(AtomicBool::new(false));
    let stop_all = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Barrier::new(7)); // 6 workers + main
    let retired = Arc::new(Mutex::new(Vec::<usize>::new()));

    let mut handles = Vec::new();
    for idx in 0..6usize {
        let q = Arc::clone(&queue);
        let cv = Arc::clone(&available);
        let pd = Arc::clone(&phases_done);
        let sa = Arc::clone(&stop_all);
        let bar = Arc::clone(&entered);
        let ret = Arc::clone(&retired);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            let claimed = wait_or_retire(
                &q,
                &cv,
                || {
                    sa.load(Ordering::Acquire)
                        || leaves_for_phase(idx, 6, 2, false, pd.load(Ordering::Acquire))
                },
                |items| items.pop_front(),
            );
            assert_eq!(
                claimed, None,
                "no work was queued; worker {idx} must not claim anything"
            );
            if idx >= 2 {
                ret.lock().unwrap().push(idx);
            }
        }));
    }

    // Wait until all 6 workers have reached wait_or_retire and parked on the empty queue.
    entered.wait();
    std::thread::sleep(Duration::from_millis(30));

    // Publish phase transition with NO subsequent work queued.
    publish_phase_flag(&queue, &available, &phases_done, true);

    // Excess workers 2..6 must wake and retire promptly without any work arriving.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let n = retired.lock().unwrap().len();
        if n == 4 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "expected 4 excess workers to retire, only {n} exited"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    // Cleanly stop the 2 remaining eligible workers (0, 1) and join all threads.
    publish_phase_flag(&queue, &available, &stop_all, true);
    for h in handles {
        h.join().unwrap();
    }
    let mut r = retired.lock().unwrap().clone();
    r.sort_unstable();
    assert_eq!(r, vec![2, 3, 4, 5]);
}

#[test]
fn hold_release_retires_hold_only_workers_so_notify_one_never_strands_work() {
    use std::collections::VecDeque;
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    let queue = Arc::new(Mutex::new(VecDeque::<u32>::new()));
    let available = Arc::new(Condvar::new());
    let holding = Arc::new(AtomicBool::new(true));
    let stop_all = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Barrier::new(7)); // 6 workers (steady=3, while_held=6) + main
    let retired = Arc::new(Mutex::new(Vec::<usize>::new()));
    let claimed = Arc::new(Mutex::new(Vec::<(usize, u32)>::new()));

    let mut handles = Vec::new();
    for idx in 0..6usize {
        let q = Arc::clone(&queue);
        let cv = Arc::clone(&available);
        let h = Arc::clone(&holding);
        let sa = Arc::clone(&stop_all);
        let bar = Arc::clone(&entered);
        let ret = Arc::clone(&retired);
        let log = Arc::clone(&claimed);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            while let Some(item) = wait_or_retire(
                &q,
                &cv,
                || {
                    sa.load(Ordering::Acquire)
                        || leaves_for_phase(idx, 3, 2, h.load(Ordering::Acquire), false)
                },
                |items| items.pop_front(),
            ) {
                log.lock().unwrap().push((idx, item));
            }
            if idx >= 3 {
                ret.lock().unwrap().push(idx);
            }
        }));
    }

    entered.wait();
    std::thread::sleep(Duration::from_millis(30));

    // Release menu hold under the queue mutex and broadcast to all sleepers.
    publish_phase_flag(&queue, &available, &holding, false);

    // All 3 hold-only workers (3..6) must exit promptly.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if retired.lock().unwrap().len() == 3 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "hold-only workers did not retire on hold release"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    // Now enqueue a single item with notify_one(): an eligible steady worker (0..3)
    // must claim it immediately without getting stranded by a retiring hold-only worker.
    {
        let mut q = queue.lock().unwrap();
        q.push_back(42);
        available.notify_one();
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if claimed.lock().unwrap().len() == 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "single notify_one() item was stranded after hold release"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    publish_phase_flag(&queue, &available, &stop_all, true);
    for h in handles {
        h.join().unwrap();
    }
    let log = claimed.lock().unwrap();
    assert_eq!(log.len(), 1);
    assert!(log[0].0 < 3 && log[0].1 == 42);
}

#[test]
fn post_transition_burst_is_claimed_only_by_in_play_workers() {
    use std::collections::VecDeque;
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    let queue = Arc::new(Mutex::new(VecDeque::<u32>::new()));
    let available = Arc::new(Condvar::new());
    let phases_done = Arc::new(AtomicBool::new(false));
    let stop_all = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Barrier::new(7)); // 6 workers + main
    let claimed_by = Arc::new(Mutex::new(Vec::<(usize, u32)>::new()));

    let mut handles = Vec::new();
    for idx in 0..6usize {
        let q = Arc::clone(&queue);
        let cv = Arc::clone(&available);
        let pd = Arc::clone(&phases_done);
        let sa = Arc::clone(&stop_all);
        let bar = Arc::clone(&entered);
        let log = Arc::clone(&claimed_by);
        handles.push(std::thread::spawn(move || {
            bar.wait();
            while let Some(item) = wait_or_retire(
                &q,
                &cv,
                || {
                    sa.load(Ordering::Acquire)
                        || leaves_for_phase(idx, 6, 2, false, pd.load(Ordering::Acquire))
                },
                |items| items.pop_front(),
            ) {
                log.lock().unwrap().push((idx, item));
            }
        }));
    }

    // Park all 6 workers on the empty queue before the phase transition.
    entered.wait();
    std::thread::sleep(Duration::from_millis(30));

    // Transition to in-play and immediately enqueue a burst of 8 non-zero items.
    {
        let mut q = queue.lock().unwrap();
        phases_done.store(true, Ordering::Release);
        for item in 1..=8u32 {
            q.push_back(item);
        }
        available.notify_all();
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if claimed_by.lock().unwrap().len() == 8 {
            break;
        }
        assert!(Instant::now() < deadline, "burst was not drained in time");
        std::thread::sleep(Duration::from_millis(5));
    }

    publish_phase_flag(&queue, &available, &stop_all, true);
    for h in handles {
        h.join().unwrap();
    }

    let log = claimed_by.lock().unwrap();
    assert_eq!(log.len(), 8);
    for &(worker, item) in log.iter() {
        assert!(
            worker < 2,
            "retired worker {worker} must not claim post-transition item {item}"
        );
    }
    let mut items: Vec<u32> = log.iter().map(|&(_, item)| item).collect();
    items.sort_unstable();
    assert_eq!(items, (1..=8).collect::<Vec<_>>());
}

#[test]
fn a_preload_run_leaves_when_the_writer_has_none_queued_or_at_its_limit() {
    let s = Duration::from_secs;
    assert!(!flushed(5, s(0), s(120)));
    assert!(!flushed(5, s(119), s(120)));
    assert!(flushed(5, s(120), s(120)));
    // Not in its first second: the last blobs may not be queued yet.
    assert!(!flushed(0, Duration::from_millis(500), s(120)));
    assert!(flushed(0, s(1), s(120)));
    assert!(flushed(0, s(0), s(0)));
}

#[test]
fn a_wait_is_said_only_when_long_and_in_play() {
    assert!(long_in_play(LONG_WAIT, false));
    assert!(long_in_play(Duration::from_secs(5), false));
    assert!(!long_in_play(LONG_WAIT - Duration::from_millis(1), false));
    assert!(!long_in_play(Duration::from_secs(5), true));
}

#[test]
fn workers_are_raised_only_while_the_title_is_held_and_only_if_asked() {
    assert!(raised_now(true, true));
    assert!(!raised_now(false, true));
    assert!(!raised_now(true, false));
    assert!(!raised_now(false, false));
}

#[test]
fn guarded_pipeline_completions_sample_even_with_interleaved_demand_and_honor_a_pause() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let builds = AtomicU64::new(0);
    let low = AtomicBool::new(false);
    // Guarded builds take the odd slots, ordinary draws all even slots.
    // The last guarded completion samples low headroom before retaining its PSO.
    for i in 1..=super::residency::DRAWN_COMMIT_CHECK_STRIDE {
        let keep = super::residency::retain_built_graphics(true, &builds, &low, || {
            low.store(true, Ordering::Relaxed)
        });
        assert_eq!(keep, i < super::residency::DRAWN_COMMIT_CHECK_STRIDE);
        assert!(!super::residency::retain_built_graphics(
            false,
            &builds,
            &low,
            || { panic!("ordinary draw sampled") }
        ));
    }
    assert_eq!(
        builds.load(Ordering::Relaxed),
        super::residency::DRAWN_COMMIT_CHECK_STRIDE
    );

    // A second speculative build already in flight sees the pause at completion.
    let keep =
        super::residency::retain_built_graphics(true, &builds, &low, || panic!("already paused"));
    let unasked = pending("pixel", "background");
    assert!(unasked.release_if_unasked(keep));
    let demanded = pending("pixel", "a draw asked during the build");
    demanded.asked.store(1, Ordering::Relaxed);
    assert!(!demanded.release_if_unasked(keep));
}

#[test]
fn drawn_pipeline_residency_defaults_on_with_opt_out_and_commit_guard() {
    assert!(parse_keep_drawn_pipelines(None));
    assert!(parse_keep_drawn_pipelines(Some("")));
    assert!(parse_keep_drawn_pipelines(Some("1")));
    assert!(parse_keep_drawn_pipelines(Some("on")));
    assert!(!parse_keep_drawn_pipelines(Some("0")));
    assert!(!parse_keep_drawn_pipelines(Some("off")));
    assert!(!parse_keep_drawn_pipelines(Some("FALSE")));
    assert!(!parse_keep_drawn_pipelines(Some(" no ")));

    assert!(drawn_commit_headroom_low(
        DRAWN_LOW_COMMIT_HEADROOM_BYTES - 1
    ));
    assert!(!drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES));
    assert!(!drawn_commit_headroom_low(16 << 30));
}

#[test]
fn headroom_counts_what_the_page_file_can_still_grow() {
    const GIB: u64 = 1 << 30;
    // #2446: 32 GB RAM, page file 8 GB now of 24 GB at most, 37.4 of 40.1 GB committed.
    let pf = PageFile {
        size: 8 * GIB,
        most: 24 * GIB,
        volume_free: 500 * GIB,
    };
    let growable = growth_of(&[(pf, 'C')]);
    assert_eq!(growable, 16 * GIB);
    let commit = SystemCommit {
        used: 37_387 << 20,
        limit: 40_084 << 20,
        ceiling: (40_084 << 20) + growable,
    };
    assert!(commit.headroom() > 18 * GIB);
    assert!(!drawn_commit_headroom_low(commit.headroom()));
    assert_eq!(commit.growable(), 16 * GIB);

    // A fixed page file (maximum = size) adds nothing; a full volume caps the growth.
    assert_eq!(
        growth_of(&[(
            PageFile {
                most: 8 * GIB,
                ..pf
            },
            'C'
        )]),
        0
    );
    assert_eq!(
        growth_of(&[(
            PageFile {
                volume_free: 3 * GIB,
                ..pf
            },
            'C'
        )]),
        3 * GIB
    );
    // Two files on one volume share its free space; another volume adds its own.
    let d = PageFile {
        size: GIB,
        most: 5 * GIB,
        volume_free: 2 * GIB,
    };
    assert_eq!(
        growth_of(&[
            (
                PageFile {
                    volume_free: 10 * GIB,
                    ..pf
                },
                'C'
            ),
            (d, 'C')
        ]),
        10 * GIB
    );
    assert_eq!(growth_of(&[(pf, 'C'), (d, 'D')]), 18 * GIB);
    // Nothing read: nothing added.
    assert_eq!(growth_of(&[]), 0);
}

#[test]
fn page_file_names_give_their_drive() {
    assert_eq!(page_file_volume("\\??\\C:\\pagefile.sys"), Some('C'));
    assert_eq!(page_file_volume("d:\\pagefile.sys"), Some('D'));
    assert_eq!(
        page_file_volume("\\Device\\HarddiskVolume3\\pagefile.sys"),
        None
    );
    assert_eq!(page_file_volume(""), None);
}

#[test]
fn a_page_file_grown_after_the_reading_is_not_counted_twice() {
    const GIB: u64 = 1 << 30;
    // Read: limit 40 GiB, the page file can grow 16 GiB more.
    let ceiling = 40 * GIB + 16 * GIB;
    // Windows then grows the file by 4 GiB: a fresh limit of 44 GiB,
    // 50 GiB in use. The kept ceiling still holds: 6 GiB left, not 10.
    let grown = SystemCommit {
        used: 50 * GIB,
        limit: 44 * GIB,
        ceiling,
    };
    assert_eq!(grown.headroom(), 6 * GIB);
    assert_eq!(grown.growable(), 12 * GIB);
    // A limit past the kept ceiling (a page file made larger since)
    // counts as it is.
    let raised = SystemCommit {
        used: 50 * GIB,
        limit: 60 * GIB,
        ceiling,
    };
    assert_eq!(raised.headroom(), 10 * GIB);
    assert_eq!(raised.growable(), 0);
}

#[test]
fn the_page_file_list_is_walked_only_over_whole_entries() {
    // Entries of 48 bytes; `next` gives each entry's offset to the next.
    let chain = |nexts: &'static [(usize, u32)]| {
        move |at: usize| nexts.iter().find(|n| n.0 == at).map_or(0, |n| n.1)
    };
    // Nothing written.
    assert_eq!(entry_offsets(0, 48, chain(&[])), Vec::<usize>::new());
    // Less than one entry.
    assert_eq!(entry_offsets(40, 48, chain(&[])), Vec::<usize>::new());
    // One entry, the last.
    assert_eq!(entry_offsets(48, 48, chain(&[(0, 0)])), vec![0]);
    // Three chained.
    assert_eq!(
        entry_offsets(160, 48, chain(&[(0, 56), (56, 56), (112, 0)])),
        vec![0, 56, 112]
    );
    // The second entry is cut off by the end of what was written.
    assert_eq!(entry_offsets(80, 48, chain(&[(0, 56)])), vec![0]);
    // An offset that does not move past its entry (a loop, an overlap).
    assert_eq!(entry_offsets(200, 48, chain(&[(0, 8)])), vec![0]);
    // An offset far past the end.
    assert_eq!(entry_offsets(100, 48, chain(&[(0, u32::MAX)])), vec![0]);
}

#[test]
fn the_commit_pause_ends_once_headroom_is_back_above_the_band() {
    const GIB: u64 = 1 << 30;
    // Running: pauses below 4 GiB only.
    assert!(!drawn_commit_paused(false, 5 * GIB));
    assert!(!drawn_commit_paused(false, 4 * GIB));
    assert!(drawn_commit_paused(false, 4 * GIB - 1));
    // Paused: stays paused inside the band, resumes from 6 GiB.
    assert!(drawn_commit_paused(true, 2 * GIB));
    assert!(drawn_commit_paused(true, 5 * GIB));
    assert!(drawn_commit_paused(true, 6 * GIB - 1));
    assert!(!drawn_commit_paused(true, 6 * GIB));
    assert!(!drawn_commit_paused(true, 16 * GIB));

    // #2446's run: one sample at 2.6 GiB, then the page file grows.
    let mut paused = false;
    let mut seen = Vec::new();
    for headroom_mib in [9000u64, 2696, 3500, 5000, 7000, 7500, 4500, 3000] {
        paused = drawn_commit_paused(paused, headroom_mib << 20);
        seen.push(paused);
    }
    assert_eq!(seen, [false, true, true, true, false, false, false, true]);
}

#[test]
fn shared_evicts_only_completed_unheld_pipelines() {
    let mut map: HashMap<String, Arc<Pending>> = HashMap::new();
    let done = Arc::new(Pending::new(Vec::new(), None));
    done.finish_with(None);
    let held = Arc::new(Pending::new(Vec::new(), None));
    held.finish_with(None);
    let held_clone = Arc::clone(&held);
    // Never made: in flight (or queued), held by its worker's clone too.
    let making = Arc::new(Pending::new(Vec::new(), None));
    map.insert("done".into(), done);
    map.insert("held".into(), held);
    map.insert("making".into(), making);

    assert_eq!(evict_completed(&mut map).len(), 1);
    assert!(!map.contains_key("done"), "completed and unheld goes");
    assert!(map.contains_key("held"), "held elsewhere stays");
    assert!(map.contains_key("making"), "not made yet stays");

    drop(held_clone);
    assert_eq!(evict_completed(&mut map).len(), 1);
    assert!(!map.contains_key("held"));
    assert!(map.contains_key("making"));
}

#[test]
fn shared_eviction_is_bounded_and_never_takes_compute() {
    let mut map: HashMap<String, Arc<Pending>> = HashMap::new();
    for i in 0..600 {
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.finish_with(None);
        map.insert(format!("done-{i}"), p);
    }
    assert_eq!(evict_completed(&mut map).len(), SHARED_EVICT_BATCH);
    assert_eq!(map.len(), 88);
    assert_eq!(evict_completed(&mut map).len(), 88);
    assert!(map.is_empty());
    assert_eq!(evict_completed(&mut map).len(), 0);

    let compute = pending_with_size("compute", "evict-compute", 4096);
    compute.finish_with(None);
    map.insert("compute".into(), compute);
    assert_eq!(
        evict_completed(&mut map).len(),
        0,
        "compute is never let go here"
    );
    assert!(map.contains_key("compute"));
}

#[test]
fn evict_sort_key_puts_never_asked_first_and_saturates() {
    assert_eq!(super::pending::evict_sort_key(u64::MAX), 0);
    assert_eq!(super::pending::evict_sort_key(0), 1);
    assert_eq!(super::pending::evict_sort_key(41), 42);
    assert_eq!(super::pending::evict_sort_key(u64::MAX - 1), u64::MAX);
    // `bare` starts every pending never-asked on both clocks.
    let p = Pending::new(Vec::new(), None);
    assert_eq!(p.asked.load(Ordering::Relaxed), u64::MAX);
    assert_eq!(p.last_asked.load(Ordering::Relaxed), u64::MAX);
}

#[test]
fn quad_mask_variants_skip_wait_budget_while_normal_pipelines_reapply_each_frame() {
    let b = Some(Duration::from_millis(8));
    // With LARP_QUAD_VARIANT_WAIT=1, an unset budget keeps the default path.
    for lasting in [false, true] {
        for is_quad in [false, true] {
            assert_eq!(
                budgeted_wait(lasting, is_quad, None, true),
                BudgetedWait::DefaultPath
            );
        }
    }
    // Lasting pipelines keep the default wait path.
    assert_eq!(
        budgeted_wait(true, false, b, true),
        BudgetedWait::DefaultPath
    );
    assert_eq!(
        budgeted_wait(true, true, b, true),
        BudgetedWait::DefaultPath
    );
    // With LARP_QUAD_VARIANT_WAIT=1 a quad variant waits within the
    // budget like any pipeline (a budget used to skip it anyway,
    // silently undoing the opt-in).
    assert_eq!(
        budgeted_wait(false, true, b, true),
        BudgetedWait::Wait(Duration::from_millis(8))
    );
    // Normal non-lasting pipelines get a fresh per-frame budget.
    assert_eq!(
        budgeted_wait(false, false, b, true),
        BudgetedWait::Wait(Duration::from_millis(8))
    );
}

#[test]
fn synthetic_ab_caps_repeated_pso_wait_after_a_dropped_draw() {
    fn synthetic_wait(decision: &BudgetedWait, worker_ready_after: Duration) -> Duration {
        match decision {
            BudgetedWait::Wait(d) => (*d).min(worker_ready_after),
            BudgetedWait::DefaultPath => worker_ready_after,
            BudgetedWait::SkipQuadVariant => Duration::ZERO,
        }
    }

    let budget = Some(Duration::from_millis(8));
    let legacy = BudgetedWait::DefaultPath;
    let current = budgeted_wait(false, false, budget, true);

    // Reproduce the issue's two worker-completion times. The old
    // dropped-once path waits for the full compile; the fixed path is
    // bounded by the configured per-frame budget.
    for worker_ready_after in [Duration::from_millis(759), Duration::from_millis(539)] {
        assert_eq!(
            synthetic_wait(&legacy, worker_ready_after),
            worker_ready_after
        );
        assert_eq!(
            synthetic_wait(&current, worker_ready_after),
            Duration::from_millis(8)
        );
    }
}

#[test]
fn quad_mask_variants_stay_resident_only_while_commit_headroom_holds() {
    assert!(keeps_quad_variant(true, false));
    // Low Windows commit headroom pauses their retention, as the drawn pipelines'.
    assert!(!keeps_quad_variant(true, true));
    assert!(!keeps_quad_variant(false, false));
    assert!(!keeps_quad_variant(false, true));
}

#[test]
fn quad_mask_variants_are_not_waited_for_by_default() {
    let b = Some(Duration::from_millis(8));
    for budget in [None, b] {
        assert_eq!(
            budgeted_wait(false, true, budget, false),
            BudgetedWait::SkipQuadVariant
        );
        // A lasting variant (a bake target) keeps the default wait.
        assert_eq!(
            budgeted_wait(true, true, budget, false),
            BudgetedWait::DefaultPath
        );
    }
    // Other pipelines are unchanged by it.
    assert_eq!(
        budgeted_wait(false, false, None, false),
        BudgetedWait::DefaultPath
    );
    assert_eq!(
        budgeted_wait(true, false, None, false),
        BudgetedWait::DefaultPath
    );
    assert_eq!(
        budgeted_wait(false, false, b, false),
        BudgetedWait::Wait(Duration::from_millis(8))
    );
}

#[test]
fn blocked_time_counts_the_whole_wait_past_the_frame_budget() {
    // A title thread making a pipeline itself does not stop at `left`:
    // the counter keeps the compile past the budget, which the clamped
    // value used for the give-back would drop.
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let before = BLOCKED_US.load(Ordering::Relaxed);
    run_with_frame_budget(&SPENT, Duration::from_millis(2), 42, |left| {
        assert!(left <= Duration::from_millis(2));
        std::thread::sleep(Duration::from_millis(20));
    });
    let added = BLOCKED_US.load(Ordering::Relaxed).saturating_sub(before);
    assert!(added >= 10_000, "only {added} us of a >=20 ms wait counted");
}

#[test]
fn boost_targets_only_a_worker_making_a_pipeline_not_yet_made() {
    // No worker (queued, or a title thread makes it).
    assert_eq!(boost_target(0, false), None);
    assert_eq!(boost_target(1, false), Some(0));
    assert_eq!(boost_target(BOOSTABLE as u32, false), Some(BOOSTABLE - 1));
    // Made already: nothing to wait for.
    assert_eq!(boost_target(3, true), None);
    // Past the handles kept: left at its own priority.
    assert_eq!(boost_target(BOOSTABLE as u32 + 1, false), None);
    assert_eq!(boost_target(u32::MAX, false), None);
}

/// One worker's lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]).
fn priority_slot() -> (Mutex<()>, AtomicU8) {
    (Mutex::new(()), AtomicU8::new(BOOST_NONE))
}

/// Runs `f` on another thread while `lock` is held here: what it
/// returned, or `None` if it waited for the lock (5 s).
fn without_lock<T: Send>(lock: &Mutex<()>, f: impl FnOnce() -> T + Send) -> Option<T> {
    let held = lock.lock().unwrap();
    std::thread::scope(|s| {
        let (sent, got) = std::sync::mpsc::channel();
        s.spawn(move || {
            let _ = sent.send(f());
        });
        let got = got.recv_timeout(Duration::from_secs(5)).ok();
        drop(held);
        got
    })
}

#[test]
fn boost_is_raised_once_and_only_the_worker_sets_itself_back() {
    let (lock, mark) = priority_slot();
    // Not raised, and at the priority it knows: the worker keeps it,
    // without taking its lock.
    assert_eq!(
        without_lock(&lock, || after_made(&lock, &mark, Some(false))),
        Some(Some(false))
    );
    let kept = without_lock(&lock, || {
        set_own_priority(&lock, &mark, Some(false), false, |_| panic!("kept"))
    });
    assert_eq!(kept, Some(Some(false)));
    // The first waiter raises it; later ones find it marked, and leave
    // it without taking the lock.
    let mut raises = 0;
    assert!(raise_marked(
        &lock,
        &mark,
        || true,
        || {
            raises += 1;
            true
        }
    ));
    assert_eq!(raises, 1);
    let later = without_lock(&lock, || {
        raise_marked(&lock, &mark, || true, || panic!("raised already"))
    });
    assert_eq!(later, Some(false));
    // Raised: the worker does not set itself back over it...
    assert_eq!(
        set_own_priority(&lock, &mark, None, false, |_| panic!("raised by a waiter")),
        None
    );
    // ...until done with the pipeline: forgotten, so set again before
    // the next, and only once.
    assert_eq!(after_made(&lock, &mark, Some(false)), None);
    assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
    assert_eq!(after_made(&lock, &mark, Some(false)), Some(false));
    let mut set = Vec::new();
    assert_eq!(
        set_own_priority(&lock, &mark, None, false, |normal| set.push(normal)),
        Some(false)
    );
    assert_eq!(set, [false]);
    // A raise that fails (the thread is gone) leaves it unmarked.
    assert!(!raise_marked(&lock, &mark, || true, || false));
    assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
}

/// Each place the worker's finishing can fall around a waiter's raise:
/// the raise is made at most once (`raise` is `FnOnce`), never retried,
/// and never left on a worker that no longer knows it is raised.
#[test]
fn a_raise_never_retries_or_outlasts_the_pipeline_it_was_for() {
    let id = worker_id(0);
    let still = |maker: &AtomicU32| boost_target(maker.load(Ordering::SeqCst), false) == Some(0);

    // Finished before the waiter took the lock: no raise, no mark.
    let (lock, mark) = priority_slot();
    let maker = AtomicU32::new(id);
    drop(Making::new(&maker, id));
    assert!(!raise_marked(
        &lock,
        &mark,
        || still(&maker),
        || panic!("no raise for a pipeline given up")
    ));
    assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

    // Finished between the waiter's mark and its look: the worker sees
    // the mark and waits for the lock; the look sees the pipeline given
    // up, so no raise, and the mark is taken back before the worker
    // gets the lock. The worker keeps the priority it knows.
    let (lock, mark) = priority_slot();
    let maker = AtomicU32::new(id);
    let (did, after) = std::thread::scope(|s| {
        let mut worker = None;
        let did = raise_marked(
            &lock,
            &mark,
            || {
                assert_eq!(
                    mark.load(Ordering::SeqCst),
                    BOOST_CHECKING,
                    "checking before the look"
                );
                assert!(lock.try_lock().is_err(), "looked at under the lock");
                drop(Making::new(&maker, id));
                worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                still(&maker)
            },
            || panic!("no raise for a pipeline given up"),
        );
        (did, worker.unwrap().join().unwrap())
    });
    assert_eq!((did, after), (false, Some(false)));
    assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

    // Finished during the raise: the worker waits for the lock, then
    // clears the mark and forgets its priority, so it sets itself back
    // before its next pipeline. Raised once.
    let (lock, mark) = priority_slot();
    let maker = AtomicU32::new(id);
    let mut raises = 0;
    let (did, after) = std::thread::scope(|s| {
        let mut worker = None;
        let did = raise_marked(
            &lock,
            &mark,
            || still(&maker),
            || {
                raises += 1;
                drop(Making::new(&maker, id));
                worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                true
            },
        );
        (did, worker.unwrap().join().unwrap())
    });
    assert_eq!((did, after, raises), (true, None, 1));
    assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

    // The worker setting itself below normal for a pipeline while a
    // waiter raises it for that pipeline: whichever takes the lock
    // first, it ends raised and marked.
    for worker_first in [true, false] {
        let (lock, mark) = priority_slot();
        let normal = AtomicBool::new(true);
        let set = |n: bool| normal.store(n, Ordering::SeqCst);
        let raise = || {
            normal.store(true, Ordering::SeqCst);
            true
        };
        let raised = if worker_first {
            let raised = set_own_priority(&lock, &mark, None, false, set);
            assert!(raise_marked(&lock, &mark, || true, raise));
            raised
        } else {
            assert!(raise_marked(&lock, &mark, || true, raise));
            set_own_priority(&lock, &mark, None, false, set)
        };
        assert!(
            normal.load(Ordering::SeqCst) && mark.load(Ordering::SeqCst) == BOOST_RAISED,
            "worker_first={worker_first}"
        );
        // Set back after that pipeline.
        assert_eq!(after_made(&lock, &mark, raised), None);
        assert_eq!(
            set_own_priority(&lock, &mark, None, false, set),
            Some(false)
        );
        assert!(!normal.load(Ordering::SeqCst));
    }
}

/// A stale waiter provisionally checking a finished pipeline must not make
/// a concurrent live waiter (or `boost_on_pop`) skip raising the worker for
/// its new pipeline on the lock-free fast path.
#[test]
fn a_stale_waiter_checking_does_not_skip_a_live_waiter() {
    let (lock, mark) = priority_slot();
    let raises = AtomicU64::new(0);
    let (in_check_tx, in_check_rx) = std::sync::mpsc::channel();
    let (live_entered_tx, live_entered_rx) = std::sync::mpsc::channel();
    let (live_done_tx, live_done_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (stale_did, live_did) = std::thread::scope(|s| {
        let (lock, mark, raises) = (&lock, &mark, &raises);
        let stale = s.spawn(move || {
            raise_marked(
                lock,
                mark,
                || {
                    in_check_tx.send(()).unwrap();
                    let _ = release_rx.recv_timeout(Duration::from_secs(5));
                    false
                },
                || panic!("stale waiter must not raise"),
            )
        });
        in_check_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING);
        let live = s.spawn(move || {
            live_entered_tx.send(()).unwrap();
            let did = raise_marked(
                lock,
                mark,
                || true,
                || {
                    raises.fetch_add(1, Ordering::SeqCst);
                    true
                },
            );
            let _ = live_done_tx.send(did);
            did
        });
        live_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        // While `stale` holds `lock` with `mark == BOOST_CHECKING`, `live` must wait on
        // `lock` rather than returning `false` on the lock-free fast path.
        assert_eq!(
            live_done_rx.recv_timeout(Duration::from_millis(30)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout),
            "live waiter returned early while stale waiter held BOOST_CHECKING"
        );
        release_tx.send(()).unwrap();
        let live_did = live_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(live.join().unwrap(), live_did);
        (stale.join().unwrap(), live_did)
    });
    assert!(!stale_did);
    assert!(
        live_did,
        "live waiter must raise once stale waiter rolls back"
    );
    assert_eq!(raises.load(Ordering::SeqCst), 1);
}

/// A worker making pipelines one after another against a waiter that
/// raises it all the time: while it makes one, it is marked or at the
/// priority it knows (a raise it does not know of would be kept for
/// good); and once nothing raises it, it is back below normal.
#[test]
fn raises_and_set_backs_on_one_worker_never_leave_it_raised() {
    let (lock, mark) = priority_slot();
    let maker = AtomicU32::new(0);
    let normal = AtomicBool::new(false);
    let stop = AtomicBool::new(false);
    let raises = AtomicU64::new(0);
    let started = std::sync::Barrier::new(2);
    let id = worker_id(0);
    let raised = std::thread::scope(|s| {
        let waiter = s.spawn(|| {
            started.wait();
            while !stop.load(Ordering::SeqCst) {
                let target = || boost_target(maker.load(Ordering::SeqCst), false);
                if target() == Some(0)
                    && raise_marked(
                        &lock,
                        &mark,
                        || target() == Some(0),
                        || {
                            normal.store(true, Ordering::SeqCst);
                            true
                        },
                    )
                {
                    raises.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        started.wait();
        let mut raised = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut iter = 0u32;
        while iter < 20_000 || (raises.load(Ordering::Relaxed) == 0 && Instant::now() < deadline) {
            maker.store(id, Ordering::Release);
            raised = set_own_priority(&lock, &mark, raised, false, |n| {
                normal.store(n, Ordering::SeqCst)
            });
            {
                let _making = Making::new(&maker, id);
                if iter >= 20_000 && raises.load(Ordering::Relaxed) == 0 {
                    std::thread::yield_now();
                }
                let _held = lock.lock().unwrap();
                assert!(
                    mark.load(Ordering::SeqCst) == BOOST_RAISED
                        || raised == Some(normal.load(Ordering::SeqCst)),
                    "raised without the worker knowing it"
                );
            }
            raised = after_made(&lock, &mark, raised);
            iter += 1;
        }
        stop.store(true, Ordering::SeqCst);
        waiter.join().unwrap();
        assert!(
            raises.load(Ordering::Relaxed) > 0,
            "the waiter raised it at least once"
        );
        raised
    });
    assert_eq!(
        mark.load(Ordering::SeqCst),
        BOOST_NONE,
        "no mark outlasts the last pipeline"
    );
    set_own_priority(&lock, &mark, raised, false, |n| {
        normal.store(n, Ordering::SeqCst)
    });
    assert!(!normal.load(Ordering::SeqCst), "back below normal");
}

/// A waiter that looked at the maker of the pipeline it waits for, but
/// takes the worker's lock only after that worker finished it or gave
/// it up to another: it leaves the worker as it is.
#[test]
fn a_waiter_leaves_a_worker_that_finished_or_gave_up_its_pipeline() {
    let locks = [const { Mutex::new(()) }; 4];
    let marks = [const { AtomicU8::new(BOOST_NONE) }; 4];
    for switched in [false, true] {
        let p = pending("pixel", "awaited");
        p.maker.store(worker_id(2), Ordering::Release);
        let raised = Mutex::new(Vec::new());
        let did = std::thread::scope(|s| {
            let held = locks[2].lock().unwrap();
            let waiter = s.spawn(|| {
                boost_maker_in(&p, &locks, &marks, |i| {
                    raised.lock().unwrap().push(i);
                    true
                })
            });
            // Time for the waiter to look and wait for the lock; one that
            // looks later finds the same and leaves worker 2 as well.
            std::thread::sleep(Duration::from_millis(20));
            if switched {
                // Released unasked, asked for and taken by worker 3
                // before worker 2's guard drops.
                let _making = Making::new(&p.maker, worker_id(2));
                p.maker.store(worker_id(3), Ordering::Release);
            } else {
                p.finish_with(None);
                drop(Making::new(&p.maker, worker_id(2)));
            }
            drop(held);
            waiter.join().unwrap()
        });
        let raised = raised.into_inner().unwrap();
        assert_eq!(
            marks[2].load(Ordering::SeqCst),
            BOOST_NONE,
            "switched={switched}: worker 2 not raised"
        );
        // A waiter that looked after the switch raises worker 3, which makes `p` now.
        assert!(
            raised.iter().all(|&i| switched && i == 3),
            "switched={switched}: {raised:?}"
        );
        assert_eq!(did, !raised.is_empty());
        assert_eq!(
            p.maker.load(Ordering::Acquire),
            if switched { worker_id(3) } else { 0 }
        );
        marks
            .iter()
            .for_each(|m| m.store(BOOST_NONE, Ordering::SeqCst));
    }
    // Made before the first look: nothing to raise.
    let p = pending("pixel", "made");
    p.maker.store(worker_id(1), Ordering::Release);
    p.finish_with(None);
    assert!(!boost_maker_in(&p, &locks, &marks, |_| panic!(
        "made already"
    )));
    // Past the slots: never raised.
    let past = pending("pixel", "past the slots");
    past.maker.store(worker_id(9), Ordering::Release);
    assert!(!boost_maker_in(&past, &locks, &marks, |_| panic!(
        "no slot, no raise"
    )));
}

/// A pipeline a draw asked for while it was still queued: a thread that
/// waited for it from then (`wait_budgeted`, [`until_made`]) found no
/// maker to raise, and might not wake again before it is made. The
/// worker that takes it raises itself, once; the waiter then leaves it.
#[test]
fn a_worker_raises_itself_for_a_pipeline_asked_for_before_it_took_it() {
    let locks = [const { Mutex::new(()) }; 4];
    let boosted = [const { AtomicU8::new(BOOST_NONE) }; 4];
    let mut queue = Queue::new();
    let [asked, unasked] = [pending("pixel", "asked"), pending("vertex", "unasked")];
    // As `ready` does: the ask is marked, then the pipeline queued.
    asked.asked.store(7, Ordering::Relaxed);
    assert_eq!(
        queue.push_classified(&unasked, QUEUED, unasked.is_resident_candidate()),
        Some(true)
    );
    assert_eq!(
        queue.push_classified(&asked, REQUESTED, asked.is_resident_candidate()),
        Some(true)
    );
    // A waiter now finds no maker.
    assert_eq!(
        boost_target(asked.maker.load(Ordering::Acquire), false),
        None
    );

    let first = queue
        .pop_with_cap(
            2,
            heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
        )
        .map(|j| j.pending)
        .unwrap();
    assert!(Arc::ptr_eq(&first, &asked));
    let mut raises = 0;
    assert!(
        boost_on_pop(&locks[2], &boosted[2], &first, || {
            raises += 1;
            true
        }),
        "raised at the pop"
    );
    assert_eq!(raises, 1);
    assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_RAISED);
    // The waiter's next look finds it raised already, and leaves it.
    assert_eq!(
        boost_target(first.maker.load(Ordering::Acquire), false),
        Some(2)
    );
    assert!(!boost_maker_in(&first, &locks, &boosted, |_| panic!(
        "raised already"
    )));
    // Set back after it, as after a waiter's raise.
    assert_eq!(after_made(&locks[2], &boosted[2], Some(false)), None);
    assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_NONE);

    // One nothing asked for keeps the worker where it is.
    let second = queue
        .pop_with_cap(
            1,
            heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
        )
        .map(|j| j.pending)
        .unwrap();
    assert!(Arc::ptr_eq(&second, &unasked));
    assert!(!boost_on_pop(&locks[1], &boosted[1], &second, || panic!(
        "not asked for"
    )));
    assert_eq!(boosted[1].load(Ordering::SeqCst), BOOST_NONE);
}

/// The warm manifest passes a pipeline over for its blob (`warming`
/// decided while nothing had asked for it); a draw that asks before it is
/// released makes the release refuse, and the pipeline is made, not left
/// unmade for the draw waiting for it.
#[test]
fn a_pipeline_the_manifest_passes_over_is_made_if_a_draw_asks_meanwhile() {
    let p = pending("pixel", "warm");
    let warming = p.needs_blob_only(false);
    assert!(warming);
    let skip = super::super::manifest::warm_decision(
        super::super::manifest::Mode::On,
        warming,
        true,
        true,
    ) == super::super::manifest::Warm::Skip;
    assert!(skip);
    // A draw asks after the decision ([`ready`]).
    p.asked.store(3, Ordering::Relaxed);
    let made = warm_or_make(
        skip,
        || panic!("passed over undescribed"),
        || p.release_if_unasked(false),
        || Some("host pipeline"),
    );
    assert_eq!(made, Some(Some("host pipeline")));
    assert!(!p.warmed.load(Ordering::Relaxed), "not released");

    // Nothing asked: released, nothing made.
    let q = pending("pixel", "warm unasked");
    let made = warm_or_make(
        true,
        || panic!("undescribed"),
        || q.release_if_unasked(false),
        || -> Option<&str> { panic!("not made") },
    );
    assert_eq!(made, None);
    assert!(q.warmed.load(Ordering::Relaxed));
    assert_eq!(q.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

    // Passed over for its blob on disk without the manifest: the same.
    let r = pending("pixel", "on disk");
    let made = warm_or_make(
        false,
        || {
            r.asked.store(4, Ordering::Relaxed);
            (None, true)
        },
        || r.release_if_unasked(false),
        || Some("host pipeline"),
    );
    assert_eq!(made, Some(Some("host pipeline")));
    // Made or refused without being passed over: as described.
    assert_eq!(
        warm_or_make(
            false,
            || (Some(1), false),
            || panic!("no release"),
            || panic!("no remake")
        ),
        Some(Some(1))
    );
    assert_eq!(
        warm_or_make(
            false,
            || (None::<u8>, false),
            || panic!("no release"),
            || panic!("no remake")
        ),
        Some(None)
    );
}

/// A pipeline passed over counts as passed over (and as skipped by the
/// manifest, if it was) only once released: refused because a draw asked
/// meanwhile, it is made after all and counted by neither.
#[test]
fn a_pipeline_passed_over_is_counted_only_once_released() {
    for (skip, released, expected) in [
        (true, true, (true, true)),
        (false, true, (true, false)),
        (true, false, (false, false)),
        (false, false, (false, false)),
    ] {
        assert_eq!(
            passed_over_counted(skip, released),
            expected,
            "skip={skip} released={released}"
        );
    }
    // Refused, then made: `warm_or_make` returns what it made, so
    // `Pending::make` never reaches the count.
    let p = pending("pixel", "refused then made");
    p.asked.store(1, Ordering::Relaxed);
    assert_eq!(
        warm_or_make(
            true,
            || panic!("undescribed"),
            || p.release_if_unasked(false),
            || Some(1)
        ),
        Some(Some(1))
    );
}

/// One kept resident (the world's load, `LARP_KEEP_WORLD_LOAD`, or any
/// other reason) is not made only for its blob, so the manifest never
/// passes it over unless the commit guard clears retention.
#[test]
fn a_kept_pipeline_is_never_passed_over_by_the_manifest() {
    use super::super::manifest::{Mode, Warm, warm_decision};
    let p = pending("pixel", "world load");
    p.world.store(true, Ordering::Relaxed);
    let kept = kept_under_commit_guard(p.world.load(Ordering::Relaxed), false);
    assert!(!p.needs_blob_only(kept));
    for mode in [Mode::Off, Mode::On, Mode::Verify] {
        assert_eq!(
            warm_decision(mode, p.needs_blob_only(kept), true, true),
            Warm::Normal,
            "{mode:?}"
        );
    }
    let under_pressure = kept_under_commit_guard(p.world.load(Ordering::Relaxed), true);
    assert!(p.needs_blob_only(under_pressure));
    assert_eq!(
        warm_decision(Mode::On, p.needs_blob_only(under_pressure), true, true),
        Warm::Skip
    );
}

#[test]
fn a_popped_pipeline_names_its_worker_until_it_is_done() {
    let mut queue = Queue::new();
    let [v, c] = [pending("vertex", "v"), pending("compute", "c")];
    for p in [&v, &c] {
        assert_eq!(
            queue.push_classified(p, QUEUED, p.is_resident_candidate()),
            Some(true)
        );
    }
    assert_eq!(v.maker.load(Ordering::Acquire), 0);
    let first = queue
        .pop_with_cap(
            3,
            heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
        )
        .map(|j| j.pending)
        .unwrap();
    assert!(Arc::ptr_eq(&first, &c));
    assert_eq!(c.maker.load(Ordering::Acquire), 4);
    assert_eq!(
        boost_target(c.maker.load(Ordering::Acquire), false),
        Some(3)
    );
    {
        let _making = Making::new(&c.maker, worker_id(3));
    }
    assert_eq!(c.maker.load(Ordering::Acquire), 0);
    // Cleared on a panic out of `make` too.
    let second = queue
        .pop_with_cap(
            0,
            heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
        )
        .map(|j| j.pending)
        .unwrap();
    assert_eq!(second.maker.load(Ordering::Acquire), worker_id(0));
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _making = Making::new(&second.maker, worker_id(0));
        panic!("make failed");
    }));
    assert!(unwound.is_err());
    assert_eq!(v.maker.load(Ordering::Acquire), 0);
}

/// A worker that released its pipeline unasked ([`Pending::release_if_unasked`])
/// can see it asked for, queued and taken by another worker before its
/// own guard drops: the guard leaves the new worker's id, so a thread
/// waiting for the pipeline raises the worker that makes it.
#[test]
fn a_departing_worker_clears_only_its_own_maker() {
    let mut queue = Queue::new();
    let p = pending("pixel", "released and taken again");
    assert_eq!(
        queue.push_classified(&p, QUEUED, p.is_resident_candidate()),
        Some(true)
    );
    let taken = queue
        .pop_with_cap(
            2,
            heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
        )
        .map(|j| j.pending)
        .unwrap();
    {
        let _making = Making::new(&taken.maker, worker_id(2));
        assert!(taken.release_if_unasked(false));
        taken.asked.store(5, Ordering::Relaxed);
        assert_eq!(
            queue.push_classified(&taken, REQUESTED, taken.is_resident_candidate()),
            Some(true)
        );
        let again = queue
            .pop_with_cap(
                5,
                heavy_compute_cap(WORKERS.load(Ordering::Relaxed) as usize),
            )
            .map(|j| j.pending)
            .unwrap();
        assert!(Arc::ptr_eq(&again, &taken));
    }
    assert_eq!(
        taken.maker.load(Ordering::Acquire),
        worker_id(5),
        "the successor's id is kept"
    );
    assert_eq!(
        boost_target(taken.maker.load(Ordering::Acquire), false),
        Some(5)
    );
    // The successor's own guard clears it.
    drop(Making::new(&taken.maker, worker_id(5)));
    assert_eq!(taken.maker.load(Ordering::Acquire), 0);
}

#[test]
fn done_waiters_skips_lock_when_zero_and_never_misses_a_wakeup() {
    // When waiters == 0, `notify_done_in` must skip taking the mutex.
    let waiters = AtomicUsize::new(0);
    let done = (Mutex::new(()), Condvar::new());
    let held = done.0.lock().unwrap();
    std::thread::scope(|s| {
        let t = s.spawn(|| notify_done_in(&waiters, &done));
        t.join().unwrap();
    });
    drop(held);

    // Stress test wait/notify parity across thousands of concurrent waiter/notifier races.
    for _ in 0..4_000 {
        let p = pending("pixel", "wait-notify");
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                ready.wait();
                until_made_in(&p, Duration::from_secs(5), &waiters, &done, |_| {});
            });
            let notifier = s.spawn(|| {
                ready.wait();
                *p.made.lock_or_poison() = None;
                p.made_failed.store(true, Ordering::Relaxed);
                p.done.store(true, Ordering::SeqCst);
                notify_done_in(&waiters, &done);
            });
            waiter.join().unwrap();
            notifier.join().unwrap();
        });
        assert!(p.is_done(), "waiter timed out or missed wakeup");
        assert!(p.made_failed.load(Ordering::Relaxed), "completed refused");
    }
    assert_eq!(waiters.load(Ordering::SeqCst), 0);
}

#[test]
fn queue_orders_requested_capped_lpt_compute_resident_and_cold_graphics() {
    assert_eq!(heavy_compute_cap(2), 2);
    assert_eq!(heavy_compute_cap(6), 2);
    assert_eq!(heavy_compute_cap(9), 3);
    assert_eq!(heavy_compute_cap(12), 4);
    assert_eq!(heavy_compute_cap(24), 8);

    let mut queue = Queue::new();
    let cold = pending("vertex", "cold");
    let base_for_quad = pending("vertex", "base-for-quad");
    let quad_resident = Arc::new(Pending::quad_of(&base_for_quad));
    let drawn_resident = pending("pixel", "drawn-resident");
    let c_small = pending_with_size("compute", "c-small", 4 * 1024);
    let c_heavy_1 = pending_with_size("compute", "c-h1", 20 * 1024);
    let c_heavy_2 = pending_with_size("compute", "c-h2", 64 * 1024);
    let c_heavy_3 = pending_with_size("compute", "c-h3", 40 * 1024);
    let req = pending("pixel", "req");

    queue.push_classified(&cold, QUEUED, false);
    queue.push_classified(&quad_resident, QUEUED, true);
    queue.push_classified(&drawn_resident, QUEUED, true);
    queue.push_classified(&c_small, QUEUED, false);
    queue.push_classified(&c_heavy_1, QUEUED, false);
    queue.push_classified(&c_heavy_2, QUEUED, false);
    queue.push_classified(&c_heavy_3, QUEUED, false);
    queue.push_classified(&req, REQUESTED, false);

    // Cap = 2: requested first, then 2 largest heavy compute (64K, 40K).
    let cap = 2;
    let first = queue.pop_with_cap(0, cap).unwrap();
    assert_eq!(first.pending.shaders[0].hash, "req");
    assert!(first.requested);

    let second = queue.pop_with_cap(1, cap).unwrap();
    assert_eq!(second.pending.shaders[0].hash, "c-h2");
    assert!(second.heavy_compute);

    let third = queue.pop_with_cap(2, cap).unwrap();
    assert_eq!(third.pending.shaders[0].hash, "c-h3");
    assert!(third.heavy_compute);

    // Heavy cap reached (2 in-flight): skips 20K heavy compute and runs normal compute, then resident_queued, then cold.
    let fourth = queue.pop_with_cap(3, cap).unwrap();
    assert_eq!(fourth.pending.shaders[0].hash, "c-small");
    assert!(!fourth.heavy_compute);

    let fifth = queue.pop_with_cap(4, cap).unwrap();
    assert_eq!(fifth.pending.key(), quad_resident.key());
    assert!(fifth.resident);

    let sixth = queue.pop_with_cap(5, cap).unwrap();
    assert_eq!(sixth.pending.shaders[0].hash, "drawn-resident");
    assert!(sixth.resident);

    let seventh = queue.pop_with_cap(6, cap).unwrap();
    assert_eq!(seventh.pending.shaders[0].hash, "cold");
    assert!(!seventh.resident);

    // With 2 heavy still in-flight and no other work, cap blocks popping the 3rd heavy.
    assert!(queue.pop_with_cap(7, cap).is_none());

    // Finishing one heavy compile frees a slot for c-h1.
    queue.finish_heavy();
    let eighth = queue.pop_with_cap(0, cap).unwrap();
    assert_eq!(eighth.pending.shaders[0].hash, "c-h1");
    assert!(eighth.heavy_compute);
    queue.finish_heavy();
    queue.finish_heavy();
    assert!(queue.pop_with_cap(0, cap).is_none());
}

#[test]
fn pop_graphics_skips_a_shader_still_compiling_until_its_worker_is_done() {
    let shared = shader("vertex", "shared-vs");
    let first = Arc::new(Pending::new(vec![Arc::clone(&shared)], None));
    let second = Arc::new(Pending::new(vec![Arc::clone(&shared)], None));
    let third = pending("vertex", "other-vs");
    let mut queue = Queue::new();
    for p in [&first, &second, &third] {
        queue.push_classified(p, QUEUED, false);
    }
    let popped = queue.pop_with_cap(0, 2).unwrap();
    assert!(Arc::ptr_eq(&popped.pending, &first));
    let shared_key = Arc::as_ptr(&shared) as usize;
    assert!(queue.compiling_keys.contains(&shared_key));

    // Worker 0 is still making `first`: the other pipeline sharing its
    // shader is skipped for the one with a fresh shader.
    let popped = queue.pop_with_cap(1, 2).unwrap();
    assert!(Arc::ptr_eq(&popped.pending, &third));

    // Done releases the key (started stays: sequencing is not redone).
    queue.done(0);
    assert!(!queue.compiling_keys.contains(&shared_key));
    assert!(queue.started.contains(&shared_key));
    let popped = queue.pop_with_cap(1, 2).unwrap();
    assert!(Arc::ptr_eq(&popped.pending, &second));
}

#[test]
fn promote_ready_deferred_moves_a_bounded_batch_per_pop() {
    let mut queue = Queue::new();
    for i in 0..100 {
        let name = format!("promo-{i}");
        let p = pending_with_size("pixel", &name, 1024);
        p.queue_state.store(QUEUED, Ordering::Relaxed);
        queue.deferred.push_back(DeferredItem {
            pending: p,
            heavy_compute: false,
            resident: false,
        });
    }
    let seq = super::super::TRANSLATION_DONE_SEQ.load(Ordering::Acquire);
    queue.last_deferred_seq = seq.wrapping_sub(1);

    queue.promote_ready_deferred();
    assert_eq!(queue.deferred.len(), 100 - PROMOTE_PER_POP);
    assert_eq!(queue.queued.len(), PROMOTE_PER_POP);
    assert_ne!(
        queue.last_deferred_seq, seq,
        "the sequence is spent only once deferred is empty"
    );

    queue.promote_ready_deferred();
    assert_eq!(queue.deferred.len(), 0);
    assert_eq!(queue.queued.len(), 100);
    assert_eq!(queue.last_deferred_seq, seq);
}

#[test]
fn queue_defers_non_requested_translating_psos_with_bounded_retries_and_promotes_on_done() {
    let mut queue = Queue::new();
    let slow = pending_with_size("pixel", "slow", 1024);
    slow.shaders[0].set_translation_state_for_test(super::super::TRANSLATION_TRANSLATING);
    let ready_p = pending_with_size("pixel", "ready", 1024);
    let req_slow = pending_with_size("pixel", "req-slow", 1024);
    req_slow.shaders[0].set_translation_state_for_test(super::super::TRANSLATION_TRANSLATING);

    queue.push_classified(&slow, QUEUED, false);
    queue.push_classified(&ready_p, QUEUED, false);
    queue.push_classified(&req_slow, REQUESTED, false);

    // Requested PSO is never deferred even while its shader is TRANSLATING.
    let j_req = queue.pop_with_cap(0, 2).unwrap();
    assert!(j_req.requested);
    assert_eq!(j_req.pending.shaders[0].hash, "req-slow");

    // Non-requested `slow` is popped, deferred, and `ready` leapfrogs it.
    let j_slow = queue.pop_with_cap(0, 2).unwrap();
    assert!(!j_slow.requested);
    assert!(j_slow.pending.has_translating_shader());
    assert!(j_slow.pending.try_defer());
    assert!(queue.requeue_deferred(j_slow, 0).is_none());

    let j_ready = queue.pop_with_cap(0, 2).unwrap();
    assert_eq!(j_ready.pending.shaders[0].hash, "ready");

    // Once the shader finishes translating, `slow` promotes cleanly back and finishes.
    slow.shaders[0].set_translation_state_for_test(super::super::TRANSLATION_DONE);
    let j_promoted = queue.pop_with_cap(0, 2).unwrap();
    assert_eq!(j_promoted.pending.shaders[0].hash, "slow");
    assert!(!j_promoted.pending.has_translating_shader());

    // Bounded deferral: after MAX_TRANSLATION_DEFERS, `try_defer` refuses further deferrals.
    let stuck = pending_with_size("pixel", "stuck", 1024);
    stuck.shaders[0].set_translation_state_for_test(super::super::TRANSLATION_TRANSLATING);
    queue.push_classified(&stuck, QUEUED, false);
    for _ in 0..MAX_TRANSLATION_DEFERS {
        let popped = queue.pop_with_cap(0, 2).unwrap();
        assert!(popped.pending.has_translating_shader());
        assert!(popped.pending.try_defer());
        assert!(queue.requeue_deferred(popped, 0).is_none());
    }
    let final_pop = queue.pop_with_cap(0, 2).unwrap();
    assert!(
        !final_pop.pending.try_defer(),
        "deferral bound must prevent spinning forever"
    );
}

#[test]
fn translation_queue_orders_unique_shaders_lpt_and_deduplicates_prequeue() {
    let make_shader = |name: &str, bytes: usize| {
        Arc::new(Shader {
            stage: "compute",
            cull: false,
            hash: name.to_owned(),
            full_hash: *blake3::hash(name.as_bytes()).as_bytes(),
            stores_any: OnceLock::new(),
            builder_shader: OnceLock::new(),
            container: crate::pipeline::ContainerSlot::new(&vec![1u8; bytes]),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            translation_state: AtomicU8::new(super::super::TRANSLATION_UNTRANSLATED),
            prequeued: AtomicBool::new(false),
            lists: OnceLock::new(),
        })
    };
    let s_small = make_shader("small", 2048);
    let s_big_a = make_shader("big-a", 65536);
    let s_big_b = make_shader("big-b", 65536);
    let s_mid = make_shader("mid", 16384);

    let mut fed = Vec::new();
    for s in [&s_small, &s_big_a, &s_mid, &s_big_a, &s_big_b, &s_small] {
        if s.claim_prequeue() {
            fed.push(Arc::clone(s));
        }
    }
    assert_eq!(fed.len(), 4);

    let mut tq = TranslationQueue::new();
    tq.push_batch(fed);
    let order: Vec<String> = std::iter::from_fn(|| tq.heap.pop().map(|i| i.payload))
        .map(|s| s.hash.clone())
        .collect();
    assert_eq!(order, ["big-a", "big-b", "mid", "small"]);
}

#[test]
fn pretranslate_skips_manifest_hits_and_keeps_resident_and_compute() {
    let cold_skip = pending_with_size("pixel", "cold-skip", 4096);
    let cold_miss = pending_with_size("pixel", "cold-miss", 4096);
    let resident = pending_with_size("pixel", "resident", 4096);
    let compute = pending_with_size("compute", "compute", 4096);
    // Share `shared_shader` between a manifest-skipped cold PSO and a resident PSO:
    // skipped PSO must NOT claim or suppress `shared_shader` for the resident PSO.
    let shared_shader = Arc::new(Shader {
        stage: "vertex",
        cull: false,
        hash: "shared-vs".to_owned(),
        full_hash: *blake3::hash(b"shared-vs").as_bytes(),
        stores_any: OnceLock::new(),
        builder_shader: OnceLock::new(),
        container: crate::pipeline::ContainerSlot::new(&vec![0xcd; 2048]),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        translation_state: AtomicU8::new(super::super::TRANSLATION_UNTRANSLATED),
        prequeued: AtomicBool::new(false),
        lists: OnceLock::new(),
    });
    let cold_sharing = Arc::new(Pending::new(vec![Arc::clone(&shared_shader)], None));
    let resident_sharing = Arc::new(Pending::new(vec![Arc::clone(&shared_shader)], None));

    let skip_key = cold_skip.key().to_owned();
    let share_skip_key = cold_sharing.key().to_owned();
    let batch = vec![
        (Arc::clone(&cold_skip), false),
        (Arc::clone(&cold_sharing), false),
        (Arc::clone(&cold_miss), false),
        (Arc::clone(&resident), true),
        (Arc::clone(&resident_sharing), true),
        (Arc::clone(&compute), false),
    ];

    let shaders = collect_pretranslate_shaders_with(&batch, true, false, |keys, out| {
        // Only cold non-resident graphics pipelines are queried against the manifest.
        assert_eq!(
            keys,
            [skip_key.as_str(), share_skip_key.as_str(), cold_miss.key()]
        );
        out[0] = true;
        out[1] = true;
        out[2] = false;
    });
    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
    assert_eq!(hashes, ["cold-miss", "resident", "shared-vs", "compute"]);
}
