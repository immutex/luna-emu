use super::boost::*;
use super::budget::*;
use super::done::*;
use super::leaveout::*;
use super::pending::*;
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
fn drawn_only_preload_switch_and_filter_behave_as_expected() {
    assert!(!parse_preload_drawn_only(None));
    assert!(!parse_preload_drawn_only(Some("")));
    assert!(!parse_preload_drawn_only(Some("0")));
    assert!(!parse_preload_drawn_only(Some("off")));
    assert!(parse_preload_drawn_only(Some("1")));
    assert!(parse_preload_drawn_only(Some(" true ")));
    assert!(parse_preload_drawn_only(Some("ON")));
    assert!(parse_preload_drawn_only(Some("yes")));

    // Full preload (drawn_only = false) always queues every pipeline.
    assert!(should_preload_pipeline(false, false, false, false));

    // Drawn-only preload keeps compute, lasting (skin-bake), and resident/drawn graphics,
    // while deferring never-drawn non-lasting graphics pipelines until first draw.
    assert!(should_preload_pipeline(true, true, false, false));
    assert!(should_preload_pipeline(true, false, true, false));
    assert!(should_preload_pipeline(true, false, false, true));
    assert!(!should_preload_pipeline(true, false, false, false));
}

#[test]
fn translator_and_pso_concurrency_balance_avoids_oversubscription() {
    assert_eq!(translation_worker_count(1), 1);
    assert_eq!(translation_worker_count(4), 2);
    assert_eq!(translation_worker_count(8), 4);
    assert_eq!(translation_worker_count(12), 6);
    assert_eq!(translation_worker_count(16), 8);
    assert_eq!(translation_worker_count(32), 8);

    // On a 12-thread CPU (`while_held = 12`):
    // - With 6 active translators during hold, PSO workers 0..6 run and 6..12 sleep
    //   (6 + 6 = 12 total active compiler threads).
    for w in 0..6 {
        assert!(pso_background_allowed(w, 12, 6, true));
    }
    for w in 6..12 {
        assert!(!pso_background_allowed(w, 12, 6, true));
    }
    // - Once translators finish (0 active), all 12 PSO workers run.
    for w in 0..12 {
        assert!(pso_background_allowed(w, 12, 0, true));
    }
    // - Even if active_translators >= while_held, at least 2 PSO workers stay enabled
    //   so background progress never stalls.
    assert!(pso_background_allowed(0, 12, 12, true));
    assert!(pso_background_allowed(1, 12, 12, true));
    assert!(!pso_background_allowed(2, 12, 12, true));
    // - After hold ends, PSO workers are never throttled by translators.
    for w in 0..12 {
        assert!(pso_background_allowed(w, 12, 6, false));
    }
}

#[test]
fn pop_with_cap_mode_always_serves_requested_draws_even_when_background_throttled() {
    let bg = Arc::new(Pending::new(vec![], None));
    let req = Arc::new(Pending::new(vec![], None));
    let mut q = Queue::new();
    assert_eq!(q.push_classified(&bg, QUEUED, false), Some(true));
    assert_eq!(q.push_classified(&req, REQUESTED, false), Some(true));

    // When background work is throttled, requested draws still pop immediately.
    let got_req = q
        .pop_with_cap_mode(7, 2, false)
        .expect("requested draw must pop");
    assert!(got_req.requested);
    assert!(Arc::ptr_eq(&got_req.pending, &req));

    // Background work waits while `allow_background == false`.
    assert!(q.pop_with_cap_mode(7, 2, false).is_none());

    // Once `allow_background == true`, background work pops cleanly.
    let got_bg = q
        .pop_with_cap_mode(7, 2, true)
        .expect("background work must pop once unthrottled");
    assert!(!got_bg.requested);
    assert!(Arc::ptr_eq(&got_bg.pending, &bg));
}
