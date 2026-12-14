use luna_core::LockOrPoison as _;
#[cfg(not(test))]
use luna_core::RwLockOrPoison as _;
use std::collections::VecDeque;

use super::{
    parse_max_frame_latency, parse_swapchain_buffers, pop_excess_present_flight,
    resolve_swapchain_buffers,
};

#[test]
fn swapchain_buffers_scale_to_three_when_reflex_sleep_is_disabled() {
    assert_eq!(resolve_swapchain_buffers(None, 0, None, false, None), 2);
    assert_eq!(resolve_swapchain_buffers(None, 0, None, true, Some(1)), 3);
    assert_eq!(resolve_swapchain_buffers(None, 0, None, true, None), 3);
    // Every in-flight cap the variable can give has its `cap + 2` buffers.
    for cap in 1..=super::MAX_FRAME_LATENCY_CAP {
        assert_eq!(
            resolve_swapchain_buffers(None, 0, None, true, Some(cap)),
            cap as u32 + 2,
            "cap {cap}"
        );
        assert_eq!(
            resolve_swapchain_buffers(None, 0, None, false, Some(cap)),
            cap as u32 + 2
        );
    }
    // An override below what the pacer needs is raised to it (cap + 2);
    // with the pacer off it is taken as given.
    assert_eq!(
        resolve_swapchain_buffers(None, 0, Some(2), true, Some(1)),
        3
    );
    assert_eq!(
        resolve_swapchain_buffers(None, 0, Some(2), true, Some(2)),
        4
    );
    assert_eq!(
        resolve_swapchain_buffers(None, 0, Some(3), true, Some(2)),
        4
    );
    assert_eq!(
        resolve_swapchain_buffers(None, 0, Some(4), true, Some(1)),
        4
    );
    assert_eq!(resolve_swapchain_buffers(None, 0, Some(2), false, None), 2);
    assert_eq!(resolve_swapchain_buffers(None, 0, Some(2), true, None), 2);
    assert_eq!(
        resolve_swapchain_buffers(None, 1, Some(2), true, Some(1)),
        4
    );
    assert_eq!(
        resolve_swapchain_buffers(Some(5), 1, Some(2), true, Some(1)),
        5
    );
    assert_eq!(parse_swapchain_buffers(Some("3")), Some(3));
    assert_eq!(parse_swapchain_buffers(Some("9")), Some(4));
    assert_eq!(parse_swapchain_buffers(Some("1")), Some(2));
    assert_eq!(parse_swapchain_buffers(None), None);
}

#[test]
fn max_frame_latency_parses_defaults_and_overrides() {
    assert_eq!(parse_max_frame_latency(None, false), None);
    assert_eq!(parse_max_frame_latency(None, true), Some(1));
    assert_eq!(parse_max_frame_latency(Some("0"), true), None);
    assert_eq!(parse_max_frame_latency(Some("off"), true), None);
    assert_eq!(parse_max_frame_latency(Some("2"), false), Some(2));
    assert_eq!(parse_max_frame_latency(Some("1"), true), Some(1));
    // More than two in flight would need more buffers than are made.
    assert_eq!(parse_max_frame_latency(Some("3"), true), Some(2));
    assert_eq!(parse_max_frame_latency(Some("9"), true), Some(2));
    assert_eq!(parse_max_frame_latency(Some("9"), false), Some(2));
}

#[test]
fn present_flight_queue_waits_only_for_unretired_prior_frames() {
    let mut flights = VecDeque::from([10, 20]);
    assert_eq!(pop_excess_present_flight(&mut flights, 12, 1), Some(20));
    assert!(flights.is_empty());

    let mut flights = VecDeque::from([10, 20]);
    assert_eq!(pop_excess_present_flight(&mut flights, 25, 1), None);
    assert!(flights.is_empty());

    let mut flights = VecDeque::from([10, 20]);
    assert_eq!(pop_excess_present_flight(&mut flights, 12, 2), None);
    assert_eq!(flights.len(), 1);
}

#[test]
fn frame_reset_reclaim_synchronously_drops_retired_release_entries() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let dropped_now = Arc::new(AtomicBool::new(false));
    let kept_future = Arc::new(AtomicBool::new(false));
    let fin = super::finished();
    {
        let mut rel = super::RETIRED_RELEASE.lock_or_poison();
        rel.entry(fin)
            .or_default()
            .push((fin, 1024, Box::new(Flag(Arc::clone(&dropped_now)))));
        rel.entry(u64::MAX).or_default().push((
            u64::MAX,
            1024,
            Box::new(Flag(Arc::clone(&kept_future))),
        ));
        super::RETIRED_QUEUED.fetch_add(2, Ordering::SeqCst);
    }

    // Synchronous inline reclaim must drop settled entries immediately
    // (never deferring to `larp-reaper`), while keeping future entries.
    super::reclaim_for_frame_reset();
    assert!(
        dropped_now.load(Ordering::SeqCst),
        "settled release entry must drop inline"
    );
    assert!(
        !kept_future.load(Ordering::SeqCst),
        "unsettled entry must stay queued"
    );
    assert_eq!(crate::mips::drop_kept_for_reset(), 0);
    assert_eq!(crate::poolheap::trim_freed_layouts(), 0);
    assert_eq!(crate::descriptor::sweep_stale_kept_for_reset(), 0);

    // Clean up the future sentinel entry so no other test sees it.
    super::bury(u64::MAX, true);
    assert!(kept_future.load(Ordering::SeqCst));
}
