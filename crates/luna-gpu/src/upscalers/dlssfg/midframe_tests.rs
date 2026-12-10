use super::midframe::Midframe;
use std::time::{Duration, Instant};

#[test]
fn midframe_converges_when_kept_too_late_or_too_early() {
    let mut mid = Midframe::new();
    let mut t = Instant::now();
    mid.record_gpu_completion(t, true, false);
    // Simulate Kept consistently finishing too late (20 ms after Gen, 5 ms before next Gen).
    for _ in 0..10 {
        t += Duration::from_millis(20);
        mid.record_gpu_completion(t, false, true);
        t += Duration::from_millis(5);
        mid.record_gpu_completion(t, true, false);
    }
    assert!(
        mid.split_frac < 0.35,
        "split_frac should move earlier when Kept lands late: {}",
        mid.split_frac
    );
    assert!(
        mid.split_frac >= 0.10,
        "split_frac must stay clamped >= 0.10"
    );

    // Now simulate Kept consistently finishing too early (4 ms after Gen, 21 ms before next Gen).
    let before = mid.split_frac;
    for _ in 0..40 {
        t += Duration::from_millis(4);
        mid.record_gpu_completion(t, false, true);
        t += Duration::from_millis(21);
        mid.record_gpu_completion(t, true, false);
    }
    assert!(
        mid.split_frac > before + 0.30,
        "split_frac should move later when Kept lands early: {}",
        mid.split_frac
    );
    assert!(
        mid.split_frac <= 0.90,
        "split_frac must stay clamped <= 0.90"
    );
}

#[test]
fn midframe_ignores_timer_frames_for_split_adjustment() {
    let mut mid = Midframe::new();
    let mut t = Instant::now();
    mid.record_gpu_completion(t, true, false);
    for _ in 0..10 {
        t += Duration::from_millis(22);
        mid.record_gpu_completion(t, false, false);
        t += Duration::from_millis(3);
        mid.record_gpu_completion(t, true, false);
    }
    assert_eq!(
        mid.split_frac, 0.50,
        "non-injected timer frames must not alter split_frac"
    );
}

#[test]
fn midframe_arms_only_for_2x_with_enough_lists() {
    let mut mid = Midframe::new();
    assert_eq!(
        mid.arm_for_next_frame(2, 1),
        0,
        "tiny frames should not arm midframe"
    );
    assert_eq!(
        mid.arm_for_next_frame(200, 2),
        0,
        "3x+ should stay on the existing pacer"
    );
    let target = mid.arm_for_next_frame(200, 1);
    assert!(
        target > 0 && target <= 200,
        "2x with enough lists should arm within frame bounds: {target}"
    );
}
