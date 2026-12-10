use super::Duration;
use super::avail::*;
use super::camera::*;
use super::consts::*;
use super::dispatched::*;
use super::feature::*;
use super::generator::*;
use super::giveup::*;
use super::inputs::*;
use super::lists::*;
use super::pacing::*;
use super::pacing::{anchor_wait_cap, clamp_step};
use super::present::*;
use super::presentings::*;
use super::running::*;
use super::streamline::*;
use super::versions::*;
use super::view::*;

#[test]
fn clamp_step_bounds_low_fps_and_spikes() {
    assert_eq!(
        clamp_step(Duration::from_millis(1)),
        Duration::from_millis(4)
    );
    assert_eq!(
        clamp_step(Duration::from_micros(33_333)),
        Duration::from_micros(33_333)
    );
    assert_eq!(
        clamp_step(Duration::from_micros(66_667)),
        Duration::from_micros(66_667)
    );
    assert_eq!(
        clamp_step(Duration::from_millis(120)),
        Duration::from_millis(120)
    );
    assert_eq!(
        clamp_step(Duration::from_millis(250)),
        Duration::from_millis(160)
    );
}

#[test]
fn anchor_wait_cap_keeps_kept_before_next_present() {
    // 15 FPS (~66.7 ms), 30 FPS (~33.3 ms), 60 FPS (~16.7 ms), and clamped 160 ms.
    for interval in [
        Duration::from_micros(16_667),
        Duration::from_micros(33_333),
        Duration::from_micros(66_667),
        Duration::from_millis(160),
    ] {
        for each in 1..=3 {
            let step = interval / (each + 1);
            let cap = anchor_wait_cap(interval, each);
            let kept_at = step * each + cap;
            assert!(
                kept_at < interval,
                "each={each} interval={interval:?}: kept_at={kept_at:?} must stay < interval"
            );
            assert!(
                cap > Duration::ZERO,
                "each={each} interval={interval:?}: cap must be positive"
            );
        }
    }
    // Verify concrete 2x caps at 15 FPS and 30 FPS (slot - 1 ms margin).
    assert_eq!(
        anchor_wait_cap(Duration::from_millis(66), 1),
        Duration::from_millis(32)
    );
    assert_eq!(
        anchor_wait_cap(Duration::from_millis(34), 1),
        Duration::from_millis(16)
    );
    // At 4x (each=3), cap stays below 1/4 interval so 4x never overflows the next present.
    assert_eq!(
        anchor_wait_cap(Duration::from_millis(64), 3),
        Duration::from_millis(15)
    );
}
