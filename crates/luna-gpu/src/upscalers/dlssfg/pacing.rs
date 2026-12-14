use super::generator::*;
use super::inputs::*;
use super::lists::*;
use super::midframe::{MIDFRAME_TARGET, midframe_on};
use super::presentings::*;
use super::running::*;
use super::*;
use std::sync::atomic::Ordering::{Acquire, Release};

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
pub(crate) fn before_resize() {
    MIDFRAME_TARGET.store(0, Release);
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else { return };
    p.mid.clear_observe();
    DROPPED.fetch_add(p.waiting.len() as u64, Relaxed);
    p.waiting.clear();
    p.anchor = None;
    p.anew = true;
    p.earlier = None;
    p.wait();
}

/// Drains in-flight FG lists and releases old render-size NGX/FSR features,
/// staging pictures, retired COM objects, and cached upscaler input copies
/// during a title frame reset (`reclaim_for_frame_reset`), so switching
/// `upscaler_mode` does not stack multiple render-size allocations in VRAM.
pub(crate) fn release_for_frame_reset() {
    MIDFRAME_TARGET.store(0, Release);
    {
        let mut presenting = held(&PRESENTING);
        if let Some(p) = presenting.as_mut() {
            p.mid.clear_observe();
            DROPPED.fetch_add(p.waiting.len() as u64, Relaxed);
            p.waiting.clear();
            p.anchor = None;
            p.anew = true;
            p.earlier = None;
            p.wait();
            p.land();
            p.retiring.clear();
            p.feature = None;
            p.pictures = None;
        }
    }
    super::present::forget_inputs();
}

/// Whether the steps between shown pictures start when the card has made
/// the first generated one (`LARP_FG_PACE_MADE`, on unless `0`) or at the
/// title's present, as before.
pub(super) fn pace_from_made() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        luna_core::config::env_var_result("FG_PACE_MADE").map_or(true, |v| v.trim() != "0")
    })
}

/// Clamps a measured title frame step before smoothing into `Presenting::interval`.
pub(super) fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// Maximum fence-wait / schedule-shift budget for `pacer()`'s anchor.
///
/// `present()` queues `Shown::Kept` at `interval * each / (each + 1)` after the
/// title's present, and `pacer()` adds the anchor shift to every waiting entry.
/// Capping the shift at `interval / (each + 1)` minus a small margin keeps
/// `Kept` strictly ahead of the next title present at 2x, 3x, and 4x.
pub(super) fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// How far [`pacer`] moves the pictures that wait once the first generated
/// one is made (`made`) `took` after the title's present, at `step` between
/// shown pictures, or once it has waited `took` for it (not `made`).
///
/// Made within half a step, the card's queue is shallow: the pictures move
/// by the time it took, so each follows the one before by a whole step.
/// Past half a step, made or not, the queue is deep (GPU-bound): the card
/// shows the generated picture behind a frame or more of work, and moved by
/// that much the title's own picture (`Kept`) would be presented next to
/// the next frame's first one, the two in one refresh (upstream #5697: 38.5%
/// of Presents under 4 ms after the one before). They keep their even steps
/// from the title's present then; the same half step decides between the
/// two cases with the midframe pacer.
pub(super) fn made_shift(took: Duration, made: bool, step: Duration) -> Duration {
    if made && took < step / 2 {
        took
    } else {
        Duration::ZERO
    }
}

/// Safety fallback deadline for midframe-paced `Kept(N)` once `Gen(N)` completes
/// on the GPU at `since + took` (`took >= step / 2`, upstream #5668).
///
/// While GPU-bound, `graphics_submitted()` normally injects `Kept(N)` earlier at
/// the 50% command-list mark of frame N+1. If the CPU stalls before reaching that
/// mark, holding `Kept(N)` past `Gen_completed + step` (`since + took + step`)
/// cannot improve pacing and only leaves the GPU idle until the stall clears.
pub(super) fn midframe_safety_deadline(since: Instant, took: Duration, step: Duration) -> Instant {
    since + took + step
}

/// Moves the waiting pictures' deadlines by `shift` from `start`, the
/// title's present (upstream #2577): from 4x up (`waiting` holds 3+), the
/// title's own deadline (the back, `Kept`) never moves later — the
/// generated ones are fitted evenly between `start + shift` and it, and
/// clamp to it (then `take_due` skips them) when the first generated
/// picture is ready only after its deadline. 2x and 3x keep the uniform
/// shift.
pub(super) fn anchor_deadlines(
    waiting: &mut std::collections::VecDeque<(Instant, Shown)>,
    start: Instant,
    shift: Duration,
) {
    let n = waiting.len() as u32;
    if n >= 3 {
        let last = waiting.back().unwrap().0;
        let first = (start + shift).min(last);
        let span = last.saturating_duration_since(first);
        for (i, (at, _)) in waiting.iter_mut().enumerate() {
            *at = first + span * (i as u32 + 1) / n;
        }
    } else {
        for (at, _) in waiting {
            *at += shift;
        }
    }
}

/// The thread that shows the pictures that wait, each at its time.
pub(super) fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else {
        return;
    };
    // Condvar waits release the mutex, so end the hold before waiting
    // and start the next one only after the mutex has been reacquired.
    let wait = |presenting, hold, timeout| {
        drop(hold);
        let presenting = match timeout {
            Some(timeout) => {
                WAITING
                    .wait_timeout(presenting, timeout)
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            }
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
        };
        (
            presenting,
            framewaits::present_part(PresentPart::PacerLockHold),
        )
    };
    let mut presenting = held(&PRESENTING);
    let mut hold = framewaits::present_part(PresentPart::PacerLockHold);
    loop {
        if let Some(p) = presenting.as_mut() {
            p.land();
            if midframe_on() && p.mid.observing() {
                p.mid.drain_completed(&p.fence);
            }
        }
        // The first generated picture not yet made: once the card has made
        // it, the pictures that wait move by the time that took, so that
        // each follows the one before by a whole step. Looked at every half
        // millisecond; waited for and shifted by at most `anchor_wait_cap`
        // (`interval / (each + 1) - margin`), so the title's own picture
        // (`Kept`, queued at `interval * each / (each + 1)`) always stays
        // strictly ahead of its next present across 2x, 3x, and 4x.
        if let Some(p) = presenting.as_mut()
            && let Some((value, since)) = p.anchor
        {
            // SAFETY: our fence.
            let made = unsafe { p.fence.GetCompletedValue() } >= value;
            let took = since.elapsed();
            let each = (p.waiting.len() as u32).max(generated_each()).max(1);
            let most = anchor_wait_cap(p.interval, each);
            let mid_armed = midframe_on() && MIDFRAME_TARGET.load(Acquire) != 0;
            let step = p.interval / (each + 1);
            // Past half a step the queue is deep made or not: stop waiting
            // for the picture then too (#5697).
            if made || (!mid_armed && (took >= most || took >= step / 2)) {
                p.anchor = None;
                if mid_armed {
                    if took < step / 2 {
                        // Shallow GPU queue (CPU-bound / capped / menu): let the CPU timer pace it.
                        MIDFRAME_TARGET.store(0, Release);
                        for (at, _) in p.waiting.iter_mut() {
                            *at += took;
                        }
                    } else {
                        // Deep GPU queue (GPU-bound): keep midframe injection armed so
                        // `graphics_submitted` inserts `Kept` at the 50% GPU-work mark;
                        // bound the fallback timer to `Gen_completed + step` (#5668).
                        let safety = midframe_safety_deadline(since, took, step);
                        for (at, _) in p.waiting.iter_mut() {
                            *at = safety;
                        }
                    }
                } else {
                    // Within half a step the pictures move by the time the
                    // first took; past it they keep their even steps.
                    let shift = made_shift(took, made, step).min(most);
                    anchor_deadlines(&mut p.waiting, since, shift);
                }
            } else {
                (presenting, hold) = wait(presenting, hold, Some(Duration::from_micros(500)));
                continue;
            }
        }
        let due = presenting
            .as_ref()
            .and_then(|p| p.waiting.front().map(|(at, _)| *at));
        let observing = midframe_on() && presenting.as_ref().is_some_and(|p| p.mid.observing());
        match due {
            None if observing => {
                (presenting, hold) = wait(presenting, hold, Some(Duration::from_micros(500)));
            }
            None => (presenting, hold) = wait(presenting, hold, None),
            Some(at) => {
                let now = Instant::now();
                if at > now {
                    let wait_for = if observing {
                        (at - now).min(Duration::from_micros(500))
                    } else {
                        at - now
                    };
                    (presenting, hold) = wait(presenting, hold, Some(wait_for));
                } else {
                    if let Some(p) = presenting.as_mut()
                        && let Some((shown, skipped)) = take_due(&mut p.waiting, now)
                    {
                        if skipped != 0 {
                            DROPPED.fetch_add(skipped, Relaxed);
                        }
                        let _zone = luna_tracy::zone!("frame generation: show a waiting picture");
                        let before = p.sent;
                        p.show(host, shown, ShowFrom::Pacer);
                        if midframe_on() {
                            MIDFRAME_TARGET.store(0, Release);
                            if p.sent > before && generated_each() == 1 {
                                p.mid.push_observe(p.sent, false, false);
                            }
                        }
                    }
                }
            }
        };
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST)
        .replace(Instant::now())
        .map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg, ditto] = Generator::ALL.map(|g| g.index());
    for (name, index) in [("MVFG", mvfg), ("DittoSR", ditto)] {
        tracing::debug!(
            "  frame generation by {name}: per second {:.1} frames generated; per frame of the title {:.2} failed; \
             since the start {} contexts made",
            per_second(take(&GENERATED[index])),
            take(&FAILED[index]) / frames,
            FEATURES[index].load(Relaxed),
        );
    }
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}

/// The frames asked to be generated to each of the title's (0 off, up to
/// five), for Streamline's frame generation (`crate::slfg`), which says
/// itself what the card gives.
pub(crate) fn asked_count() -> u32 {
    asked()
}

#[cfg(test)]
mod pacing_tests {
    use super::lists::{Shown, take_due};
    use super::{anchor_deadlines, anchor_wait_cap, made_shift, midframe_safety_deadline};
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};

    #[test]
    fn made_shift_keeps_the_title_picture_half_a_step_from_the_next_frame() {
        let ms = Duration::from_millis;
        // Shallow queue: moved by the time the first generated picture took.
        assert_eq!(made_shift(ms(3), true, ms(16)), ms(3));
        assert_eq!(made_shift(ms(7), true, ms(16)), ms(7));
        // Deep queue (made late, or still not made): even steps from the present.
        assert_eq!(made_shift(ms(8), true, ms(16)), Duration::ZERO);
        assert_eq!(made_shift(ms(15), true, ms(16)), Duration::ZERO);
        assert_eq!(made_shift(ms(8), false, ms(16)), Duration::ZERO);
        // Whatever it took, at 2x-4x and 15-60 fps, `Kept` (queued at
        // `step * each`) stays at least half a step ahead of the next present.
        for interval in [16_667u64, 33_333, 66_667].map(Duration::from_micros) {
            for each in 1..=3u32 {
                let step = interval / (each + 1);
                for took in (0..=interval.as_micros() as u64)
                    .step_by(250)
                    .map(Duration::from_micros)
                {
                    for made in [false, true] {
                        let kept = step * each + made_shift(took, made, step);
                        assert!(
                            kept + step / 2 <= interval,
                            "each={each} interval={interval:?} took={took:?}: kept={kept:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn midframe_safety_deadline_matches_gen_completed_plus_step() {
        let since = Instant::now();
        let interval = Duration::from_millis(30);
        let step = interval / 2; // 15 ms
        // Borderline CPU/GPU case: Gen(N) finishes after 10 ms (took >= step/2).
        // Safety deadline must be Gen_completed + step (25 ms), not 1.5 * interval (45 ms).
        let took = Duration::from_millis(10);
        let deadline = midframe_safety_deadline(since, took, step);
        assert_eq!(deadline.duration_since(since), Duration::from_millis(25));
        assert!(deadline < since + interval.mul_f32(1.5));
    }

    #[test]
    fn four_x_anchor_preserves_the_title_deadline() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let times =
            |q: &VecDeque<(Instant, Shown)>| q.iter().map(|(at, _)| *at).collect::<Vec<_>>();
        let mut pending = VecDeque::from([
            (at(8), Shown::Generated(1)),
            (at(16), Shown::Generated(2)),
            (at(24), Shown::Kept),
        ]);
        anchor_deadlines(&mut pending, start, Duration::from_millis(6));
        assert_eq!(times(&pending), [at(12), at(18), at(24)]);

        // 5x and 6x: the title's own deadline stays, generated fitted before it.
        let mut five_x = VecDeque::from([
            (at(10), Shown::Generated(1)),
            (at(20), Shown::Generated(2)),
            (at(30), Shown::Generated(3)),
            (at(40), Shown::Kept),
        ]);
        anchor_deadlines(&mut five_x, start, Duration::from_millis(8));
        assert_eq!(times(&five_x), [at(16), at(24), at(32), at(40)]);
        let mut six_x = VecDeque::from([
            (at(8), Shown::Generated(1)),
            (at(16), Shown::Generated(2)),
            (at(24), Shown::Generated(3)),
            (at(32), Shown::Generated(4)),
            (at(40), Shown::Kept),
        ]);
        anchor_deadlines(&mut six_x, start, Duration::from_millis(5));
        assert_eq!(times(&six_x), [at(12), at(19), at(26), at(33), at(40)]);

        // 2x and 3x keep the uniform shift.
        let mut two_x = VecDeque::from([(at(16), Shown::Kept)]);
        anchor_deadlines(&mut two_x, start, Duration::from_millis(6));
        assert_eq!(times(&two_x), [at(22)]);
        let mut three_x = VecDeque::from([(at(10), Shown::Generated(1)), (at(20), Shown::Kept)]);
        anchor_deadlines(&mut three_x, start, Duration::from_millis(6));
        assert_eq!(times(&three_x), [at(16), at(26)]);

        // A first frame made after the title's deadline keeps the title at
        // 24 ms; the late generated frames clamp to it and are skipped.
        let mut late = VecDeque::from([
            (at(8), Shown::Generated(1)),
            (at(16), Shown::Generated(2)),
            (at(24), Shown::Kept),
        ]);
        anchor_deadlines(&mut late, start, Duration::from_millis(30));
        assert_eq!(times(&late), [at(24), at(24), at(24)]);
        assert!(take_due(&mut late, at(24)) == Some((Shown::Kept, 2)));
        assert!(late.is_empty());
    }

    #[test]
    fn four_x_wake_past_the_cap_keeps_the_title_deadline() {
        // The pacer's own path at 4x: a 32 ms title interval, a fence wake at
        // 25 ms, the shift capped by `anchor_wait_cap` (7 ms).
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let most = anchor_wait_cap(Duration::from_millis(32), 3);
        assert_eq!(most, Duration::from_millis(7));
        let took = Duration::from_millis(25);
        let mut pending = VecDeque::from([
            (at(8), Shown::Generated(1)),
            (at(16), Shown::Generated(2)),
            (at(24), Shown::Kept),
        ]);
        anchor_deadlines(&mut pending, start, took.min(most));
        assert_eq!(pending.back().map(|&(at, _)| at), Some(at(24)));
        // A uniform shift would leave `Kept` due at 31 ms and show `Generated(2)` at 25.
        assert!(take_due(&mut pending, start + took) == Some((Shown::Kept, 2)));
        assert!(pending.is_empty());
    }
}
