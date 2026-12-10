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
            if midframe_on() {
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
            if made || (!mid_armed && took >= most) {
                p.anchor = None;
                if mid_armed {
                    let step = p.interval / (each + 1);
                    if took < step / 2 {
                        // Shallow GPU queue (CPU-bound / capped / menu): let the CPU timer pace it.
                        MIDFRAME_TARGET.store(0, Release);
                        for (at, _) in p.waiting.iter_mut() {
                            *at += took;
                        }
                    } else {
                        // Deep GPU queue (GPU-bound): keep midframe injection armed so
                        // `graphics_submitted` inserts `Kept` at the 50% GPU-work mark;
                        // push timer deadline out as a pause/stall safety net only.
                        let safety = since + p.interval.mul_f32(1.5);
                        for (at, _) in p.waiting.iter_mut() {
                            *at = safety;
                        }
                    }
                } else {
                    let shift = took.min(most);
                    for (at, _) in p.waiting.iter_mut() {
                        *at += shift;
                    }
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
                            if p.sent > before {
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
