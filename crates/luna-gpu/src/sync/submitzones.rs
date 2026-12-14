//! The submit path's zones in the profiler (builds that are its client,
//! `luna_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use luna_tracy::Zone;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock = 0,
    /// `plan_card_order`.
    Plan = 1,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked = 2,
    /// The sweep, with the settle made for it.
    Sweep = 3,
    /// `make_waiting`, `shadow::preparing`.
    Begin = 4,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce = 5,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps = 6,
    /// `prelude` of each list.
    Preludes = 7,
    /// `Batch::flush`.
    Flush = 8,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots = 9,
    /// `heapfeed::take_for_send` (drain/pack of fed graphics heap).
    HeapFeedSend = 10,
    /// `small_and_heap_send` (pieces, owned sends, copy_send_refs, signal_copies).
    SmallSend = 11,
    /// `send_readback_owned`.
    ReadbackSend = 12,
    /// `textures::send::mips_send`.
    MipsSend = 13,
    /// `texevents::take` (waiting/detiling unread texture uploads).
    TexTake = 14,
    /// `texture_drain` + `texevents::due` + `texevents::lingered`.
    TexDrain = 15,
    /// `sparse::send` (tile mapping updates).
    SparseSend = 16,
    CardBefore = 17,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute = 18,
    /// After the send: the ranges the flight declares, until the return.
    After = 19,
    /// A submission that is waited for: from its execute to the return.
    Sync = 20,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue = 21,
    /// `execute_late` around its submission: joining the line of flights.
    Join = 22,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most = 23,
    /// `land`: landed flights' lists reset and kept.
    Land = 24,
    /// `queue::release_held`, outside the submissions it makes.
    Release = 25,
    /// The title's present, outside the above.
    Present = 26,
    /// The title's queue `Signal`.
    Signal = 27,
    /// The title's queue `Wait`.
    Wait = 28,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait = 29,
}

const PLACES: usize = 30;

/// Every `Place`, in discriminant order (index = `place as usize`).
const ALL: [Place; PLACES] = [
    Place::Lock,
    Place::Plan,
    Place::Blocked,
    Place::Sweep,
    Place::Begin,
    Place::AskOnce,
    Place::Steps,
    Place::Preludes,
    Place::Flush,
    Place::Snapshots,
    Place::HeapFeedSend,
    Place::SmallSend,
    Place::ReadbackSend,
    Place::MipsSend,
    Place::TexTake,
    Place::TexDrain,
    Place::SparseSend,
    Place::CardBefore,
    Place::Execute,
    Place::After,
    Place::Sync,
    Place::Queue,
    Place::Join,
    Place::Most,
    Place::Land,
    Place::Release,
    Place::Present,
    Place::Signal,
    Place::Wait,
    Place::FrameWait,
];

fn name(place: Place) -> &'static str {
    match place {
        Place::Lock => "lock",
        Place::Plan => "plan",
        Place::Blocked => "blocked",
        Place::Sweep => "sweep",
        Place::Begin => "begin",
        Place::AskOnce => "ask_once",
        Place::Steps => "steps",
        Place::Preludes => "preludes",
        Place::Flush => "flush",
        Place::Snapshots => "snapshots",
        Place::HeapFeedSend => "heapfeed_send",
        Place::SmallSend => "small_send",
        Place::ReadbackSend => "readback_send",
        Place::MipsSend => "mips_send",
        Place::TexTake => "tex_take",
        Place::TexDrain => "tex_drain",
        Place::SparseSend => "sparse_send",
        Place::CardBefore => "card_before",
        Place::Execute => "execute",
        Place::After => "after",
        Place::Sync => "sync",
        Place::Queue => "queue",
        Place::Join => "join",
        Place::Most => "most",
        Place::Land => "land",
        Place::Release => "release",
        Place::Present => "present",
        Place::Signal => "signal",
        Place::Wait => "wait",
        Place::FrameWait => "frame_wait",
    }
}
static STAGE_US: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
static STAGE_CALLS: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];

/// Our swap chain Present calls with frame generation since the last line,
/// and of them those under [`CLOSE_PRESENT`] after the one before (#5697's
/// measure for the pacer's even spacing).
static PRESENT_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Two Presents closer than this share one refresh of a 60 Hz display, so
/// one of the two pictures is not shown for a refresh of its own.
const CLOSE_PRESENT: std::time::Duration = std::time::Duration::from_millis(4);

/// Whether a Present at `at` came close after the one at `last`.
fn close_present(last: Instant, at: Instant) -> bool {
    at.saturating_duration_since(last) < CLOSE_PRESENT
}

/// With `LARP_CARD_TIMES`: frame generation called its swap chain's Present
/// at `at` (on the title's thread or the pacer's).
pub(crate) fn present_called(at: Instant) {
    if !crate::cardzones::times() {
        return;
    }
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(at);
    PRESENT_CALLS[0].fetch_add(1, Ordering::Relaxed);
    if last.is_some_and(|last| close_present(last, at)) {
        PRESENT_CALLS[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
    /// With `LARP_CARD_TIMES=1`: the currently timed stage `(Place as usize, started)`.
    static TIMED: Cell<Option<(usize, Instant)>> = const { Cell::new(None) };
}

fn finish_timed(slot: Option<(usize, Instant)>, now: Instant) {
    if let Some((idx, started)) = slot {
        STAGE_US[idx].fetch_add(
            now.duration_since(started).as_micros() as u64,
            Ordering::Relaxed,
        );
        STAGE_CALLS[idx].fetch_add(1, Ordering::Relaxed);
    }
}

/// Logs per-stage CPU time on the submitting thread when `LARP_CARD_TIMES=1`.
pub(crate) fn report(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let mut rows: Vec<(f64, f64, &'static str)> = Vec::new();
    for &place in &ALL {
        let i = place as usize;
        let us = STAGE_US[i].swap(0, Ordering::Relaxed);
        let calls = STAGE_CALLS[i].swap(0, Ordering::Relaxed);
        let ms = us as f64 / (frames * 1000.0);
        if ms >= 0.005 {
            rows.push((ms, calls as f64 / frames, name(place)));
        }
    }
    let [fg_calls, fg_close] = PRESENT_CALLS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64);
    let splits = crate::queues::splits_line(frames);
    if rows.is_empty() {
        if fg_calls > 0.0 {
            tracing::info!(
                "frame generation's Presents {:.2} a frame, {:.1} % of them under 4 ms after the one before (LARP_CARD_TIMES); {splits}",
                fg_calls / frames,
                100.0 * fg_close / fg_calls
            );
        } else if !splits.is_empty() {
            tracing::info!("{splits}");
        }
        return;
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let parts: Vec<String> = rows
        .iter()
        .map(|(ms, n, name)| format!("{name} {ms:.3} ({n:.1})"))
        .collect();
    tracing::info!(
        "the submitting thread by stage (LARP_CARD_TIMES), per frame over {frames:.0} frames as ms (calls): {}{}{}",
        parts.join("; "),
        if fg_calls > 0.0 {
            format!(
                "; frame generation's Presents {:.2} a frame, {:.1} % of them under 4 ms after the one before",
                fg_calls / frames,
                100.0 * fg_close / fg_calls
            )
        } else {
            String::new()
        },
        if splits.is_empty() {
            String::new()
        } else {
            format!("; {splits}")
        }
    );
}

fn of(place: Place) -> Zone {
    use luna_tracy::location as at;
    if !luna_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::HeapFeedSend => at!("submit: heapfeed_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::ReadbackSend => at!("submit: readback_send"),
        Place::MipsSend => at!("submit: mips_send"),
        Place::TexTake => at!("submit: tex_take"),
        Place::TexDrain => at!("submit: tex_drain"),
        Place::SparseSend => at!("submit: sparse_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 512 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    outer_timed: Option<(usize, Instant)>,
    /// This guard started timing its own place (no outer stage was
    /// timing): its Drop finishes whatever `to()` last set, restoring
    /// nothing. Without it Join/Land episodes were never measured.
    started: bool,
    track_timing: bool,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let (zone, outer) = if luna_tracy::ON {
        (Some(of(place)), STAGE.with(|s| s.take()))
    } else {
        (None, None)
    };
    let track_timing = crate::cardzones::times();
    let mut started = false;
    let outer_timed = if track_timing {
        // Pause outer stage's wall time while inside a nested place (we only
        // count active stages cleanly, not double-counting outer).
        let now = Instant::now();
        let prev = TIMED.with(|t| t.replace(None));
        finish_timed(prev, now);
        match prev {
            Some((i, _)) => Some((i, now)),
            None => {
                TIMED.with(|t| t.set(Some((place as usize, now))));
                started = true;
                None
            }
        }
    } else {
        None
    };
    Opened {
        zone,
        outer,
        outer_timed,
        started,
        track_timing,
    }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let (zone, outer) = if luna_tracy::ON {
        (
            Some(luna_tracy::zone!("submission")),
            STAGE.with(|s| s.replace(Some(of(Place::Lock)))),
        )
    } else {
        (None, None)
    };
    let track_timing = crate::cardzones::times();
    let outer_timed = if track_timing {
        let now = Instant::now();
        let prev = TIMED.with(|t| t.replace(Some((Place::Lock as usize, now))));
        finish_timed(prev, now);
        prev.map(|(i, _)| (i, now))
    } else {
        None
    };
    Opened {
        zone,
        outer,
        outer_timed,
        started: false,
        track_timing,
    }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if self.track_timing {
            let now = Instant::now();
            if self.started {
                finish_timed(TIMED.with(|t| t.take()), now);
            } else {
                let restore = self.outer_timed.take().map(|(i, _)| (i, now));
                finish_timed(TIMED.with(|t| t.replace(restore)), now);
            }
        }
        if !luna_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        let _ended = STAGE.with(|s| s.take());
        let _ended_zone = self.zone.take();
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if crate::cardzones::times() {
        let now = Instant::now();
        let prev = TIMED.with(|t| t.replace(Some((place as usize, now))));
        finish_timed(prev, now);
    }
    if !luna_tracy::ON {
        return;
    }
    let _ended = STAGE.with(|s| s.take());
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use luna_tracy::location as at;
    if !luna_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enter_with_inner_stage_clears_timed_on_drop() {
        // Simulate an active `enter(Place::Join)` + `to(Place::Most)` pair with
        // timing enabled directly on the guard, and confirm `Drop` finishes
        // `Most` and leaves thread-local `TIMED` empty (no leak into idle gaps).
        TIMED.with(|t| t.set(None));
        let before = STAGE_CALLS[Place::Most as usize].load(Ordering::Relaxed);
        {
            let _guard = Opened {
                zone: None,
                outer: None,
                outer_timed: None,
                started: true,
                track_timing: true,
            };
            TIMED.with(|t| t.set(Some((Place::Most as usize, Instant::now()))));
        }
        assert!(
            TIMED.with(|t| t.get()).is_none(),
            "TIMED must be cleared on guard drop"
        );
        assert_eq!(
            STAGE_CALLS[Place::Most as usize].load(Ordering::Relaxed),
            before + 1,
            "inner stage started inside enter() must be closed on drop"
        );
    }

    #[test]
    fn presents_under_4_ms_apart_are_close() {
        let t = Instant::now();
        assert!(close_present(t, t));
        assert!(close_present(
            t,
            t + std::time::Duration::from_micros(3_999)
        ));
        assert!(!close_present(t, t + std::time::Duration::from_millis(4)));
        assert!(!close_present(t, t + std::time::Duration::from_millis(17)));
        // Out of order (two threads): not counted as apart.
        assert!(close_present(t + std::time::Duration::from_millis(5), t));
    }

    #[test]
    fn every_place_is_named_once_in_discriminant_order() {
        assert_eq!(ALL.len(), PLACES);
        let mut seen = [false; PLACES];
        let mut previous: Option<usize> = None;
        let mut names: Vec<&str> = Vec::new();
        for &place in &ALL {
            let at = place as usize;
            assert!(!seen[at], "duplicate place {at}");
            seen[at] = true;
            if let Some(prev) = previous {
                assert!(at > prev, "ALL out of discriminant order");
            }
            previous = Some(at);
            names.push(name(place));
        }
        assert!(seen.iter().all(|&s| s), "ALL is not a permutation of Place");
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), PLACES, "place names must be distinct");
    }
}
