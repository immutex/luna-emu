//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::LockOrPoison as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
/// Frames begun: origin waits that ended, by tick or by time-out (the title
/// polls the origin with token-on-time-out and may never block to a tick, so
/// this must count polls too — retirement, mip trim and slot recycling all
/// read it as their clock; freezing it froze recycling entirely).
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock_or_poison()
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    tracing::info!(?interval, "frame interval: asked by the title");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (origin waits that ended, by tick or by time-out).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// Frame waits in flight now, began while another was, the most at once,
/// and in all since the last report (`LARP_CARD_TIMES` only, through
/// [`InflightGuard`]): overlapping waits steal each other's ticks.
static INFLIGHT: AtomicU64 = AtomicU64::new(0);
static OVERLAP: AtomicU64 = AtomicU64::new(0);
static MAX: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);

/// A frame wait in flight ([`InflightGuard::start`]), counted until dropped.
pub(crate) struct InflightGuard {
    active: bool,
}

impl InflightGuard {
    /// Counts this wait from `active` (the caller passes
    /// `crate::cardzones::times()`); `kind` is the seam the wait passes
    /// its event kind through. Inactive guards count nothing.
    pub(crate) fn start(kind: u32, active: bool) -> InflightGuard {
        let _ = kind;
        if !active {
            return InflightGuard { active: false };
        }
        let now = INFLIGHT.fetch_add(1, Ordering::Relaxed) + 1;
        MAX.fetch_max(now, Ordering::Relaxed);
        WAITS.fetch_add(1, Ordering::Relaxed);
        if now > 1 {
            OVERLAP.fetch_add(1, Ordering::Relaxed);
        }
        InflightGuard { active: true }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if self.active {
            INFLIGHT.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// The overlap counts since the last line, resetting them; `None` where
/// no wait was counted.
pub(crate) fn overlap_line() -> Option<String> {
    let waits = WAITS.swap(0, Ordering::Relaxed);
    let overlap = OVERLAP.swap(0, Ordering::Relaxed);
    let max = MAX.swap(0, Ordering::Relaxed);
    (waits > 0).then(|| {
        format!(
            "frame waits (LARP_CARD_TIMES): {waits} since the last line, {overlap} of them began while another wait was in flight, at most {max} in flight at once"
        )
    })
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval_ns + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval,
    )
}
/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    luna_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let _inflight = InflightGuard::start(kind, crate::cardzones::times());
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    if limit >= wait && tick > last(kind).load(Ordering::Relaxed) + 1 {
        tick -= 1;
        wait = Duration::ZERO;
    }
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let hr = if wait > limit {
        if !limit.is_zero() {
            std::thread::sleep(limit);
        }
        TIMEOUT
    } else {
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames begun (consecutive), polls included: the
        // title's own frame loop is poll-driven, and `current()` is the
        // frame clock slot recycling and eviction ages read.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        luna_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title polls the origin with token-on-time-out and may never block
    /// to a tick: polls hand out consecutive tokens *and* advance the frame
    /// clock `current()` reads (slot recycling, mip trim and eviction ages
    /// all key on it — a tick-only clock froze at 0 and starved recycling).
    #[test]
    fn timeout_tokens_advance_the_frame_clock() {
        let before = current();
        let mut tokens = Vec::new();
        for _ in 0..3 {
            let mut token = 0u64;
            assert_eq!(
                wait(
                    std::ptr::null(),
                    ORIGIN,
                    0,
                    std::ptr::null(),
                    TOKEN_ON_TIMEOUT,
                    &mut token
                ),
                TIMEOUT
            );
            tokens.push(token);
        }
        assert!(tokens.windows(2).all(|w| w[1] == w[0] + 1), "{tokens:?}");
        assert_eq!(current(), before + 3, "each poll begins a frame");
        let mut token = 0u64;
        assert_eq!(
            wait(
                std::ptr::null(),
                ORIGIN,
                5_000,
                std::ptr::null(),
                0,
                &mut token
            ),
            S_OK
        );
        assert_eq!(current(), before + 4);
    }

    #[test]
    fn inflight_guard_counts_overlap_max_and_inactive_waits() {
        let (inflight0, waits0, overlap0) = (
            INFLIGHT.load(Ordering::Relaxed),
            WAITS.load(Ordering::Relaxed),
            OVERLAP.load(Ordering::Relaxed),
        );
        let first = InflightGuard::start(ORIGIN, true);
        let second = InflightGuard::start(2, true);
        assert_eq!(INFLIGHT.load(Ordering::Relaxed), inflight0 + 2);
        assert_eq!(WAITS.load(Ordering::Relaxed), waits0 + 2);
        assert_eq!(OVERLAP.load(Ordering::Relaxed), overlap0 + 1);
        assert!(MAX.load(Ordering::Relaxed) >= 2);

        let inactive = InflightGuard::start(1, false);
        assert_eq!(INFLIGHT.load(Ordering::Relaxed), inflight0 + 2);
        assert_eq!(WAITS.load(Ordering::Relaxed), waits0 + 2);

        drop(second);
        assert_eq!(INFLIGHT.load(Ordering::Relaxed), inflight0 + 1);
        drop(inactive);
        drop(first);
        assert_eq!(INFLIGHT.load(Ordering::Relaxed), inflight0);
    }
}
