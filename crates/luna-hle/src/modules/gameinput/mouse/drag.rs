use super::eval::*;
use super::*;

/// The game's stick dead zone, cleared radially for the puzzle drag (as the
/// mouse-look curve does) so a small drag already registers its direction.
pub(super) const DRAG_DEAD_ZONE: f32 = 0.24;
/// Drags shorter than this (stick units) stay centered.
pub(super) const DRAG_REST: f32 = 0.02;
pub(super) const DEFAULT_DRAG_RANGE: f32 = 400.0;

/// `stick_drag_range` / `LARP_STICK_DRAG_RANGE`: mouse counts from the center
/// to a full stick (400 by default: about half an inch at 800 DPI).
pub(super) static DRAG_RANGE_BITS: AtomicU32 = AtomicU32::new(0);
/// `flight_mouse` / `LARP_FLIGHT_MOUSE` (off by default): in the pilot's seat
/// (with flight keys bound) the mouse flies (pitch / roll on the left stick)
/// instead of turning the camera, like the classic PC "mouse control for flying".
pub(super) static FLIGHT_MOUSE: AtomicBool = AtomicBool::new(false);

/// Where the puzzle drag has put each stick (raw, before the dead-zone clear).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct DragSticks {
    pub(super) left: Option<(f32, f32)>,
    pub(super) right: Option<(f32, f32)>,
}

pub(super) static DRAG: Mutex<DragSticks> = Mutex::new(DragSticks {
    left: None,
    right: None,
});

/// The stick's place after `dx`, `dy` mouse counts: `range` counts make a
/// full stick, mouse up is stick up (unless `invert_y`), and it stays inside
/// the unit circle, so circling the mouse turns the stick round its rim.
pub(super) fn drag_step(
    pos: (f32, f32),
    dx: f32,
    dy: f32,
    range: f32,
    invert_y: bool,
) -> (f32, f32) {
    let y_sign = if invert_y { 1.0 } else { -1.0 };
    normalize_unit_circle(pos.0 + dx / range, pos.1 + dy * y_sign / range)
}

/// The stick a drag place gives the game: centered while short, else its
/// direction kept and its length lifted past the dead zone.
pub(super) fn drag_output(pos: (f32, f32)) -> (f32, f32) {
    let len = pos.0.hypot(pos.1);
    if len < DRAG_REST {
        return (0.0, 0.0);
    }
    let out = DRAG_DEAD_ZONE + (1.0 - DRAG_DEAD_ZONE) * len.min(1.0);
    (pos.0 / len * out, pos.1 / len * out)
}

/// Advances one stick's drag: held, it starts at the center and follows the
/// mouse; released, it is gone (the stick recenters).
pub(super) fn advance_drag(
    slot: &mut Option<(f32, f32)>,
    held: bool,
    dx: f32,
    dy: f32,
    range: f32,
    invert_y: bool,
) -> Option<(f32, f32)> {
    if !held {
        *slot = None;
        return None;
    }
    let pos = drag_step(slot.unwrap_or((0.0, 0.0)), dx, dy, range, invert_y);
    *slot = Some(pos);
    Some(drag_output(pos))
}

/// Mouse counts from center to the radial weapon / equipment / radio wheel
/// rim (~3–4 mm at 800 DPI). Intentionally independent of camera `sensitivity`
/// so low camera sensitivity (e.g. `0.20`) never makes the radial wheel sluggish.
pub(super) const RADIAL_WHEEL_RANGE: f32 = 120.0;
/// Small center rest zone (~10 counts at `RADIAL_WHEEL_RANGE`) so accidental
/// micro-jitter when opening the wheel does not select a random slot.
pub(super) const RADIAL_WHEEL_REST: f32 = 0.08;
/// Minimum stick magnitude once outside `RADIAL_WHEEL_REST` so a gentle flick
/// solidly clears the title's radial-wheel slot threshold and stays locked on
/// that slice when the mouse stops moving.
pub(super) const RADIAL_WHEEL_MIN_OUT: f32 = 0.55;

/// Hold duration (µs) after which holding the weapon wheel (`Tab` / `LB`) or
/// driving radio wheel (`Q`) activates mouse wheel selection even if the HUD
/// memory probe (`HUD_QUICK_SELECT`) has not reported visible yet (or does not
/// cover the radio wheel). Quick taps (< 100 ms) keep camera look untouched.
pub(super) const RADIAL_HOLD_DELAY_US: u64 = 100_000;
/// Short confirmation latch (µs) keeping the chosen radial slice active across
/// the `Tab`/`Q`-release edge (one game tick) when driven by key-hold so
/// releasing the wheel key never races with stick recentering.
pub(super) const RADIAL_RELEASE_LATCH_US: u64 = 35_000;

/// Sticky positional virtual stick for the radial weapon / equipment / radio
/// wheel (`HUD_QUICK_SELECT` or sustained `Tab`/radio key hold). Unlike
/// [`smooth_mouse_stick`], it holds its chosen slice when the mouse stops
/// moving, ignores `invert_y`, and discards stale pre-open camera motion on
/// the opening edge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct RadialWheelStick {
    pub(super) active: bool,
    pub(super) pos: (f32, f32),
    pub(super) hold_since_us: Option<u64>,
    pub(super) prev_hud_open: bool,
    pub(super) release_latch: Option<((f32, f32), u64)>,
}

impl RadialWheelStick {
    pub(super) fn output(pos: (f32, f32)) -> (f32, f32) {
        let len = pos.0.hypot(pos.1);
        if len < RADIAL_WHEEL_REST {
            return (0.0, 0.0);
        }
        let out = RADIAL_WHEEL_MIN_OUT + (1.0 - RADIAL_WHEEL_MIN_OUT) * len.min(1.0);
        (pos.0 / len * out, pos.1 / len * out)
    }

    /// Evaluates whether the radial wheel should own the mouse on this poll
    /// (from either the HUD probe `hud_open`, a sustained `key_held` of at
    /// least [`RADIAL_HOLD_DELAY_US`], or an active post-release confirmation
    /// latch) without yet consuming mouse deltas.
    pub(super) fn update_gate(
        &mut self,
        allowed: bool,
        hud_open: bool,
        key_held: bool,
        now_us: u64,
    ) -> (bool, bool) {
        if !allowed {
            self.active = false;
            self.pos = (0.0, 0.0);
            self.hold_since_us = None;
            self.prev_hud_open = false;
            self.release_latch = None;
            return (false, false);
        }
        if key_held {
            self.hold_since_us.get_or_insert(now_us);
        } else {
            self.hold_since_us = None;
        }
        let key_sustained = self
            .hold_since_us
            .is_some_and(|t| now_us.saturating_sub(t) >= RADIAL_HOLD_DELAY_US);
        let hud_just_closed = self.prev_hud_open && !hud_open;
        self.prev_hud_open = hud_open;

        let open = hud_open || key_sustained;
        if open {
            self.release_latch = None;
            return (true, !hud_open && key_sustained);
        }
        if hud_just_closed {
            // The game already closed `HUD_QUICK_SELECT`; cancel any latch
            // immediately so camera control resumes with zero drift.
            self.active = false;
            self.pos = (0.0, 0.0);
            self.release_latch = None;
            return (false, false);
        }
        if self.active {
            // Transitioning `key_sustained: true -> false` while `hud_open`
            // was false: latch any non-zero slice across one game tick so the
            // release edge confirms the highlighted weapon/radio station.
            let last = Self::output(self.pos);
            self.active = false;
            self.pos = (0.0, 0.0);
            if last != (0.0, 0.0) {
                self.release_latch = Some((last, now_us.saturating_add(RADIAL_RELEASE_LATCH_US)));
                return (true, true);
            }
            return (false, false);
        }
        if let Some((_, until)) = self.release_latch {
            if now_us <= until {
                return (true, true);
            }
            self.release_latch = None;
        }
        (false, false)
    }

    /// Advances the radial wheel virtual stick for one poll.
    /// - When `open` transitions `false -> true`, starts cleanly centered and
    ///   discards pre-open camera motion `(dx, dy)` so the highlight never
    ///   jumps to whatever direction the camera was turning.
    /// - While `open` stays `true`, integrates raw mouse motion onto the unit
    ///   circle (never Y-inverted) and holds the highlighted slice when idle.
    /// - While in the brief post-release latch (`release_latch.is_some()`),
    ///   returns the latched slice without integrating new mouse motion.
    pub(super) fn advance(&mut self, open: bool, dx: f32, dy: f32) -> Option<(f32, f32)> {
        if let Some((held, _)) = self.release_latch {
            return open.then_some(held);
        }
        if !open {
            self.active = false;
            self.pos = (0.0, 0.0);
            return None;
        }
        if !self.active {
            self.active = true;
            self.pos = (0.0, 0.0);
            return Some((0.0, 0.0));
        }
        self.pos = drag_step(self.pos, dx, dy, RADIAL_WHEEL_RANGE, false);
        Some(Self::output(self.pos))
    }

    /// Recenters the virtual stick (e.g. if keyboard right-stick `I/J/K/L` is
    /// used to override selection while the wheel is open).
    pub(super) fn recenter(&mut self) {
        self.pos = (0.0, 0.0);
        self.release_latch = None;
    }
}

pub(super) static RADIAL_WHEEL: Mutex<RadialWheelStick> = Mutex::new(RadialWheelStick {
    active: false,
    pos: (0.0, 0.0),
    hold_since_us: None,
    prev_hud_open: false,
    release_latch: None,
});

pub(super) fn drag_range() -> f32 {
    match DRAG_RANGE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_DRAG_RANGE,
        bits => f32::from_bits(bits),
    }
}
