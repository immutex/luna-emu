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

/// Sticky positional virtual stick for the radial weapon / equipment / radio
/// wheel (`HUD_QUICK_SELECT`). Unlike [`smooth_mouse_stick`], it holds its
/// chosen slice when the mouse stops moving, ignores `invert_y`, and discards
/// stale pre-open camera motion on the opening edge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct RadialWheelStick {
    pub(super) active: bool,
    pub(super) pos: (f32, f32),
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

    /// Advances the radial wheel virtual stick for one poll.
    /// - When `open` transitions `false -> true`, starts cleanly centered and
    ///   discards pre-open camera motion `(dx, dy)` so the highlight never
    ///   jumps to whatever direction the camera was turning.
    /// - While `open` stays `true`, integrates raw mouse motion onto the unit
    ///   circle (never Y-inverted) and holds the highlighted slice when idle.
    /// - When `open` becomes `false`, resets to center and returns `None`.
    pub(super) fn advance(&mut self, open: bool, dx: f32, dy: f32) -> Option<(f32, f32)> {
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
    }
}

pub(super) static RADIAL_WHEEL: Mutex<RadialWheelStick> = Mutex::new(RadialWheelStick {
    active: false,
    pos: (0.0, 0.0),
});

pub(super) fn drag_range() -> f32 {
    match DRAG_RANGE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_DRAG_RANGE,
        bits => f32::from_bits(bits),
    }
}
