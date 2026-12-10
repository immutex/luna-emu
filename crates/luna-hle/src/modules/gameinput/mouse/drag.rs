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

pub(super) fn drag_range() -> f32 {
    match DRAG_RANGE_BITS.load(Ordering::Relaxed) {
        0 => DEFAULT_DRAG_RANGE,
        bits => f32::from_bits(bits),
    }
}
