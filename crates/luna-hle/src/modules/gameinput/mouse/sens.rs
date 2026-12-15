use super::binds::*;
use super::look::*;
use super::mode::*;
use super::state::*;
use super::store::*;
use super::*;

pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

pub(crate) fn discard_motion() {
    RAW_DELTA.clear();
    WHEEL_NOTCHES.clear();
    // F10 / other blocked input stops calling `mnk_pad`, which is what
    // otherwise clears this. Leave it set and the F10 Controls row (and
    // `[` / `]` adjustment) would read the ADS-scaled sensitivity.
    ARMED_AIMING.store(false, Ordering::Relaxed);
    crate::mousehook::clear_motion();
    reset_look_filter();
}

/// The saved look sensitivity (`controls.ini` `sensitivity`, `LARP_MOUSE_SENS`;
/// 1.0 by default). Used by F10 Controls and the `[` / `]` adjustment; this is
/// never multiplied by `ads_sensitivity`.
pub fn look_sensitivity() -> f32 {
    let _ = load_config();
    f32::from_bits(SENS_BITS.load(Ordering::Relaxed)).max(0.01)
}

/// Runtime camera look: `look_sensitivity()` times `ads_sensitivity` while
/// aiming a weapon. Used by `mnk_pad` and the direct mouse camera.
/// Checks live mouse RMB release immediately when RMB is the hard aim trigger
/// so ADS sensitivity does not lag by up to 8 ms after releasing right-click.
pub fn camera_look_sensitivity() -> f32 {
    let mut aiming = ARMED_AIMING.load(Ordering::Relaxed);
    if aiming && CAPTURED.load(Ordering::Relaxed) {
        let cfg = load_config();
        if !super::eval::is_mouse_vk(cfg.left_trigger_vk)
            && cfg.left_trigger_vk == 0
            && (MOUSE_BUTTONS.held_live() & MB_RIGHT) == 0
        {
            aiming = false;
        }
    }
    effective_look_sensitivity(look_sensitivity(), ads_multiplier(), aiming)
}

/// `base`, times `ads_mult` while aiming a weapon (`ads_sensitivity`).
pub(super) fn effective_look_sensitivity(base: f32, ads_mult: f32, armed_aiming: bool) -> f32 {
    if armed_aiming {
        (base * ads_mult).max(0.01)
    } else {
        base.max(0.01)
    }
}

pub(super) fn ads_multiplier() -> f32 {
    match ADS_SENS_BITS.load(Ordering::Relaxed) {
        0 => 1.0,
        bits => f32::from_bits(bits).clamp(0.1, 2.0),
    }
}

/// Whether the weapon-aware extras (`lmb_melee`, `ads_sensitivity`) want the
/// equipped weapon read (`crate::vehicle::install`).
pub fn weapon_read_wanted() -> bool {
    let _ = load_config();
    LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0
}

/// On foot and unarmed (and not aiming with LT), LMB also presses X (melee)
/// when `lmb_melee` is on. Unknown weapon state: nothing, so hip fire never
/// reloads; suppressing while aiming also prevents scripted weapon handoffs
/// from injecting `X` (melee / cancel) on `RMB + LMB`.
pub(super) fn apply_lmb_melee(
    on_foot: bool,
    wheel_open: bool,
    aiming: bool,
    mb: u32,
    enabled: bool,
    unarmed: Option<bool>,
    buttons: &mut u32,
) {
    if enabled && on_foot && !wheel_open && !aiming && mb & MB_LEFT != 0 && unarmed == Some(true) {
        *buttons |= X;
    }
}

/// The left stick shortened to `scale` (its direction kept) while walking.
pub(super) fn walk_stick(x: f32, y: f32, scale: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len <= 0.001 {
        return (x, y);
    }
    (x / len * scale, y / len * scale)
}

/// Vehicle camera auto-center mode (`vehicle_auto_center`, `LARP_VEHICLE_AUTO_CENTER`).
pub fn vehicle_auto_center_mode() -> AutoCenterMode {
    let _ = load_config();
    AutoCenterMode::from_u8(VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed))
}

/// Whether the title's vehicle camera auto-center is enabled (`on` or `auto`).
pub fn vehicle_auto_center() -> bool {
    vehicle_auto_center_mode() != AutoCenterMode::Off
}

/// Whether keyboard driving is asked for (`keyboard_driving`,
/// `LARP_KEYBOARD_DRIVING`; on by default in Classic PC). `crate::vehicle::keyboard_driving`
/// says whether it is on.
pub fn keyboard_driving_wanted() -> bool {
    let _ = load_config();
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Whether any pilot-seat flight key is bound (`flight_*` / `flight_gear`):
/// `crate::vehicle` then reads where the player sits.
pub fn flight_keys_wanted() -> bool {
    mnk_enabled() && load_config().flight.any()
}

/// Whether the mouse's vertical look is inverted (`invert_y`).
pub fn look_invert_y() -> bool {
    let _ = load_config();
    INVERT_Y.load(Ordering::Relaxed)
}
