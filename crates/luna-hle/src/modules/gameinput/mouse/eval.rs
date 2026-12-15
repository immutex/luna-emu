use super::binds::*;
use super::ini::*;
use super::*;

pub(super) fn bound_vk_held(keys: &[KeyState], mb: u32, vk: u8) -> bool {
    match vk {
        0x01 => mb & MB_LEFT != 0,
        0x02 => mb & MB_RIGHT != 0,
        0x04 => mb & MB_MIDDLE != 0,
        0x05 => mb & MB_X1 != 0,
        0x06 => mb & MB_X2 != 0,
        _ => key_held(keys, vk),
    }
}

pub(super) fn any_bound_vk_held(keys: &[KeyState], mb: u32, vks: &[u8]) -> bool {
    vks.iter().any(|&vk| bound_vk_held(keys, mb, vk))
}

/// Whether `vk` names a mouse button (Mouse1..Mouse5), not a keyboard key.
pub(super) fn is_mouse_vk(vk: u8) -> bool {
    matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06)
}

/// `F5` temporarily overrides `keyboard_driving` back to on-foot bindings
/// (useful in scripted vehicle seats where the game expects normal prompts).
pub(super) static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);

pub(super) fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 {
        (x / len, y / len)
    } else {
        (x, y)
    }
}

/// Shift / Ctrl (either side): the lean keys at the wheel.
fn is_lean_key(vk: u8) -> bool {
    matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3)
}

/// A key (or mouse button) bound to LB, the weapon / item wheel, is held.
pub(super) fn lb_key_held(cfg: &Bindings, keys: &[KeyState], mb: u32) -> bool {
    cfg.buttons
        .iter()
        .any(|&(vk, bit)| bit == LEFT_SHOULDER && bound_vk_held(keys, mb, vk))
}

pub(super) fn eval_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    driving: bool,
    cinematic: bool,
    direct_active: bool,
) -> u32 {
    // Horn / radio / headlights keys act only at the wheel; their on-foot action stays on foot.
    // While the weapon / item wheel key (LB, Tab) is held they keep their on-foot action
    // there too: the wheel's "next panel" prompt is RB (Q), which the radio key would
    // otherwise turn into D-pad Left, so Tab + Q could not switch panels on a bike or in a car.
    let in_vehicle = driving && !lb_key_held(cfg, keys, mb);
    // At the wheel Shift / Ctrl lean, and the configurable handbrake key (default
    // Space) acts as Xbox A handbrake instead of its on-foot binding — yielding
    // back to its on-foot binding (Xbox X) in Cinematic Camera so holding Space
    // enables/disables Auto Drive as prompted on screen.
    // In Cinematic Camera and the title's other non-gameplay vehicle cameras
    // (body / mod shop menus) Shift / Ctrl keep their on-foot bindings too, so
    // Classic PC Ctrl is B (back / exit) there (#3227, #3449; from #3247 by guhttps).
    let lean_key = is_lean_key;
    let lean_active = driving && !cinematic;
    let handbrake_active = lean_active && cfg.handbrake_vk != 0;
    let mut buttons = cfg
        .buttons
        .iter()
        .filter(|&&(vk, _)| {
            !(lean_active && lean_key(vk))
                && !(handbrake_active && vk == cfg.handbrake_vk)
                // Horn / radio keys do that, not their on-foot action, at the wheel.
                && !(in_vehicle
                    && (cfg.horn_vks.contains(&vk)
                        || cfg.radio_vks.contains(&vk)
                        || cfg.headlights_vks.contains(&vk)))
                && bound_vk_held(keys, mb, vk)
        })
        .fold(0u32, |all, &(_, bit)| all | bit);
    if in_vehicle {
        if any_bound_vk_held(keys, mb, &cfg.horn_vks) {
            buttons |= LEFT_STICK;
        }
        // D-pad Left is radio on foot and the indicator / vehicle menu at the wheel.
        if any_bound_vk_held(keys, mb, &cfg.radio_vks) {
            buttons |= LEFT;
        }
        if any_bound_vk_held(keys, mb, &cfg.headlights_vks) {
            buttons |= X;
        }
    }
    if handbrake_active && bound_vk_held(keys, mb, cfg.handbrake_vk) {
        buttons |= A;
    }

    if cfg
        .focus_vks
        .iter()
        .copied()
        .any(|vk| bound_vk_held(keys, mb, vk))
    {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || (handbrake_active && cfg.handbrake_vk == vk)
            || (direct_active && cfg.right_stick_mouse_vk == vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.walk_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
            || [
                &cfg.right_stick_up,
                &cfg.right_stick_down,
                &cfg.right_stick_left,
                &cfg.right_stick_right,
            ]
            .iter()
            .any(|vks| vks.contains(&vk))
            || (in_vehicle
                && (cfg.horn_vks.contains(&vk)
                    || cfg.radio_vks.contains(&vk)
                    || cfg.headlights_vks.contains(&vk)))
    };
    if mb & MB_MIDDLE != 0 && !mouse_claimed(0x04) {
        buttons |= RIGHT_STICK;
    }
    if mb & MB_X1 != 0 && !mouse_claimed(0x05) {
        buttons |= LEFT_SHOULDER;
    }
    if mb & MB_X2 != 0 && !mouse_claimed(0x06) {
        buttons |= RIGHT_SHOULDER;
    }
    buttons
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_driving_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    radial_wheel_active: bool,
    cinematic: bool,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_y: &mut f32,
) {
    let on = |vk: u8| -> f32 { if key_held(keys, vk) { 1.0 } else { 0.0 } };
    let on_any = |vks: &[u8]| -> f32 {
        if any_bound_vk_held(keys, mb, vks) {
            1.0
        } else {
            0.0
        }
    };
    // Move up / down are gas / brake, Shift / Ctrl lean, and the handbrake key
    // sends A (in `eval_buttons`). In normal driving, LMB fires RB without RMB
    // strobing the LB wheel; in Cinematic Camera, RMB / LMB stay LT / RT so
    // `SPEED 1 / 2 / 3 [RMB] [LMB]` prompts work directly alongside W / S.
    // While the radial wheel is open, leave the on-foot LT / RT triggers
    // (RMB / LMB) intact for cycling items inside a slot without letting W / S
    // latch the triggers or LMB fire RB.
    if !radial_wheel_active {
        if cinematic {
            *left_trigger = (*left_trigger).max(on_any(&cfg.move_down));
            *right_trigger = (*right_trigger).max(on_any(&cfg.move_up));
        } else {
            let trig_left: f32 = if bound_vk_held(keys, mb, cfg.left_trigger_vk) {
                1.0
            } else {
                0.0
            };
            let trig_right: f32 = if bound_vk_held(keys, mb, cfg.right_trigger_vk) {
                1.0
            } else {
                0.0
            };
            *left_trigger = trig_left.max(on_any(&cfg.move_down));
            *right_trigger = trig_right.max(on_any(&cfg.move_up));
            if (mb & MB_LEFT) != 0 {
                *buttons |= RIGHT_SHOULDER;
            }
        }
    }
    // Lean only with the gameplay camera; in a non-gameplay one the move keys
    // keep the left stick (menu up / down) and Shift / Ctrl their bindings.
    if !cinematic {
        *left_y = on(0x10) - on(0x11);
    }
}

/// In a vehicle passenger seat (being driven by an NPC or during scripted
/// rail-shooter sequences), vehicle fire uses `RB` (`RIGHT_SHOULDER`) while
/// turret / focus prompts may read `RT`. Unlike the driver's seat, `RT` is not
/// throttle for a passenger, so pressing `LMB` sends `RB` alongside `RT` while
/// the radial wheel is closed and `right_trigger_vk` is not bound to a mouse
/// button.
pub(super) fn apply_passenger_fire(
    cfg: &Bindings,
    mb: u32,
    radial_wheel_active: bool,
    buttons: &mut u32,
) {
    if !radial_wheel_active && !is_mouse_vk(cfg.right_trigger_vk) && (mb & MB_LEFT) != 0 {
        *buttons |= RIGHT_SHOULDER;
    }
}
