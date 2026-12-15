use super::binds::*;
use super::store::*;
use super::*;

/// The keys mouse & keyboard binds to each gamepad control (`controls.ini`,
/// or the defaults), first choice first: what the key-cap prompts show
/// (`luna_game::prompts::use_bound_keys`). Right-stick directions include the
/// keyboard fallback as well as mouse look.
pub fn bound_keys() -> Vec<(luna_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    bound_keys_of(&cfg)
}

/// The keys mouse & keyboard binds to each gamepad control while actively
/// driving with `keyboard_driving = 1` (`luna_game::prompts::use_bound_keys_driving`),
/// matching `eval_buttons` and `apply_driving_overrides`:
/// - `handbrake_vk` (default `Space`) moves onto `A` and is excluded from `X`,
/// - `headlights_vks` (default `H`) leads `X`,
/// - `horn_vks` (default `E`) leads `LeftStick`,
/// - `radio_vks` (default `Q`) leads `Left`,
/// - `move_up` / `move_down` (`W` / `S`) lead `RightTrigger` / `LeftTrigger`,
/// - `LMB` leads `RightShoulder` (drive-by fire),
/// - `Shift` / `Ctrl` lean on `LeftStickUp` / `LeftStickDown`.
pub fn bound_keys_driving() -> Vec<(luna_core::pad::PadControl, Vec<u8>)> {
    let cfg = load_config();
    bound_keys_driving_of(&cfg)
}

pub(super) fn bound_keys_driving_of(cfg: &Bindings) -> Vec<(luna_core::pad::PadControl, Vec<u8>)> {
    use luna_core::pad::PadControl as C;
    const VK_LBUTTON: u8 = 0x01;
    const VK_MBUTTON: u8 = 0x04;
    const VK_XBUTTON1: u8 = 0x05;
    const VK_XBUTTON2: u8 = 0x06;
    const VK_SHIFT: u8 = 0x10;
    const VK_CONTROL: u8 = 0x11;

    let stolen = |vk: u8| {
        matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3)
            || (cfg.handbrake_vk != 0 && vk == cfg.handbrake_vk)
            || cfg.horn_vks.contains(&vk)
            || cfg.radio_vks.contains(&vk)
            || cfg.headlights_vks.contains(&vk)
    };
    let keys = |bit: u32| -> Vec<u8> {
        let mut found: Vec<u8> = Vec::new();
        for &(vk, bound) in &cfg.buttons {
            if bound == bit && !stolen(vk) && !found.contains(&vk) {
                found.push(vk);
            }
        }
        found
    };
    let then = |mut first: Vec<u8>, more: &[u8]| -> Vec<u8> {
        for &vk in more {
            if vk != 0 && !first.contains(&vk) {
                first.push(vk);
            }
        }
        first
    };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || (cfg.handbrake_vk != 0 && cfg.handbrake_vk == vk)
            || cfg.walk_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || cfg.horn_vks.contains(&vk)
            || cfg.radio_vks.contains(&vk)
            || cfg.headlights_vks.contains(&vk)
            || [
                &cfg.right_stick_up,
                &cfg.right_stick_down,
                &cfg.right_stick_left,
                &cfg.right_stick_right,
            ]
            .iter()
            .any(|vks| vks.contains(&vk))
    };
    let then_mouse = |first: Vec<u8>, vk: u8| -> Vec<u8> {
        if mouse_claimed(vk) {
            first
        } else {
            then(first, &[vk])
        }
    };

    let a_keys = if cfg.handbrake_vk != 0 {
        then(vec![cfg.handbrake_vk], &keys(A))
    } else {
        keys(A)
    };
    let x_keys = then(cfg.headlights_vks.clone(), &keys(X));
    let ls_keys = then(cfg.horn_vks.clone(), &keys(LEFT_STICK));
    let left_keys = then(cfg.radio_vks.clone(), &keys(LEFT));
    let rb_keys = then_mouse(then(vec![VK_LBUTTON], &keys(RIGHT_SHOULDER)), VK_XBUTTON2);

    vec![
        (C::Menu, keys(MENU)),
        (C::View, keys(VIEW)),
        (C::A, a_keys),
        (C::B, keys(B)),
        (C::X, x_keys),
        (C::Y, keys(Y)),
        (C::Up, keys(UP)),
        (C::Down, keys(DOWN)),
        (C::Left, left_keys),
        (C::Right, keys(RIGHT)),
        (
            C::LeftShoulder,
            then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1),
        ),
        (C::RightShoulder, rb_keys),
        (C::LeftStick, ls_keys),
        (C::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        (
            C::LeftTrigger,
            then(cfg.move_down.clone(), &[cfg.left_trigger_vk]),
        ),
        (
            C::RightTrigger,
            then(cfg.move_up.clone(), &[cfg.right_trigger_vk]),
        ),
        (C::RightStickUp, cfg.right_stick_up.clone()),
        (C::RightStickDown, cfg.right_stick_down.clone()),
        (C::RightStickLeft, cfg.right_stick_left.clone()),
        (C::RightStickRight, cfg.right_stick_right.clone()),
        (C::LeftStickUp, vec![VK_SHIFT]),
        (C::LeftStickDown, vec![VK_CONTROL]),
        (C::LeftStickLeft, cfg.move_left.clone()),
        (C::LeftStickRight, cfg.move_right.clone()),
    ]
}

pub(super) fn bound_keys_of(cfg: &Bindings) -> Vec<(luna_core::pad::PadControl, Vec<u8>)> {
    use luna_core::pad::PadControl as C;
    // Virtual keys of the mouse buttons, as `prompts::key_label` names them.
    const VK_LBUTTON: u8 = 0x01;
    const VK_RBUTTON: u8 = 0x02;
    const VK_MBUTTON: u8 = 0x04;
    const VK_XBUTTON1: u8 = 0x05;
    const VK_XBUTTON2: u8 = 0x06;

    // In the order `load_config` binds them, which puts a control's named
    // action (sprint, enter_vehicle, interact, ...) before its extra keys.
    let keys = |bit: u32| -> Vec<u8> {
        let mut found: Vec<u8> = Vec::new();
        for &(vk, bound) in &cfg.buttons {
            if bound == bit && !found.contains(&vk) {
                found.push(vk);
            }
        }
        found
    };
    let then = |mut first: Vec<u8>, more: &[u8]| -> Vec<u8> {
        for &vk in more {
            if vk != 0 && !first.contains(&vk) {
                first.push(vk);
            }
        }
        first
    };
    let mouse_claimed = |vk: u8| {
        cfg.buttons.iter().any(|&(k, _)| k == vk)
            || cfg.focus_vks.contains(&vk)
            || cfg.walk_vks.contains(&vk)
            || cfg.left_drag_vks.contains(&vk)
            || cfg.right_drag_vks.contains(&vk)
            || cfg.left_trigger_vk == vk
            || cfg.right_trigger_vk == vk
            || [
                &cfg.right_stick_up,
                &cfg.right_stick_down,
                &cfg.right_stick_left,
                &cfg.right_stick_right,
            ]
            .iter()
            .any(|vks| vks.contains(&vk))
    };
    let then_mouse = |first: Vec<u8>, vk: u8| -> Vec<u8> {
        if mouse_claimed(vk) {
            first
        } else {
            then(first, &[vk])
        }
    };
    vec![
        (C::Menu, keys(MENU)),
        (C::View, keys(VIEW)),
        (C::A, keys(A)),
        (C::B, keys(B)),
        (C::X, keys(X)),
        (C::Y, keys(Y)),
        (C::Up, keys(UP)),
        (C::Down, keys(DOWN)),
        (C::Left, keys(LEFT)),
        (C::Right, keys(RIGHT)),
        (
            C::LeftShoulder,
            then_mouse(keys(LEFT_SHOULDER), VK_XBUTTON1),
        ),
        (
            C::RightShoulder,
            then_mouse(keys(RIGHT_SHOULDER), VK_XBUTTON2),
        ),
        (C::LeftStick, keys(LEFT_STICK)),
        (C::RightStick, then_mouse(keys(RIGHT_STICK), VK_MBUTTON)),
        // The mouse buttons are the triggers first (`mnk_pad`): aim and shoot.
        (
            C::LeftTrigger,
            then(vec![VK_RBUTTON], &[cfg.left_trigger_vk]),
        ),
        (
            C::RightTrigger,
            then(vec![VK_LBUTTON], &[cfg.right_trigger_vk]),
        ),
        (C::RightStickUp, cfg.right_stick_up.clone()),
        (C::RightStickDown, cfg.right_stick_down.clone()),
        (C::RightStickLeft, cfg.right_stick_left.clone()),
        (C::RightStickRight, cfg.right_stick_right.clone()),
        (C::LeftStickUp, cfg.move_up.clone()),
        (C::LeftStickDown, cfg.move_down.clone()),
        (C::LeftStickLeft, cfg.move_left.clone()),
        (C::LeftStickRight, cfg.move_right.clone()),
    ]
}
