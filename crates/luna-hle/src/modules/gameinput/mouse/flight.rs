use super::binds::*;
use super::drag::*;
use super::eval::*;
use super::ini::*;
use super::look::*;
use super::sens::*;
use super::state::*;
use super::store::*;
use super::*;

/// `eval_buttons` in the pilot's seat: keys bound to flying do that only.
pub(super) fn eval_flight_buttons(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    direct_active: bool,
) -> u32 {
    let mut free = Bindings {
        buttons: cfg
            .buttons
            .iter()
            .copied()
            .filter(|&(vk, _)| !cfg.flight.claims(vk))
            .collect(),
        focus_vks: cfg
            .focus_vks
            .iter()
            .copied()
            .filter(|&vk| !cfg.flight.claims(vk))
            .collect(),
        ..cfg.clone()
    };
    // A mouse button bound to flying does not also press its stand-in pad button.
    let mut mb_free = mb;
    for (vk, bit) in [(0x04, MB_MIDDLE), (0x05, MB_X1), (0x06, MB_X2)] {
        if cfg.flight.claims(vk) {
            mb_free &= !bit;
        }
    }
    free.walk_vks.clear();
    eval_buttons(&free, keys, mb_free, false, false, direct_active)
}

/// The pilot's-seat keys on the pad the game's aircraft read (RT / LT throttle
/// or climb / descend, X / B yaw, the left stick pitch and roll, RB fire, L3
/// the landing gear). Move keys that are not flight
/// keys still move the left stick; LMB / RMB stay RT / LT unless claimed by
/// a flight binding.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_flight_overrides(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    buttons: &mut u32,
    left_trigger: &mut f32,
    right_trigger: &mut f32,
    left_x: &mut f32,
    left_y: &mut f32,
) {
    let f = &cfg.flight;
    let held = |vks: &[u8]| -> f32 {
        if any_bound_vk_held(keys, mb, vks) {
            1.0
        } else {
            0.0
        }
    };
    let free = |vks: &[u8]| -> f32 {
        if vks
            .iter()
            .any(|&vk| !f.claims(vk) && bound_vk_held(keys, mb, vk))
        {
            1.0
        } else {
            0.0
        }
    };
    *left_x = (held(&f.roll_right) - held(&f.roll_left) + free(&cfg.move_right)
        - free(&cfg.move_left))
    .clamp(-1.0, 1.0);
    *left_y = (held(&f.pitch_down) - held(&f.pitch_up) + free(&cfg.move_up) - free(&cfg.move_down))
        .clamp(-1.0, 1.0);
    *right_trigger = right_trigger.max(held(&f.throttle_up));
    *left_trigger = left_trigger.max(held(&f.throttle_down));
    // the game's aircraft scheme (as documented in upstream PRs #482 and #794):
    // yaw left / right are X / B, fire is RB, the landing gear is L3.
    if held(&f.yaw_left) > 0.0 {
        *buttons |= X;
    }
    if held(&f.yaw_right) > 0.0 {
        *buttons |= B;
    }
    if held(&f.fire) > 0.0 {
        *buttons |= RIGHT_SHOULDER;
    }
    if held(&f.gear) > 0.0 {
        *buttons |= LEFT_STICK;
    }
}

/// Of a key axis and a mouse axis, the one pushed further.
pub(super) fn stronger(key: f32, mouse: f32) -> f32 {
    if mouse.abs() > key.abs() { mouse } else { key }
}

/// Evaluates a trigger (`LT` or `RT`) from its configured bind and its hard
/// mouse-button fallback (`MB_RIGHT` / `MB_LEFT`). Rebinding the trigger to a
/// mouse button frees the hard mouse button; in the pilot's seat, any key or
/// mouse button claimed by `flight` (e.g. `flight_fire = Mouse1`) is suppressed
/// here so it does not bleed into throttle/brake.
pub(super) fn trigger_for_seat(
    keys: &[KeyState],
    mb: u32,
    vk: u8,
    hard_bit: u32,
    hard_vk: u8,
    flying: bool,
    flight: &FlightBinds,
) -> f32 {
    let held = (!(flying && flight.claims(vk)) && bound_vk_held(keys, mb, vk))
        || (!is_mouse_vk(vk) && !(flying && flight.claims(hard_vk)) && mb & hard_bit != 0);
    if held { 1.0 } else { 0.0 }
}

/// Keyboard fallback for the right stick (default `I/J/K/L`, rebindable in
/// F10), normalized to the unit circle, used while the mouse is idle. Mouse
/// buttons count too, like every other binding. While flying, any key claimed
/// by a pilot-seat flight bind (e.g. `flight_pitch_down = I`) is excluded so
/// aircraft controls do not spin the camera.
pub(super) fn keyboard_right_stick(
    cfg: &Bindings,
    keys: &[KeyState],
    mb: u32,
    flying: bool,
) -> (f32, f32) {
    let axis = |vks: &[u8]| -> f32 {
        if vks
            .iter()
            .any(|&vk| !(flying && cfg.flight.claims(vk)) && bound_vk_held(keys, mb, vk))
        {
            1.0
        } else {
            0.0
        }
    };
    normalize_unit_circle(
        axis(&cfg.right_stick_right) - axis(&cfg.right_stick_left),
        axis(&cfg.right_stick_up) - axis(&cfg.right_stick_down),
    )
}

/// Maps accumulated mouse-wheel notches to pad buttons: D-pad Left/Right by
/// default, or LB/RB (`LEFT_SHOULDER`/`RIGHT_SHOULDER`) while the radial wheel
/// is open when `wheel_radial_panels` / `LARP_WHEEL_RADIAL_PANELS` is enabled (#5304).
pub(super) fn wheel_scroll_buttons(wheel: i32, wheel_open: bool, radial_panels: bool) -> u32 {
    if wheel > 0 {
        if wheel_open && radial_panels {
            LEFT_SHOULDER
        } else {
            LEFT
        }
    } else if wheel < 0 {
        if wheel_open && radial_panels {
            RIGHT_SHOULDER
        } else {
            RIGHT
        }
    } else {
        0
    }
}

/// Reads live physical mouse buttons via `GetAsyncKeyState` so button holds
/// released outside the client area reconcile cleanly on every poll while
/// latched fast clicks still survive. Returns `None` in unit tests so tests
/// remain independent of the developer's physical mouse.
fn physical_mouse_buttons() -> Option<u32> {
    #[cfg(all(windows, not(test)))]
    {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
        let mut mask = 0u32;
        for (vk, bit) in [
            (0x01, MB_LEFT),
            (0x02, MB_RIGHT),
            (0x04, MB_MIDDLE),
            (0x05, MB_X1),
            (0x06, MB_X2),
        ] {
            // SAFETY: plain async key query for a single mouse VK.
            if unsafe { GetAsyncKeyState(vk) } < 0 {
                mask |= bit;
            }
        }
        Some(mask)
    }
    #[cfg(any(not(windows), test))]
    {
        None
    }
}

/// Builds a `PadState` from PC Mouse & Keyboard when `LARP_CONTROLS=mnk` or mouse is captured.
pub(crate) fn mnk_pad(keys: &[KeyState]) -> PadState {
    let cfg = load_config();

    let direct_active = crate::mousehook::active();
    let captured = CAPTURED.load(Ordering::Relaxed);
    let map_open = crate::mapmouse::is_map_active();
    MAP_OPEN_HINT.store(map_open, Ordering::Relaxed);
    LAST_MAP_POLL_US.store(super::super::now(), Ordering::Release);
    let wheel_open = crate::mousehook::refresh_radial_wheel_cache();

    let mb = if captured {
        let physical = physical_mouse_buttons();
        MOUSE_BUTTONS.poll(physical, super::super::now())
    } else {
        0
    };
    let on_any = |vks: &[u8]| -> f32 {
        if any_bound_vk_held(keys, mb, vks) {
            1.0
        } else {
            0.0
        }
    };

    // Where the player sits, read only when a seat feature is on.
    let force_on_foot = FORCE_ON_FOOT_MODE.load(Ordering::Relaxed);
    let seat = if !force_on_foot && (crate::vehicle::keyboard_driving() || cfg.flight.any()) {
        crate::vehicle::seat()
    } else {
        crate::vehicle::Seat::None
    };
    let driving = crate::vehicle::keyboard_driving() && seat == crate::vehicle::Seat::Driver;
    let passenger = crate::vehicle::keyboard_driving() && seat == crate::vehicle::Seat::Passenger;
    let flying = cfg.flight.any() && seat == crate::vehicle::Seat::AircraftPilot;
    let flight_mouse = flying && captured && !map_open && FLIGHT_MOUSE.load(Ordering::Relaxed);

    // Right-Stick mouse hold (default Alt) for carjacking / lockpicking / fishing
    // under `LARP_MOUSE_CAMERA=direct`: temporarily pauses direct camera look and
    // steers the 360-degree analog right stick directly with the mouse.
    let rs_mouse_held = direct_active
        && captured
        && cfg.right_stick_mouse_vk != 0
        && bound_vk_held(keys, mb, cfg.right_stick_mouse_vk)
        && !key_held(keys, 0x0D) // don't collide with Alt+Enter
        && !key_held(keys, 0x09); // don't collide with Alt+Tab
    // Puzzle drag (`left_stick_drag` / `right_stick_drag`): while held the
    // mouse places that stick, and it stays where the mouse leaves it.
    let drag_ok = captured && !map_open;
    let left_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.left_drag_vks);
    let right_drag_held = drag_ok && any_bound_vk_held(keys, mb, &cfg.right_drag_vks);
    let now_us = super::super::now();
    let cinematic = driving && crate::vehicle::is_cinematic_camera_active();
    let lb_held = lb_key_held(&cfg, keys, mb);
    DRIVING_PROMPTS_ACTIVE.store(driving && !cinematic && !lb_held, Ordering::Relaxed);
    let radio_held =
        driving && !cinematic && !lb_held && any_bound_vk_held(keys, mb, &cfg.radio_vks);
    let wheel_allowed = drag_ok && !left_drag_held && !right_drag_held && !rs_mouse_held;
    // Weapon/equipment wheel (`Tab`/LB or `HUD_QUICK_SELECT`): sticky radial stick.
    let weapon_key_held = !flying && lb_held;
    let (weapon_wheel_mouse, wheel_from_key_hold) = {
        let mut w = RADIAL_WHEEL.lock_or_poison();
        w.update_gate(wheel_allowed, wheel_open, weapon_key_held, now_us)
    };
    // Vehicle radio/quick menu (`Hold Q` while driving): non-persistent stepped
    // navigation (one mouse swipe or scroll notch = one station/section pulse).
    let radio_menu_mouse = {
        let mut r = RADIO_MENU.lock_or_poison();
        r.update_gate(
            wheel_allowed && !weapon_wheel_mouse && !flying,
            radio_held,
            now_us,
        )
    };
    if weapon_wheel_mouse {
        static LOGGED_HUD: AtomicBool = AtomicBool::new(false);
        static LOGGED_HOLD: AtomicBool = AtomicBool::new(false);
        if wheel_from_key_hold {
            if !LOGGED_HOLD.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    "radial wheel: sticky mouse selection activated via weapon wheel hold (Tab)"
                );
            }
        } else if !LOGGED_HUD.swap(true, Ordering::Relaxed) {
            tracing::info!("radial wheel: sticky mouse selection activated via HUD_QUICK_SELECT");
        }
    }
    if radio_menu_mouse {
        static LOGGED_RADIO: AtomicBool = AtomicBool::new(false);
        if !LOGGED_RADIO.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "radio menu: stepped mouse/scroll navigation activated via radio hold (Q)"
            );
        }
    }
    let weapon_wheel_active = wheel_open || weapon_wheel_mouse;
    // The mouse is on a stick now, not the direct camera.
    let mouse_on_pad = rs_mouse_held
        || left_drag_held
        || right_drag_held
        || flight_mouse
        || weapon_wheel_mouse
        || radio_menu_mouse;
    let was_on_pad = RIGHT_STICK_MOUSE_ACTIVE.swap(mouse_on_pad, Ordering::Relaxed);
    if mouse_on_pad != was_on_pad {
        crate::mousehook::clear_motion();
        if !mouse_on_pad {
            reset_look_filter();
        }
    }

    let mut buttons = if flying {
        eval_flight_buttons(&cfg, keys, mb, direct_active)
    } else {
        eval_buttons(&cfg, keys, mb, driving, cinematic, direct_active)
    };

    let wheel = WHEEL_NOTCHES.take_notch();
    // While holding the vehicle radio menu (`Q`), scroll wheel drives stepped
    // station pulses on `RADIO_MENU` instead of emitting redundant D-pad Left/Right.
    if !radio_menu_mouse {
        buttons |= wheel_scroll_buttons(
            wheel,
            weapon_wheel_active,
            WHEEL_RADIAL_PANELS.load(Ordering::Relaxed),
        );
    }

    // Triggers: a mouse-button bind (e.g. `rt = Mouse4`) is read from the
    // mouse buttons; the hard LMB/RMB claims only stand while that trigger
    // is not itself bound to a mouse button and, in the pilot's seat, while no
    // flight binding (e.g. `flight_fire = Mouse1`) claims that key or button.
    let mut left_trigger = trigger_for_seat(
        keys,
        mb,
        cfg.left_trigger_vk,
        MB_RIGHT,
        0x02,
        flying,
        &cfg.flight,
    );
    let mut right_trigger = trigger_for_seat(
        keys,
        mb,
        cfg.right_trigger_vk,
        MB_LEFT,
        0x01,
        flying,
        &cfg.flight,
    );
    let mut left_y = on_any(&cfg.move_up) - on_any(&cfg.move_down);
    let mut left_x = on_any(&cfg.move_right) - on_any(&cfg.move_left);
    if driving {
        apply_driving_overrides(
            &cfg,
            keys,
            mb,
            weapon_wheel_active,
            cinematic,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_y,
        );
    } else if flying {
        apply_flight_overrides(
            &cfg,
            keys,
            mb,
            &mut buttons,
            &mut left_trigger,
            &mut right_trigger,
            &mut left_x,
            &mut left_y,
        );
    } else if passenger {
        apply_passenger_fire(&cfg, mb, weapon_wheel_active, &mut buttons);
    }

    // The world map's clicks (`crate::mapmouse`): short presses of A, B, X,
    // LB, RB and the triggers.
    let map = crate::mapmouse::pad();
    for (pressed, bit) in [
        (map.a, A),
        (map.b, B),
        (map.x, X),
        (map.left_shoulder, LEFT_SHOULDER),
        (map.right_shoulder, RIGHT_SHOULDER),
    ] {
        if pressed {
            buttons |= bit;
        }
    }
    if map.left_trigger {
        left_trigger = 1.0;
    }
    if map.right_trigger {
        right_trigger = 1.0;
    }

    // Weapon-aware extras (off unless asked): unarmed LMB melee, and the
    // aiming sensitivity. The weapon is read only when one of them is on.
    let weapon_extras = LMB_MELEE.load(Ordering::Relaxed) || ads_multiplier() != 1.0;
    let on_foot = weapon_extras && crate::vehicle::seat() == crate::vehicle::Seat::None;
    let unarmed = if weapon_extras && on_foot {
        crate::vehicle::is_unarmed()
    } else {
        None
    };
    apply_lmb_melee(
        on_foot,
        wheel_open,
        left_trigger > 0.5,
        mb,
        LMB_MELEE.load(Ordering::Relaxed),
        unarmed,
        &mut buttons,
    );
    ARMED_AIMING.store(
        on_foot && !wheel_open && unarmed == Some(false) && left_trigger > 0.5,
        Ordering::Relaxed,
    );

    let (raw_dx, raw_dy) = RAW_DELTA.take();
    let dx = raw_dx as f32;
    let dy = raw_dy as f32;
    let sens = camera_look_sensitivity();
    let invert_y = INVERT_Y.load(Ordering::Relaxed);
    let (left_drag, right_drag) = {
        let mut d = DRAG.lock_or_poison();
        let range = drag_range();
        (
            advance_drag(&mut d.left, left_drag_held, dx, dy, range, invert_y),
            advance_drag(&mut d.right, right_drag_held, dx, dy, range, invert_y),
        )
    };
    let radial_stick = {
        let mut w = RADIAL_WHEEL.lock_or_poison();
        w.advance(weapon_wheel_mouse, dx, dy)
    };
    let radio_stick = {
        let mut r = RADIO_MENU.lock_or_poison();
        r.advance(radio_menu_mouse, dx, dy, wheel, now_us)
    };
    let kb_rs = keyboard_right_stick(&cfg, keys, mb, flying);
    // With the direct camera (LARP_MOUSE_CAMERA=direct) live, the mouse turns the camera
    // itself (`mousehook`), not the stick; in the weapon wheel it drives the sticky
    // positional radial stick (`RADIAL_WHEEL`), in the driving radio/quick menu it drives
    // the non-persistent stepped controller (`RADIO_MENU`), and in menus/map/Alt-minigames
    // it stays here.
    let (mut rx, mut ry) = if let Some(r) = right_drag {
        r
    } else if left_drag.is_some() {
        (0.0, 0.0)
    } else if let Some(w) = radial_stick {
        reset_look_filter();
        if kb_rs != (0.0, 0.0) {
            RADIAL_WHEEL.lock_or_poison().recenter();
            kb_rs
        } else {
            w
        }
    } else if let Some(r) = radio_stick {
        reset_look_filter();
        if kb_rs != (0.0, 0.0) {
            RADIO_MENU.lock_or_poison().recenter();
            kb_rs
        } else {
            r
        }
    } else if flight_mouse {
        let (mx, my) = smooth_mouse_stick(dx, dy, sens, invert_y);
        left_x = stronger(left_x, mx);
        left_y = stronger(left_y, my);
        (0.0, 0.0)
    } else if !rs_mouse_held && crate::mousehook::camera_live() {
        reset_look_filter();
        (0.0, 0.0)
    } else if crate::mapmouse::wheel_only() && MAP_OPEN_HINT.load(Ordering::Relaxed) {
        // On the map with `LARP_MAP_MOUSE=wheel` the mouse moves nothing.
        (0.0, 0.0)
    } else {
        smooth_mouse_stick(dx, dy, sens, invert_y)
    };

    // Keyboard fallback for right stick (I/J/K/L by default), normalized to a
    // unit circle so diagonal minigame sweeps do not exceed full stick deflection.
    if rx == 0.0 && ry == 0.0 {
        (rx, ry) = kb_rs;
    }

    if !driving && !flying && cfg.walk_vks.iter().any(|&vk| bound_vk_held(keys, mb, vk)) {
        let scale = match WALK_SCALE_BITS.load(Ordering::Relaxed) {
            0 => DEFAULT_WALK_SCALE,
            bits => f32::from_bits(bits),
        };
        (left_x, left_y) = walk_stick(left_x, left_y, scale);
    }
    if let Some(l) = left_drag {
        (left_x, left_y) = l;
    }

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        right_x: rx,
        right_y: ry,
    }
}
