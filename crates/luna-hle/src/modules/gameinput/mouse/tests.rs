use super::binds::*;
use super::boundkeys::*;
use super::capture::*;
use super::drag::*;
use super::eval::*;
use super::flight::*;
use super::ini::*;
use super::messages::*;
use super::mockos::*;
use super::paths::*;
use super::profile::*;
use super::rawinput::*;
use super::reset::*;
use super::save::*;
use super::sens::*;
use super::state::*;
use super::vk::*;
use super::*;

// `MOUSE_TEST_LOCK` lives in `mouse.rs` (shared with `crate::settings` tests).

#[test]
#[cfg(windows)]
fn gamepad_cursor_hides_only_over_foreground_client_area() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    assert!(should_hide_pad_cursor(
        wm::WM_SETCURSOR,
        wm::HTCLIENT as isize,
        true
    ));
    assert!(!should_hide_pad_cursor(
        wm::WM_SETCURSOR,
        wm::HTCAPTION as isize,
        true
    ));
    assert!(!should_hide_pad_cursor(
        wm::WM_SETCURSOR,
        wm::HTLEFT as isize,
        true
    ));
    assert!(!should_hide_pad_cursor(
        wm::WM_SETCURSOR,
        wm::HTCLIENT as isize,
        false
    ));
    assert!(!should_hide_pad_cursor(
        wm::WM_MOUSEMOVE,
        wm::HTCLIENT as isize,
        true
    ));
}

fn ks(vk: u8) -> KeyState {
    KeyState {
        virtual_key: vk,
        ..Default::default()
    }
}

#[test]
fn ini_parses_with_utf8_bom_comments_and_sections() {
    let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
    let map = parse_ini_text(raw);
    assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
    assert_eq!(map.get("jump").map(String::as_str), Some("E"));
    assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
}

/// A controls.ini in UTF-16 (PowerShell 5's `>` and `Out-File`, Notepad's
/// "Unicode") or in a code page (an accented comment saved as ANSI) is
/// read, not skipped as if there were none.
#[test]
fn a_controls_ini_that_is_not_utf8_is_read() {
    let dir = std::env::temp_dir().join(format!("larp-controls-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    let text = "jump = E\r\nsensitivity = 2\r\n";
    let mut le = vec![0xFF, 0xFE];
    le.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
    let mut be = vec![0xFE, 0xFF];
    be.extend(text.encode_utf16().flat_map(u16::to_be_bytes));
    let ansi = b"; touche \xE9\r\njump = E\r\nsensitivity = 2\r\n".to_vec();
    for (name, bytes) in [("le.ini", le), ("be.ini", be), ("ansi.ini", ansi)] {
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("the file written");
        let map = parse_ini_text(&read_controls(&path).unwrap_or_default());
        let value = |key: &str| map.get(key).cloned();
        assert_eq!(value("jump").as_deref(), Some("E"), "{name}");
        assert_eq!(value("sensitivity").as_deref(), Some("2"), "{name}");
    }
    assert_eq!(read_controls(&dir.join("missing.ini")), None);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The substance of the settings menu's old `controls.ini` file tests,
/// retargeted at the primitives that own the file now: a UTF-16 file
/// decoded with [`decode_controls`] keeps its other lines when one key is
/// upserted, and a UTF-8 BOM before the first key is dropped by the
/// upsert (it trims it and never writes it back), while the key is still
/// changed in place rather than written a second time.
#[test]
fn a_toggle_in_a_utf16_or_bom_controls_ini_changes_that_line() {
    let text = "jump = E\r\nkeyboard_driving = 0\r\nsensitivity = 2\r\n";
    let mut bytes = vec![0xFF, 0xFE];
    bytes.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
    let decoded = decode_controls(&bytes);
    assert_eq!(decoded, text);
    let updated = upsert_ini_key(&decoded, "keyboard_driving", &[], "1");
    assert_eq!(
        updated,
        "jump = E\r\nkeyboard_driving = 1\r\nsensitivity = 2\r\n"
    );

    let bom = "\u{FEFF}sensitivity = 2\r\njump = E\r\n";
    let updated = upsert_ini_key(bom, "sensitivity", &[], "3");
    assert_eq!(updated, "sensitivity = 3\r\njump = E\r\n");
    assert!(!updated.starts_with('\u{FEFF}'), "the BOM is dropped");

    // Reading is likewise the game's: a key's last line counts, empty
    // values and a byte order mark are skipped.
    let read = parse_ini_text(
        "\u{FEFF}sensitivity = 2\ninvert_y = 1\nINVERT_Y = 0\nwheel_invert = 1\nwheel_invert =\n",
    );
    assert_eq!(read.get("sensitivity").map(String::as_str), Some("2"));
    assert_eq!(read.get("invert_y").map(String::as_str), Some("0"));
    assert_eq!(read.get("wheel_invert").map(String::as_str), Some("1"));
    assert!(!read.contains_key("vehicle_auto_center"));
}

/// A missing `controls.ini` is made by the save that writes one line; one
/// that is there but cannot be read (here a folder by that name) is not
/// written over: reading it gives `None`, and the rename onto it fails.
#[test]
fn a_controls_ini_that_cannot_be_read_is_not_written_over() {
    let dir = std::env::temp_dir().join(format!("larp-controls-unread-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("folder.ini")).expect("a scratch folder");
    let missing = dir.join("missing.ini");
    save_atomic(&missing, "keyboard_driving = 1\r\n").expect("made");
    let made = std::fs::read_to_string(&missing).unwrap_or_default();
    let refused = save_atomic(&dir.join("folder.ini"), "keyboard_driving = 1\r\n");
    let still_a_folder = dir.join("folder.ini").is_dir();
    let unreadable = read_controls(&dir.join("folder.ini"));
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(made, "keyboard_driving = 1\r\n");
    assert!(refused.is_err(), "renaming a file over a folder must fail");
    assert_eq!(unreadable, None);
    assert!(still_a_folder);
}

#[test]
fn directional_controls_accept_comma_separated_alternatives() {
    use luna_core::pad::PadControl as C;
    let custom = parse_ini_text(
        "move_up = W, Up, W\nmove_down = S, Down\nmove_left = A, Left\nmove_right = D, Right\n",
    );
    let cfg = build_bindings(&custom);
    assert_eq!(cfg.move_up, vec![b'W', 0x26]);
    assert_eq!(cfg.move_down, vec![b'S', 0x28]);
    assert_eq!(cfg.move_left, vec![b'A', 0x25]);
    assert_eq!(cfg.move_right, vec![b'D', 0x27]);

    let bound = bound_keys_of(&cfg);
    assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W', 0x26]);
    assert_eq!(keys_of(&bound, C::LeftStickDown), vec![b'S', 0x28]);
    assert_eq!(keys_of(&bound, C::LeftStickLeft), vec![b'A', 0x25]);
    assert_eq!(keys_of(&bound, C::LeftStickRight), vec![b'D', 0x27]);
    assert!(any_bound_vk_held(&[ks(0x26)], 0, &cfg.move_up));
    assert!(any_bound_vk_held(&[ks(b'W')], 0, &cfg.move_up));
    assert!(!any_bound_vk_held(&[ks(b'X')], 0, &cfg.move_up));

    let unbound = build_bindings(&parse_ini_text("move_up = none\n"));
    assert!(unbound.move_up.is_empty());
}

#[test]
fn reset_controls_text_preserves_keyboard_driving_on_and_off() {
    for (enabled, expected) in [(false, "0"), (true, "1")] {
        let parsed = parse_ini_text(&default_controls_ini_text(enabled));
        assert_eq!(
            parsed.get("keyboard_driving").map(String::as_str),
            Some(expected)
        );
    }
}

#[test]
fn walk_key_is_unbound_by_default_and_read_from_controls_ini() {
    let none = build_bindings(&parse_ini_text("sprint = SHIFT\n"));
    if luna_core::config::env_var_result("WALK_KEY").is_err() {
        assert!(none.walk_vks.is_empty());
    }
    let cfg = build_bindings(&parse_ini_text("walk = G, Mouse4\n"));
    assert_eq!(cfg.walk_vks, vec![b'G', 0x05]);
    let off = build_bindings(&parse_ini_text("walk = none\n"));
    assert!(off.walk_vks.is_empty());
}

#[test]
fn profile_of_a_file_without_the_key_keeps_existing_files_working() {
    let mut text = "sensitivity = 2.0\n".to_owned();
    let mut entries = parse_ini_text(&text);
    assert_eq!(load_profile(&mut text, &mut entries), Profile::Classic);
    assert_eq!(entries.get("sensitivity").map(String::as_str), Some("2.0"));
    assert_eq!(parse_ini_text(&text), entries);
    assert!(matches_preset(&entries, Profile::Classic));
    // Bindings from before profiles: Custom, nothing is rewritten.
    assert_eq!(
        infer_profile(&parse_ini_text("sprint = Ctrl\n")),
        Profile::Custom
    );
    // A file that holds exactly the Classic PC layout is recognised as it.
    assert_eq!(
        infer_profile(&preset_entries(Profile::Classic)),
        Profile::Classic
    );
    let modern = parse_ini_text("profile = modern\n");
    assert_eq!(infer_profile(&modern), Profile::Modern);
}

#[test]
fn profile_key_is_believed_only_while_bindings_match() {
    let mut classic = preset_entries(Profile::Classic);
    classic.insert("profile".to_owned(), "classic".to_owned());
    assert_eq!(infer_profile(&classic), Profile::Classic);
    classic.insert("jump".to_owned(), "J".to_owned());
    assert_eq!(
        infer_profile(&classic),
        Profile::Custom,
        "one edited binding"
    );
    let mut modern = HashMap::new();
    modern.insert("profile".to_owned(), "modern".to_owned());
    assert_eq!(infer_profile(&modern), Profile::Modern);
    modern.insert("sprint".to_owned(), "Ctrl".to_owned());
    assert_eq!(infer_profile(&modern), Profile::Custom);
    // Custom stays Custom even if the bindings equal a preset.
    let mut custom = preset_entries(Profile::Classic);
    custom.insert("profile".to_owned(), "custom".to_owned());
    assert_eq!(infer_profile(&custom), Profile::Custom);
}

#[test]
fn older_classic_files_take_the_mouse_shortcut_without_overwriting_edits() {
    for (name, jump, melee) in [
        ("classic", "MOUSE3, B", None),
        ("an-older-name", "none", Some("MOUSE3, B")),
    ] {
        let mut text = "sensitivity = 2.0\n".to_owned();
        let mut entries = preset_entries(Profile::Classic);
        entries.insert("profile".into(), name.into());
        entries.insert("jump".into(), jump.into());
        entries.insert("cover".into(), "Q".into());
        entries.insert("right_stick_drag".into(), "MOUSE5".into());
        if let Some(melee) = melee {
            entries.insert("melee".into(), melee.into());
        }
        for (key, value) in &entries {
            text = upsert_ini_key(&text, key, &[], value);
        }
        entries = parse_ini_text(&text);
        assert_eq!(load_profile(&mut text, &mut entries), Profile::Classic);
        assert_eq!(entries.get("cover").map(String::as_str), Some("Q, MOUSE3"));
        assert_eq!(entries.get("jump").map(String::as_str), Some("B"));
        assert_eq!(
            entries.get("right_stick_drag").map(String::as_str),
            Some("R, MOUSE5")
        );
        assert_eq!(entries.get("sensitivity").map(String::as_str), Some("2.0"));
        assert_eq!(parse_ini_text(&text), entries);
    }

    let mut text = "profile = classic\ncover = E\n".to_owned();
    let mut entries = parse_ini_text(&text);
    assert_eq!(load_profile(&mut text, &mut entries), Profile::Custom);
    assert_eq!(text, "profile = classic\ncover = E\n");
}

#[test]
fn an_unknown_profile_name_on_the_classic_layout_loads_as_classic_unchanged() {
    // A file written with an older name for the Classic PC profile, layout untouched.
    let mut text = "sensitivity = 1.5\n".to_owned();
    let mut entries = preset_entries(Profile::Classic);
    entries.insert("profile".into(), "an-older-name".into());
    for (key, value) in &entries {
        text = upsert_ini_key(&text, key, &[], value);
    }
    entries = parse_ini_text(&text);
    let before = entries.clone();
    assert_eq!(load_profile(&mut text, &mut entries), Profile::Classic);
    for (key, value) in &before {
        assert_eq!(entries.get(key), Some(value), "{key} kept");
    }
    assert_eq!(parse_ini_text(&text), entries);

    // The same name on a layout that is neither preset stays the user's own.
    let mut text = "profile = an-older-name\ncover = E\n".to_owned();
    let mut entries = parse_ini_text(&text);
    assert_eq!(load_profile(&mut text, &mut entries), Profile::Custom);
    assert_eq!(text, "profile = an-older-name\ncover = E\n");
}

#[test]
fn switching_profile_replaces_bindings_and_keeps_options() {
    let mut text =
        "# my file\nsensitivity = 2.5\nsprint = Ctrl\nA = Shift\nlb = Q\nprofile = custom\n"
            .to_owned();
    let mut entries = parse_ini_text(&text);
    apply_profile_to(&mut text, &mut entries, Profile::Classic);
    let parsed = parse_ini_text(&text);
    assert_eq!(parsed, entries, "text and entries agree");
    assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
    assert_eq!(parsed.get("sprint").map(String::as_str), Some("SPACE"));
    assert_eq!(parsed.get("crouch").map(String::as_str), Some("SHIFT"));
    assert!(!parsed.contains_key("a") && !parsed.contains_key("lb"));
    assert_eq!(parsed.get("profile").map(String::as_str), Some("classic"));
    assert!(text.contains("# my file"));
    assert_eq!(infer_profile(&parsed), Profile::Classic);

    apply_profile_to(&mut text, &mut entries, Profile::Modern);
    let parsed = parse_ini_text(&text);
    assert_eq!(parsed.get("profile").map(String::as_str), Some("modern"));
    assert!(!parsed.contains_key("jump") && !parsed.contains_key("horn"));
    assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.5"));
    assert_eq!(infer_profile(&parsed), Profile::Modern);
    // Modern PC is exactly the default bindings.
    assert_eq!(build_bindings(&parsed), build_bindings(&HashMap::new()));

    // Custom keeps the bindings, only names them.
    let mut text = "jump = J\n".to_owned();
    let mut entries = parse_ini_text(&text);
    apply_profile_to(&mut text, &mut entries, Profile::Custom);
    assert_eq!(
        parse_ini_text(&text).get("jump").map(String::as_str),
        Some("J")
    );
    assert_eq!(infer_profile(&parse_ini_text(&text)), Profile::Custom);
}

#[test]
fn classic_preset_only_uses_known_binding_keys_and_valid_keys() {
    let names = binding_key_names();
    for &(k, v) in CLASSIC_PRESET {
        assert!(names.contains(&k), "{k} is not a binding key");
        if !v.eq_ignore_ascii_case("none") {
            for part in v.split(',') {
                assert!(parse_vk(part.trim()).is_some(), "{k} = {v}: bad key {part}");
            }
        }
    }
    assert_ne!(
        build_bindings(&preset_entries(Profile::Classic)),
        build_bindings(&HashMap::new())
    );
}

#[test]
fn horn_and_radio_keys_act_only_in_a_vehicle() {
    let mut b = default_bindings();
    b.horn_vks = vec![b'G'];
    b.radio_vks = vec![b'Q'];
    // On foot: Q is cover (RB), G does nothing.
    assert_eq!(
        eval_buttons(&b, &[ks(b'Q')], 0, false, false, false),
        RIGHT_SHOULDER
    );
    assert_eq!(eval_buttons(&b, &[ks(b'G')], 0, false, false, false), 0);
    // Driving: G is the horn (LS), Q is D-pad Left (radio / vehicle menu), not cover (RB).
    assert_eq!(
        eval_buttons(&b, &[ks(b'G')], 0, true, false, false),
        LEFT_STICK
    );
    assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
    b.headlights_vks = vec![b'H'];
    // On foot H does nothing; driving, H is headlights (X).
    assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, false, false, false), 0);
    assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), X);
}

/// W / S drive only with keyboard_driving on (#2278); their help says so.
#[test]
fn the_gas_and_brake_rows_name_the_keyboard_driving_toggle() {
    for key in ["move_up", "move_down"] {
        let m = CONTROLS.iter().find(|m| m.key == key).expect("a row");
        assert!(m.about.contains("Keyboard driving"), "{key}: {}", m.about);
        assert!(m.about.contains("restart"), "{key}: {}", m.about);
    }
}

#[test]
fn classic_preset_keys_emit_the_games_default_pad_actions() {
    let b = build_bindings(&preset_entries(Profile::Classic));
    let press = |vk: u8| eval_buttons(&b, &[ks(vk)], 0, false, false, false);
    // Shift runs (L3), it does not jump (A).
    assert_eq!(press(0x10), LEFT_STICK);
    // Space jumps (A), it does not melee (X).
    assert_eq!(press(0x20), A);
    // Ctrl crouches (B).
    assert_eq!(press(0x11), B);
    // F / E interact or enter (Y), not D-pad Right.
    assert_eq!(press(b'F'), Y);
    assert_eq!(press(b'E'), Y);
    // R moves the puzzle stick without pressing a pad button.
    assert_eq!(press(b'R'), 0);
    assert!(any_bound_vk_held(&[ks(b'R')], 0, &b.right_drag_vks));
    assert!(any_bound_vk_held(&[], MB_X2, &b.right_drag_vks));
    assert_eq!(press(b'Q'), RIGHT_SHOULDER);
    assert_eq!(press(b'C'), RIGHT_STICK);
    // Tab is the loadout / holster (LB); CapsLock is focus (LS+RS).
    assert_eq!(press(0x09), LEFT_SHOULDER);
    assert_eq!(press(0x14), LEFT_STICK | RIGHT_STICK);
    // Tab can stay held while the mouse switches panels (LB + RB).
    assert_eq!(
        eval_buttons(&b, &[ks(0x09)], MB_MIDDLE, false, false, false),
        LEFT_SHOULDER | RIGHT_SHOULDER,
    );
    assert_eq!(
        eval_buttons(&b, &[], MB_MIDDLE, false, false, false),
        RIGHT_SHOULDER
    );
    // Keyboard B still sends melee (X).
    assert_eq!(press(b'B'), X);
    // In a vehicle: Space handbrake is A (same button), G horn, Q D-pad Left, H headlights (X).
    assert_eq!(eval_buttons(&b, &[ks(0x20)], 0, true, false, false), A);
    assert_eq!(
        eval_buttons(&b, &[ks(b'G')], 0, true, false, false),
        LEFT_STICK
    );
    assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
    assert_eq!(eval_buttons(&b, &[ks(b'H')], 0, true, false, false), X);
    // On foot G walks (no pad button) and H is only headlights in a vehicle.
    assert_eq!(press(b'G'), 0);
    assert_eq!(press(b'H'), 0);
}

#[test]
fn walk_stick_keeps_direction_and_shortens() {
    let (x, y) = walk_stick(1.0, 1.0, 0.4);
    assert!((x.hypot(y) - 0.4).abs() < 1e-5);
    assert!((x - y).abs() < 1e-6);
    let (x, y) = walk_stick(0.0, -1.0, 0.4);
    assert!(x.abs() < 1e-6 && (y + 0.4).abs() < 1e-6);
    assert_eq!(walk_stick(0.0, 0.0, 0.4), (0.0, 0.0));
}

#[test]
fn ads_sensitivity_scales_only_while_aiming_armed() {
    assert!((effective_look_sensitivity(0.8, 0.5, false) - 0.8).abs() < 1e-6);
    assert!((effective_look_sensitivity(0.8, 0.5, true) - 0.4).abs() < 1e-6);
}

#[cfg(windows)]
#[test]
fn on_the_map_the_wheel_mode_keeps_the_mouse_and_gives_the_map_the_wheel_alone() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let buttons = [
        wm::WM_LBUTTONDOWN,
        wm::WM_LBUTTONUP,
        wm::WM_RBUTTONDOWN,
        wm::WM_RBUTTONUP,
        wm::WM_MBUTTONDOWN,
        wm::WM_MBUTTONUP,
        wm::WM_XBUTTONDOWN,
        wm::WM_XBUTTONUP,
    ];
    // `LARP_MAP_MOUSE=wheel`: the wheel goes to the map and only there
    // (the play handling, which makes D-pad presses of it, never sees it).
    assert_eq!(
        map_route(true, wm::WM_MOUSEWHEEL),
        MapRoute {
            let_go: false,
            to_map: true
        }
    );
    // Moves, raw input, the buttons and the focus stay on the captured
    // path, as in play. The mouse is never let go, so nothing is taken
    // back when the map closes.
    for m in [
        wm::WM_MOUSEMOVE,
        wm::WM_INPUT,
        wm::WM_KILLFOCUS,
        wm::WM_SETFOCUS,
        wm::WM_ACTIVATE,
    ]
    .into_iter()
    .chain(buttons)
    {
        assert_eq!(
            map_route(true, m),
            MapRoute {
                let_go: false,
                to_map: false
            },
            "message {m:#x}"
        );
    }
    // The full map mouse, as before: let go, and the map takes the moves,
    // the buttons (not an X button's up) and the wheel.
    for m in [wm::WM_MOUSEMOVE, wm::WM_MOUSEWHEEL]
        .into_iter()
        .chain(buttons)
    {
        let to_map = m != wm::WM_XBUTTONUP;
        assert_eq!(
            map_route(false, m),
            MapRoute {
                let_go: true,
                to_map
            },
            "message {m:#x}"
        );
    }
    assert_eq!(
        map_route(false, wm::WM_INPUT),
        MapRoute {
            let_go: true,
            to_map: false
        }
    );
}

#[test]
fn discard_motion_clears_armed_aiming_so_look_sensitivity_stays_at_the_base() {
    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ARMED_AIMING.store(true, Ordering::Relaxed);
    discard_motion();
    assert!(!ARMED_AIMING.load(Ordering::Relaxed));
}

#[test]
fn lmb_melee_only_on_foot_unarmed_and_when_on() {
    let run = |on_foot, wheel, aiming, mb, enabled, unarmed| {
        let mut b = 0;
        apply_lmb_melee(on_foot, wheel, aiming, mb, enabled, unarmed, &mut b);
        b & X != 0
    };
    assert!(run(true, false, false, MB_LEFT, true, Some(true)));
    assert!(!run(true, false, true, MB_LEFT, true, Some(true)));
    assert!(!run(true, false, false, MB_LEFT, false, Some(true)));
    assert!(!run(true, false, false, MB_LEFT, true, Some(false)));
    assert!(!run(true, false, false, MB_LEFT, true, None));
    assert!(!run(false, false, false, MB_LEFT, true, Some(true)));
    assert!(!run(true, true, false, MB_LEFT, true, Some(true)));
    assert!(!run(true, false, false, MB_RIGHT, true, Some(true)));
}

#[test]
fn reset_text_leaves_walk_to_the_environment() {
    assert!(!parse_ini_text(&default_controls_ini_text(false)).contains_key("walk"));
}

#[test]
fn modifier_vks_match_left_and_right_host_keys() {
    // Host reports VK_LSHIFT (0xA0), VK_RCONTROL (0xA3), VK_LMENU (0xA4)
    let keys = [ks(0xA0), ks(0xA3), ks(0xA4)];
    assert!(key_held(&keys, 0x10), "generic SHIFT must match VK_LSHIFT");
    assert!(
        key_held(&keys, 0xA0),
        "explicit LSHIFT must match VK_LSHIFT"
    );
    assert!(
        !key_held(&keys, 0xA1),
        "explicit RSHIFT must not match VK_LSHIFT"
    );
    assert!(key_held(&keys, 0x11), "generic CTRL must match VK_RCONTROL");
    assert!(key_held(&keys, 0x12), "generic ALT must match VK_LMENU");
}

fn default_bindings() -> Bindings {
    Bindings {
        buttons: vec![
            (0x1B, MENU),
            (b'V', VIEW),
            (0x10, A),
            (0x0D, A),
            (0x20, X),
            (b'R', B),
            (0x08, B),
            (b'F', Y),
            (b'E', RIGHT),
            (0x27, RIGHT),
            (0x09, LEFT_SHOULDER),
            (b'Q', RIGHT_SHOULDER),
            (0x11, LEFT_STICK),
            (b'C', RIGHT_STICK),
        ],
        focus_vks: vec![0x14],
        left_trigger_vk: b'Z',
        right_trigger_vk: b'X',
        move_up: vec![b'W'],
        move_down: vec![b'S'],
        move_left: vec![b'A'],
        move_right: vec![b'D'],
        handbrake_vk: 0x20,
        right_stick_mouse_vk: 0x12,
        right_stick_up: vec![b'I'],
        right_stick_down: vec![b'K'],
        right_stick_left: vec![b'J'],
        right_stick_right: vec![b'L'],
        walk_vks: Vec::new(),
        horn_vks: Vec::new(),
        radio_vks: Vec::new(),
        headlights_vks: Vec::new(),
        left_drag_vks: Vec::new(),
        right_drag_vks: Vec::new(),
        flight: FlightBinds::default(),
    }
}

fn keys_of(
    bound: &[(luna_core::pad::PadControl, Vec<u8>)],
    control: luna_core::pad::PadControl,
) -> Vec<u8> {
    bound
        .iter()
        .find(|(c, _)| *c == control)
        .map(|(_, keys)| keys.clone())
        .unwrap_or_default()
}

#[test]
fn prompts_get_the_keys_that_drive_each_control() {
    use luna_core::pad::PadControl as C;
    let bound = bound_keys_of(&default_bindings());
    // Issue #62: the prompts named the stand-in pad's keys (Y, X, C, F, ...)
    // while mouse & keyboard reads these.
    assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
    assert_eq!(keys_of(&bound, C::X), vec![0x20]);
    assert_eq!(keys_of(&bound, C::A), vec![0x10, 0x0D]);
    assert_eq!(keys_of(&bound, C::Right), vec![b'E', 0x27]);
    assert_eq!(keys_of(&bound, C::LeftStick), vec![0x11]);
    assert_eq!(keys_of(&bound, C::RightStick), vec![b'C', 0x04]);
    assert_eq!(keys_of(&bound, C::LeftShoulder), vec![0x09, 0x05]);
    assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01, b'X']);
    assert_eq!(keys_of(&bound, C::LeftTrigger), vec![0x02, b'Z']);
    assert_eq!(keys_of(&bound, C::LeftStickUp), vec![b'W']);
    assert_eq!(keys_of(&bound, C::RightStickUp), vec![b'I']);
    assert_eq!(keys_of(&bound, C::RightStickDown), vec![b'K']);
    assert_eq!(keys_of(&bound, C::RightStickLeft), vec![b'J']);
    assert_eq!(keys_of(&bound, C::RightStickRight), vec![b'L']);
}

#[test]
fn driving_prompts_reflect_vehicle_overrides_instead_of_on_foot_keys() {
    use luna_core::pad::PadControl as C;
    let map = parse_ini_text(
        "jump = SPACE\n\
         headlights = H\n\
         horn = E\n\
         radio_wheel = Q\n\
         interact = E\n\
         cover = Q\n\
         crouch = CTRL\n\
         move_up = W\n\
         move_down = S\n",
    );
    let cfg = build_bindings(&map);
    let on_foot = bound_keys_of(&cfg);
    assert_eq!(keys_of(&on_foot, C::X), vec![0x20]);

    let driving = bound_keys_driving_of(&cfg);
    // In a vehicle/boat, X is H (headlights / dock) and never Space (stolen by handbrake A).
    assert_eq!(keys_of(&driving, C::X), vec![b'H']);
    assert!(!keys_of(&driving, C::X).contains(&0x20));
    assert_eq!(keys_of(&driving, C::A).first().copied(), Some(0x20));
    assert_eq!(keys_of(&driving, C::LeftStick), vec![b'E']);
    assert_eq!(keys_of(&driving, C::Left).first().copied(), Some(b'Q'));
    // E is stolen by horn while driving, so D-pad Right leads with Arrow Right instead of E.
    assert_eq!(keys_of(&driving, C::Right).first().copied(), Some(0x27));
    assert!(!keys_of(&driving, C::Right).contains(&b'E'));
    assert_eq!(
        keys_of(&driving, C::RightTrigger).first().copied(),
        Some(b'W')
    );
    assert_eq!(
        keys_of(&driving, C::LeftTrigger).first().copied(),
        Some(b'S')
    );
    assert_eq!(
        keys_of(&driving, C::RightShoulder).first().copied(),
        Some(0x01)
    );
    assert_eq!(keys_of(&driving, C::LeftStickUp), vec![0x10]);
    assert_eq!(keys_of(&driving, C::LeftStickDown), vec![0x11]);

    // When headlights is unbound, driving X must still not claim Space (handbrake).
    let no_hl = build_bindings(&parse_ini_text("jump = SPACE\nheadlights = none\n"));
    let driving_no_hl = bound_keys_driving_of(&no_hl);
    assert!(!keys_of(&driving_no_hl, C::X).contains(&0x20));
}

#[test]
fn a_key_bound_twice_to_one_control_is_listed_once() {
    use luna_core::pad::PadControl as C;
    let mut cfg = default_bindings();
    cfg.buttons.push((b'F', Y));
    cfg.right_trigger_vk = 0x01;
    let bound = bound_keys_of(&cfg);
    assert_eq!(keys_of(&bound, C::Y), vec![b'F']);
    assert_eq!(keys_of(&bound, C::RightTrigger), vec![0x01]);
}

#[test]
fn parse_vk_supports_extended_keys() {
    assert_eq!(parse_vk("SHIFT"), Some(0x10));
    assert_eq!(parse_vk("LSHIFT"), Some(0xA0));
    assert_eq!(parse_vk("RCTRL"), Some(0xA3));
    assert_eq!(parse_vk("F5"), Some(0x74));
    assert_eq!(parse_vk("NUM0"), Some(0x60));
    assert_eq!(parse_vk("0x45"), Some(0x45));
}

#[test]
fn vk_name_round_trips_with_parse_vk() {
    for vk in [
        b'W', b'E', b'0', b'9', 0x20, 0x10, 0x11, 0x12, 0x09, 0x0D, 0x1B, 0x08, 0x25, 0x26, 0x27,
        0x28, 0x14, 0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22, 0x70, 0x7B, 0x60, 0x69, 0x6A, 0x6B, 0x6D,
        0x6E, 0x6F, 0xBD, 0xBB, 0xBC, 0xBE, 0xBF, 0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
        // Mouse buttons, left/right modifiers, F2-F11 and Num1-Num8.
        0x01, 0x02, 0x04, 0x05, 0x06, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x71, 0x72, 0x73, 0x74,
        0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    ] {
        let name = vk_name(vk);
        assert_eq!(
            parse_vk(&name),
            Some(vk),
            "round-trip failed for {vk:#x} ({name})"
        );
    }
}

/// Every alias string the key names have ever accepted stays pinned to
/// its code, so the one named table cannot quietly drop a spelling a
/// user's `controls.ini` may hold.
#[test]
fn parse_vk_aliases_pin_every_name() {
    let aliases: &[(&str, u8)] = &[
        ("Mouse1", 0x01),
        ("LMB", 0x01),
        ("LeftMouse", 0x01),
        ("Mouse2", 0x02),
        ("RMB", 0x02),
        ("RightMouse", 0x02),
        ("Mouse3", 0x04),
        ("MMB", 0x04),
        ("Mouse4", 0x05),
        ("XButton1", 0x05),
        ("Mouse5", 0x06),
        ("XButton2", 0x06),
        ("Space", 0x20),
        ("Spacebar", 0x20),
        ("Shift", 0x10),
        ("LShift", 0xA0),
        ("Left_Shift", 0xA0),
        ("LeftShift", 0xA0),
        ("RShift", 0xA1),
        ("Right_Shift", 0xA1),
        ("RightShift", 0xA1),
        ("Ctrl", 0x11),
        ("Control", 0x11),
        ("LCtrl", 0xA2),
        ("LControl", 0xA2),
        ("Left_Ctrl", 0xA2),
        ("LeftCtrl", 0xA2),
        ("RCtrl", 0xA3),
        ("RControl", 0xA3),
        ("Right_Ctrl", 0xA3),
        ("RightCtrl", 0xA3),
        ("Alt", 0x12),
        ("Menu", 0x12),
        ("LAlt", 0xA4),
        ("LMenu", 0xA4),
        ("Left_Alt", 0xA4),
        ("LeftAlt", 0xA4),
        ("RAlt", 0xA5),
        ("RMenu", 0xA5),
        ("Right_Alt", 0xA5),
        ("RightAlt", 0xA5),
        ("Tab", 0x09),
        ("Enter", 0x0D),
        ("Return", 0x0D),
        ("Esc", 0x1B),
        ("Escape", 0x1B),
        ("Backspace", 0x08),
        ("Back", 0x08),
        ("Up", 0x26),
        ("Arrow_Up", 0x26),
        ("Down", 0x28),
        ("Arrow_Down", 0x28),
        ("Left", 0x25),
        ("Arrow_Left", 0x25),
        ("Right", 0x27),
        ("Arrow_Right", 0x27),
        ("CapsLock", 0x14),
        ("Caps", 0x14),
        ("Insert", 0x2D),
        ("Ins", 0x2D),
        ("Delete", 0x2E),
        ("Del", 0x2E),
        ("Home", 0x24),
        ("End", 0x23),
        ("PageUp", 0x21),
        ("PgUp", 0x21),
        ("PageDown", 0x22),
        ("PgDn", 0x22),
        ("F1", 0x70),
        ("F2", 0x71),
        ("F3", 0x72),
        ("F4", 0x73),
        ("F5", 0x74),
        ("F6", 0x75),
        ("F7", 0x76),
        ("F8", 0x77),
        ("F9", 0x78),
        ("F10", 0x79),
        ("F11", 0x7A),
        ("F12", 0x7B),
        ("Num0", 0x60),
        ("Numpad0", 0x60),
        ("Num1", 0x61),
        ("Numpad1", 0x61),
        ("Num2", 0x62),
        ("Numpad2", 0x62),
        ("Num3", 0x63),
        ("Numpad3", 0x63),
        ("Num4", 0x64),
        ("Numpad4", 0x64),
        ("Num5", 0x65),
        ("Numpad5", 0x65),
        ("Num6", 0x66),
        ("Numpad6", 0x66),
        ("Num7", 0x67),
        ("Numpad7", 0x67),
        ("Num8", 0x68),
        ("Numpad8", 0x68),
        ("Num9", 0x69),
        ("Numpad9", 0x69),
        ("NumMultiply", 0x6A),
        ("NumpadMultiply", 0x6A),
        ("Num*", 0x6A),
        ("NumAdd", 0x6B),
        ("NumpadAdd", 0x6B),
        ("NumPlus", 0x6B),
        ("Num+", 0x6B),
        ("NumSubtract", 0x6D),
        ("NumpadSubtract", 0x6D),
        ("NumMinus", 0x6D),
        ("Num-", 0x6D),
        ("NumDecimal", 0x6E),
        ("NumpadDecimal", 0x6E),
        ("Num.", 0x6E),
        ("NumDivide", 0x6F),
        ("NumpadDivide", 0x6F),
        ("Num/", 0x6F),
        ("Minus", 0xBD),
        ("-", 0xBD),
        ("Equals", 0xBB),
        ("Plus", 0xBB),
        ("=", 0xBB),
        ("Comma", 0xBC),
        (",", 0xBC),
        ("Period", 0xBE),
        ("Dot", 0xBE),
        (".", 0xBE),
        ("Slash", 0xBF),
        ("/", 0xBF),
        ("Semicolon", 0xBA),
        (";", 0xBA),
        ("LBracket", 0xDB),
        ("[", 0xDB),
        ("RBracket", 0xDD),
        ("]", 0xDD),
        ("Backslash", 0xDC),
        ("\\", 0xDC),
        ("Grave", 0xC0),
        ("Tilde", 0xC0),
        ("`", 0xC0),
        ("Quote", 0xDE),
        ("'", 0xDE),
    ];
    for &(name, vk) in aliases {
        assert_eq!(parse_vk(name), Some(vk), "{name}");
        assert_eq!(
            parse_vk(&name.to_ascii_lowercase()),
            Some(vk),
            "{name} lower"
        );
    }
    // The canonical name of each code is the table's, and parses back.
    for &(name, vk) in aliases {
        assert_eq!(parse_vk(&vk_name(vk)), Some(vk), "canonical of {name}");
    }
}

#[test]
fn upsert_ini_key_preserves_comments_and_deduplicates_aliases() {
    let raw = "# User comment\n[Controls]\na = Shift\nsensitivity = 1.5\njump = Space\n";
    let updated = upsert_ini_key(raw, "sprint", &["a"], "Ctrl");
    assert!(updated.contains("# User comment"));
    assert!(updated.contains("[Controls]"));
    assert!(updated.contains("sprint = Ctrl"));
    assert!(!updated.contains("a = Shift"));
    assert!(updated.contains("sensitivity = 1.5"));
    let parsed = parse_ini_text(&updated);
    assert_eq!(parsed.get("sprint").map(String::as_str), Some("Ctrl"));
    assert!(!parsed.contains_key("a"));
}

#[test]
fn unbound_value_clears_control_binding() {
    let map = parse_ini_text("jump = none\nsprint = unbound\nshoot_key = none\n");
    let b = build_bindings(&map);
    assert!(!b.buttons.iter().any(|&(_, bit)| bit == X));
    assert!(!b.buttons.iter().any(|&(vk, bit)| bit == A && vk == 0x10));
    assert_eq!(b.right_trigger_vk, 0);
}

#[test]
fn focus_presses_ls_and_rs_and_mouse4_override_suppresses_default_lb() {
    // Default: CapsLock presses LS + RS, while Mouse4 keeps default LB.
    let def = build_bindings(&HashMap::new());
    assert_eq!(
        eval_buttons(&def, &[ks(0x14)], 0, false, false, false),
        LEFT_STICK | RIGHT_STICK
    );
    assert_eq!(
        eval_buttons(&def, &[], MB_X1, false, false, false),
        LEFT_SHOULDER
    );

    // Rebound to Mouse4: Mouse4 presses LS + RS only (does not also trigger LB).
    let map = parse_ini_text("focus = Mouse4\n");
    let b = build_bindings(&map);
    assert_eq!(
        eval_buttons(&b, &[], MB_X1, false, false, false),
        LEFT_STICK | RIGHT_STICK
    );
    assert_eq!(
        eval_buttons(&b, &[], MB_X2, false, false, false),
        RIGHT_SHOULDER
    );
    assert_eq!(parse_vk("Mouse4"), Some(0x05));
    assert_eq!(parse_vk("Mouse5"), Some(0x06));
    assert_eq!(vk_name(0x05), "Mouse4");
    assert_eq!(vk_name(0x06), "Mouse5");
}

#[test]
fn melee_alias_and_mouse_button_trigger_binds() {
    assert_eq!(parse_vk("Mouse1"), Some(0x01));
    assert_eq!(parse_vk("LMB"), Some(0x01));
    assert_eq!(parse_vk("Mouse2"), Some(0x02));
    assert_eq!(vk_name(0x01), "Mouse1");
    assert_eq!(vk_name(0x02), "Mouse2");
    // `melee = Mouse4`: Mouse4 presses X (melee), not the LB fallback.
    let map = parse_ini_text("melee = Mouse4\n");
    let b = build_bindings(&map);
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), X);
    // `right_stick_left = Mouse4`: Mouse4 moves the right stick only, and
    // no longer also presses the LB fallback (the weapon wheel).
    let b = build_bindings(&parse_ini_text("right_stick_left = Mouse4\n"));
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), 0);
    assert_eq!(
        eval_buttons(&b, &[], MB_X2, false, false, false),
        RIGHT_SHOULDER
    );
    // The prompts agree: Mouse4 shows on the right-stick row, not on LB.
    use luna_core::pad::PadControl as C;
    let bound = bound_keys_of(&b);
    assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
    assert_eq!(keys_of(&bound, C::RightStickLeft), vec![0x05]);
    assert!(keys_of(&bound, C::RightShoulder).contains(&0x06));
    // `rt = Mouse4`: the trigger claims Mouse4, so the LB prompt drops it too.
    let map = parse_ini_text("rt = Mouse4\n");
    let b = build_bindings(&map);
    assert_eq!(b.right_trigger_vk, 0x05);
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, false), 0);
}

#[test]
fn melee_adds_a_key_for_x_beside_jump() {
    let mouse4 = |b: &Bindings| eval_buttons(b, &[], MB_X1, false, false, false);
    let space = |b: &Bindings| eval_buttons(b, &[ks(0x20)], 0, false, false, false);
    // An explicit X binding and a separate melee binding both emit X.
    let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = Mouse4\n"));
    assert_eq!(mouse4(&b), X, "Mouse4 presses X, not LB");
    assert_eq!(space(&b), X, "Space still jumps");
    // Melee alone keeps jump's default key.
    let b = build_bindings(&parse_ini_text("melee = Mouse4\n"));
    assert_eq!(space(&b), X, "Space still jumps");
    // Each is cleared on its own.
    let b = build_bindings(&parse_ini_text("jump = none\nmelee = Mouse4\n"));
    assert_eq!(mouse4(&b), X);
    assert_eq!(space(&b), 0);
    let b = build_bindings(&parse_ini_text("jump = SPACE\nmelee = none\n"));
    assert_eq!(space(&b), X);
}

#[test]
fn driving_space_maps_to_a_handbrake_without_on_foot_binding() {
    let cfg = default_bindings();
    let buttons = eval_buttons(&cfg, &[ks(0x20)], 0, true, false, false);
    assert_ne!(
        buttons & A,
        0,
        "Space should press A handbrake while driving"
    );
    assert_eq!(
        buttons & X,
        0,
        "Space must not also trigger on-foot X binding"
    );
}

#[test]
fn driving_rmb_does_not_strobe_lb_while_lmb_fires_rb() {
    let cfg = default_bindings();
    let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
    apply_driving_overrides(
        &cfg,
        &[],
        MB_RIGHT,
        false,
        false,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut ly,
    );
    assert_eq!(
        buttons & LEFT_SHOULDER,
        0,
        "RMB must not press LB while driving"
    );
    assert_eq!(
        lt, 0.0,
        "RMB must not apply brake trigger in keyboard driving"
    );

    apply_driving_overrides(
        &cfg,
        &[],
        MB_LEFT,
        false,
        false,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut ly,
    );
    assert_ne!(
        buttons & RIGHT_SHOULDER,
        0,
        "LMB should press RB while driving"
    );

    let mut wheel_buttons = 0u32;
    apply_driving_overrides(
        &cfg,
        &[],
        MB_LEFT,
        true,
        false,
        &mut wheel_buttons,
        &mut lt,
        &mut rt,
        &mut ly,
    );
    assert_eq!(
        wheel_buttons & RIGHT_SHOULDER,
        0,
        "LMB must not press RB while the radial wheel is open"
    );

    // In Cinematic Camera, RMB / LMB stay LT / RT for Auto Drive speed controls.
    let (mut cin_buttons, mut cin_lt, mut cin_rt, mut cin_ly) = (0u32, 1.0, 1.0, 0.0);
    apply_driving_overrides(
        &cfg,
        &[],
        MB_LEFT | MB_RIGHT,
        false,
        true,
        &mut cin_buttons,
        &mut cin_lt,
        &mut cin_rt,
        &mut cin_ly,
    );
    assert_eq!((cin_buttons, cin_lt, cin_rt), (0, 1.0, 1.0));
}

#[test]
fn passenger_lmb_adds_rb_fire_unless_wheel_open_or_rt_bound_to_mouse() {
    let cfg = default_bindings();
    let mut buttons = 0u32;
    apply_passenger_fire(&cfg, MB_LEFT | MB_RIGHT, false, &mut buttons);
    assert_eq!(
        buttons, RIGHT_SHOULDER,
        "passenger LMB must add RB vehicle fire while RMB stays LT aim"
    );

    let mut wheel_buttons = 0u32;
    apply_passenger_fire(&cfg, MB_LEFT, true, &mut wheel_buttons);
    assert_eq!(
        wheel_buttons, 0,
        "passenger LMB must not switch panels (RB) while the radial wheel is open"
    );

    let mut rmb_only = 0u32;
    apply_passenger_fire(&cfg, MB_RIGHT, false, &mut rmb_only);
    assert_eq!(rmb_only, 0);

    let mut custom = cfg.clone();
    custom.right_trigger_vk = 0x05; // Mouse4
    let mut custom_buttons = 0u32;
    apply_passenger_fire(&custom, MB_LEFT, false, &mut custom_buttons);
    assert_eq!(
        custom_buttons, 0,
        "rebound mouse RT frees LMB from passenger RB fire"
    );
}

#[test]
fn driving_radial_wheel_keeps_mouse_triggers_without_ws_latching() {
    let cfg = default_bindings();

    // While driving with the radial wheel open, on-foot mouse triggers
    // (RMB -> LT, LMB -> RT) stay intact for cycling items in a slot,
    // and LMB must not fire RB.
    let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 1.0, 0.0, 0.0);
    apply_driving_overrides(
        &cfg,
        &[],
        MB_RIGHT,
        true,
        false,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut ly,
    );
    assert_eq!((buttons, lt, rt), (0, 1.0, 0.0));

    let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 1.0, 0.0);
    apply_driving_overrides(
        &cfg,
        &[],
        MB_LEFT,
        true,
        false,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut ly,
    );
    assert_eq!((buttons, lt, rt), (0, 0.0, 1.0));

    // Holding W / S while the radial wheel is open must not latch RT / LT
    // (which would otherwise block fresh LMB / RMB clicks or cycle items).
    let ws = [ks(b'W'), ks(b'S')];
    for cinematic in [false, true] {
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.0);
        apply_driving_overrides(
            &cfg,
            &ws,
            0,
            true,
            cinematic,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(
            (buttons, lt, rt),
            (0, 0.0, 0.0),
            "W/S must not drive LT/RT while radial wheel is open (cinematic={cinematic})"
        );
    }
}

#[test]
fn driving_preserves_gas_brake_and_motorcycle_lean() {
    let cfg = default_bindings();
    let keys = [ks(b'W'), ks(0xA0)];
    let mut buttons = eval_buttons(&cfg, &keys, 0, true, false, false);
    let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.0);
    apply_driving_overrides(
        &cfg,
        &keys,
        0,
        false,
        false,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut ly,
    );
    assert_eq!((lt, rt, ly), (0.0, 1.0, 1.0));
    assert_eq!(
        buttons & A,
        0,
        "Shift lean should suppress on-foot A binding"
    );
}

#[test]
fn driving_handbrake_sends_a_normally_and_yields_to_x_in_cinematic_mode() {
    let mut cfg = default_bindings();
    cfg.buttons.push((b'G', X));
    let space = [ks(0x20)];
    // On foot: Space remains X.
    assert_eq!(eval_buttons(&cfg, &space, 0, false, false, false), X);
    // Normal driving: Space becomes A (Handbrake) and suppresses X.
    assert_eq!(eval_buttons(&cfg, &space, 0, true, false, false), A);
    // Normal driving with secondary X key held simultaneously: keeps both A and X.
    let space_and_g = [ks(0x20), ks(b'G')];
    assert_eq!(
        eval_buttons(&cfg, &space_and_g, 0, true, false, false),
        A | X
    );
    // Cinematic camera in vehicle: Space yields back to X (Enable Auto Drive).
    assert_eq!(eval_buttons(&cfg, &space, 0, true, true, false), X);
    // Mouse4 bound to handbrake: stays LB on foot, pulls pure handbrake (A) while driving.
    let mut mb_cfg = default_bindings();
    mb_cfg.handbrake_vk = 0x05;
    assert_eq!(
        eval_buttons(&mb_cfg, &[], MB_X1, false, false, false),
        LEFT_SHOULDER
    );
    assert_eq!(eval_buttons(&mb_cfg, &[], MB_X1, true, false, false), A);
}

#[test]
fn auto_center_mode_parses_all_aliases_and_normalizes_right_stick() {
    assert_eq!(AutoCenterMode::parse("auto"), Some(AutoCenterMode::Auto));
    assert_eq!(AutoCenterMode::parse("pc"), Some(AutoCenterMode::Auto));
    assert_eq!(AutoCenterMode::parse("0"), Some(AutoCenterMode::Off));
    assert_eq!(AutoCenterMode::parse("off"), Some(AutoCenterMode::Off));
    assert_eq!(AutoCenterMode::parse("1"), Some(AutoCenterMode::On));
    assert_eq!(AutoCenterMode::parse("true"), Some(AutoCenterMode::On));
    assert_eq!(AutoCenterMode::parse("invalid"), None);

    assert_eq!(normalize_unit_circle(1.0, 0.0), (1.0, 0.0));

    let defaults = build_bindings(&HashMap::new());
    assert_eq!(
        keyboard_right_stick(&defaults, &[ks(b'I')], 0, false),
        (0.0, 1.0)
    );
    assert_eq!(
        keyboard_right_stick(&defaults, &[ks(b'K')], 0, false),
        (0.0, -1.0)
    );
    assert_eq!(
        keyboard_right_stick(&defaults, &[ks(b'J')], 0, false),
        (-1.0, 0.0)
    );
    assert_eq!(
        keyboard_right_stick(&defaults, &[ks(b'L')], 0, false),
        (1.0, 0.0)
    );
    let (x, y) = keyboard_right_stick(&defaults, &[ks(b'I'), ks(b'L')], 0, false);
    assert!((x.hypot(y) - 1.0).abs() < 1e-5);

    let custom = build_bindings(&parse_ini_text(
        "right_stick_up = U\nright_stick_down = N\nright_stick_left = H\nright_stick_right = K\n",
    ));
    assert_eq!(
        keyboard_right_stick(&custom, &[ks(b'U')], 0, false),
        (0.0, 1.0)
    );
    assert_eq!(
        keyboard_right_stick(&custom, &[ks(b'K')], 0, false),
        (1.0, 0.0)
    );

    // A mouse button bound to a direction moves the stick like a key.
    let mouse = build_bindings(&parse_ini_text("right_stick_left = Mouse4\n"));
    assert_eq!(keyboard_right_stick(&mouse, &[], MB_X1, false), (-1.0, 0.0));
    assert_eq!(keyboard_right_stick(&mouse, &[], 0, false), (0.0, 0.0));
    let (dx, dy) = normalize_unit_circle(1.0, 1.0);
    assert!((dx.hypot(dy) - 1.0).abs() < 1e-5);
}

#[test]
fn modern_default_binds_no_flight_or_drag_keys() {
    let b = build_bindings(&HashMap::new());
    assert!(!b.flight.any());
    assert!(b.left_drag_vks.is_empty() && b.right_drag_vks.is_empty());
    // An explicitly selected Modern PC profile can omit its bindings.
    assert_eq!(
        infer_profile(&parse_ini_text("profile = modern\n")),
        Profile::Modern
    );
    let mut modern = HashMap::new();
    modern.insert("profile".to_owned(), "modern".to_owned());
    assert_eq!(with_preset_additions(&modern, Profile::Modern), modern);
}

#[test]
fn classic_preset_flies_with_letter_keys_and_the_numpad() {
    let b = build_bindings(&preset_entries(Profile::Classic));
    let f = &b.flight;
    assert_eq!(f.throttle_up, vec![b'W', 0x6B]);
    assert_eq!(f.throttle_down, vec![b'S', 0x6D]);
    assert_eq!(f.yaw_left, vec![b'A', 0x67]);
    assert_eq!(f.yaw_right, vec![b'D', 0x69]);
    assert_eq!(f.pitch_down, vec![0x68, b'I']);
    assert_eq!(f.pitch_up, vec![0x65, b'K']);
    assert_eq!(f.roll_left, vec![0x64, b'J']);
    assert_eq!(f.roll_right, vec![0x66, b'L']);
    assert_eq!(f.fire, vec![0x20, 0x60]);
    assert_eq!(f.gear, vec![b'G']);
    // No key does two flight actions.
    let all: Vec<u8> = f.all().collect();
    let mut unique = all.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(
        all.len(),
        unique.len(),
        "a key is bound to two flight actions: {all:?}"
    );
    assert_eq!(b.left_drag_vks, vec![0x05]);
    assert_eq!(b.right_drag_vks, vec![b'R', 0x06]);
    for k in PRESET_ADDITIONS {
        assert!(
            CLASSIC_PRESET.iter().any(|&(n, _)| n == *k),
            "{k} is not in the preset"
        );
        assert!(
            CONTROLS
                .iter()
                .any(|m| m.key == *k && m.default_text == "none"),
            "{k}: unbound by default"
        );
    }
}

#[test]
fn a_classic_file_from_before_the_flight_keys_stays_classic_and_takes_them() {
    // The user's file: profile = classic with the layout as it shipped.
    let mut old = preset_entries(Profile::Classic);
    for k in PRESET_ADDITIONS {
        old.remove(*k);
    }
    old.insert("profile".to_owned(), "classic".to_owned());
    assert_eq!(infer_profile(&old), Profile::Classic);
    let filled = with_preset_additions(&old, Profile::Classic);
    assert_eq!(
        filled.get("flight_pitch_down").map(String::as_str),
        Some("NUM8, I")
    );
    assert_eq!(
        filled.get("left_stick_drag").map(String::as_str),
        Some("MOUSE4")
    );
    // Without the profile line, the old exact layout is Classic PC too.
    old.remove("profile");
    assert_eq!(infer_profile(&old), Profile::Classic);
    // An edited old binding is still Custom; additions are not forced on Custom.
    old.insert("jump".to_owned(), "J".to_owned());
    assert_eq!(infer_profile(&old), Profile::Custom);
    assert!(
        !build_bindings(&with_preset_additions(&old, Profile::Custom))
            .flight
            .any()
    );
    // A flight key the user cleared is respected (not refilled): Custom.
    let mut cleared = preset_entries(Profile::Classic);
    cleared.insert("profile".to_owned(), "classic".to_owned());
    cleared.insert("flight_pitch_down".to_owned(), "none".to_owned());
    assert_eq!(infer_profile(&cleared), Profile::Custom);
}

#[test]
fn stock_classic_flight_bindings_upgrade_and_custom_bindings_stay() {
    let mut stock = preset_entries(Profile::Classic);
    for &(key, value) in PREVIOUS_CLASSIC_FLIGHT {
        stock.insert(key.into(), value.into());
    }
    stock.insert("profile".into(), "classic".into());

    let load = |entries: &mut HashMap<String, String>| {
        let mut text = entries
            .iter()
            .map(|(key, value)| format!("{key} = {value}\n"))
            .collect();
        load_profile(&mut text, entries)
    };
    let mut custom = stock.clone();
    custom.insert("flight_pitch_up".into(), "T".into());
    assert_eq!(load(&mut custom), Profile::Custom);
    assert_eq!(build_bindings(&custom).flight.pitch_up, vec![b'T']);

    let mut compact = stock.clone();
    compact.remove("flight_pitch_up");
    compact.insert("flightpitchup".into(), "T".into());
    assert_eq!(load(&mut compact), Profile::Custom);
    assert_eq!(build_bindings(&compact).flight.pitch_up, vec![b'T']);

    let mut older = stock.clone();
    older.insert("right_stick_drag".into(), "MOUSE5".into());
    assert_eq!(load(&mut older), Profile::Classic);
    assert_eq!(
        build_bindings(&older),
        build_bindings(&preset_entries(Profile::Classic))
    );

    assert_eq!(load(&mut stock), Profile::Classic);
    assert_eq!(
        build_bindings(&stock),
        build_bindings(&preset_entries(Profile::Classic))
    );
}

#[test]
fn switching_to_modern_removes_flight_and_drag_keys() {
    let mut text = "sensitivity = 2.0\nflight_pitch_down = NUM8\nleft_stick_drag = MOUSE4\nprofile = classic\n".to_owned();
    let mut entries = parse_ini_text(&text);
    apply_profile_to(&mut text, &mut entries, Profile::Modern);
    let parsed = parse_ini_text(&text);
    assert!(!parsed.contains_key("flight_pitch_down"));
    assert!(!parsed.contains_key("left_stick_drag"));
    assert_eq!(parsed.get("sensitivity").map(String::as_str), Some("2.0"));
    apply_profile_to(&mut text, &mut entries, Profile::Classic);
    let parsed = parse_ini_text(&text);
    assert_eq!(
        parsed.get("flight_roll_right").map(String::as_str),
        Some("NUM6, L")
    );
    assert_eq!(infer_profile(&parsed), Profile::Classic);
}

fn fly(b: &Bindings, keys: &[KeyState], mb: u32) -> (u32, f32, f32, f32, f32) {
    let mut buttons = eval_flight_buttons(b, keys, mb, true);
    let (mut lt, mut rt) = (0.0, 0.0);
    let mut lx = 0.0;
    let mut ly = 0.0;
    apply_flight_overrides(
        b,
        keys,
        mb,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut lx,
        &mut ly,
    );
    (buttons, lt, rt, lx, ly)
}

#[test]
fn pilot_seat_keys_map_to_console_pad_flight_controls() {
    let b = build_bindings(&preset_entries(Profile::Classic));
    // Pitch and roll stay independent of throttle.
    for vk in [0x68, b'I'] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, 1.0));
    }
    for vk in [0x65, b'K'] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 0.0, -1.0));
    }
    for vk in [0x64, b'J'] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, -1.0, 0.0));
    }
    for vk in [0x66, b'L'] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 0.0, 1.0, 0.0));
    }
    // Yaw sends the game's rudder buttons with the left stick centered.
    for vk in [b'A', 0x67] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (X, 0.0, 0.0, 0.0, 0.0));
    }
    for vk in [b'D', 0x69] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (B, 0.0, 0.0, 0.0, 0.0));
    }
    for vk in [b'W', 0x6B] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 0.0, 1.0, 0.0, 0.0));
    }
    for vk in [b'S', 0x6D] {
        assert_eq!(fly(&b, &[ks(vk)], 0), (0, 1.0, 0.0, 0.0, 0.0));
    }
    // Takeoff: keep W held and pull up with either pitch key, no mouse buttons.
    for vk in [0x65, b'K'] {
        let held = [ks(b'W'), ks(vk)];
        assert_eq!(fly(&b, &held, 0), (0, 0.0, 1.0, 0.0, -1.0));
        assert_eq!(keyboard_right_stick(&b, &held, 0, true), (0.0, 0.0));
    }
    // Helicopter: climb and pitch forward together, without mouse input.
    assert_eq!(fly(&b, &[ks(b'W'), ks(b'I')], 0), (0, 0.0, 1.0, 0.0, 1.0));
    assert_eq!(fly(&b, &[ks(b'S'), ks(b'I')], 0), (0, 1.0, 0.0, 0.0, 1.0));
    // Space / Num0 fire (RB), it does not jump / handbrake (A).
    for vk in [0x20, 0x60] {
        assert_eq!(fly(&b, &[ks(vk)], 0).0, RIGHT_SHOULDER);
    }
    // G landing gear (L3), not walk.
    assert_eq!(fly(&b, &[ks(b'G')], 0).0, LEFT_STICK);
    // LMB / RMB keep RT / LT (the triggers mnk_pad sets are not cleared).
    let (mut buttons, mut lt, mut rt, mut lx, mut ly) = (0, 1.0, 1.0, 0.0, 0.0);
    apply_flight_overrides(
        &b,
        &[],
        MB_LEFT | MB_RIGHT,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut lx,
        &mut ly,
    );
    assert_eq!((lt, rt), (1.0, 1.0));
    // Diagonals: nose up + roll right together.
    let (_, _, _, lx, ly) = fly(&b, &[ks(0x65), ks(0x66)], 0);
    assert_eq!((lx, ly), (1.0, -1.0));
    // The key and its numpad twin together do not double the stick.
    assert_eq!(fly(&b, &[ks(b'I'), ks(0x68)], 0).4, 1.0);
}

#[test]
fn flight_keys_win_over_their_on_foot_button_and_free_move_keys_still_steer() {
    // Custom: Num8 also bound to D-pad Up, W left as a move key only.
    let b = build_bindings(&parse_ini_text(
        "dpad_up = NUM8\nflight_pitch_down = NUM8\nflight_yaw_left = Q\n",
    ));
    let (buttons, _, rt, _, ly) = fly(&b, &[ks(0x68)], 0);
    assert_eq!(buttons & UP, 0, "Num8 flies, it does not press D-pad Up");
    assert_eq!(ly, 1.0);
    assert_eq!(rt, 0.0);
    // Q is yaw (X), not cover (RB); W still pushes the left stick.
    assert_eq!(fly(&b, &[ks(b'Q')], 0).0, X);
    assert_eq!(fly(&b, &[ks(b'W')], 0).4, 1.0);
    // Off the pilot seat nothing changes: Num8 is D-pad Up, Q is cover.
    assert_eq!(eval_buttons(&b, &[ks(0x68)], 0, false, false, false), UP);
    assert_eq!(
        eval_buttons(&b, &[ks(b'Q')], 0, false, false, false),
        RIGHT_SHOULDER
    );
}

#[test]
fn flight_keys_accept_the_compact_spelling_of_upstream_pr_794() {
    let b = build_bindings(&parse_ini_text(
        "FlightPitchDown = Num8\nflightyawleft = Q\nFlightFire = Mouse4, Space\nflightgear = G\n",
    ));
    assert_eq!(b.flight.pitch_down, vec![0x68]);
    assert_eq!(b.flight.yaw_left, vec![b'Q']);
    assert_eq!(parse_vk("NumAdd"), Some(0x6B));
    assert_eq!(vk_name(0x6D), "NumSubtract");
    assert_eq!(b.flight.fire, vec![0x05, 0x20]);
    assert_eq!(b.flight.gear, vec![b'G']);
    // Flying with a fire key: Space does not also jump, and Mouse4 is not LB.
    assert_eq!(fly(&b, &[ks(0x20)], 0).0, RIGHT_SHOULDER);
    assert_eq!(fly(&b, &[], MB_X1).0, RIGHT_SHOULDER);
}

#[test]
fn puzzle_drag_holds_its_place_and_turns_round_the_rim() {
    let range = 400.0;
    // 200 counts right: half a stick, held while the mouse rests.
    let p = drag_step((0.0, 0.0), 200.0, 0.0, range, false);
    assert!((p.0 - 0.5).abs() < 1e-6 && p.1 == 0.0);
    assert_eq!(drag_step(p, 0.0, 0.0, range, false), p);
    // Mouse up (negative counts) is stick up; invert_y flips it.
    assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, false).1 > 0.99);
    assert!(drag_step((0.0, 0.0), 0.0, -400.0, range, true).1 < -0.99);
    // Pushed past the rim it stays on the unit circle and turns with the mouse.
    let rim = drag_step((0.0, 0.0), 4000.0, 0.0, range, false);
    assert!((rim.0 - 1.0).abs() < 1e-6);
    let turned = drag_step(rim, 0.0, -400.0, range, false);
    assert!((turned.0.hypot(turned.1) - 1.0).abs() < 1e-5);
    assert!(turned.1 > 0.5, "moving up at the right rim turns it upward");
    // Output: tiny drags rest, others clear the dead zone keeping the angle.
    assert_eq!(drag_output((0.01, 0.0)), (0.0, 0.0));
    let o = drag_output((0.1, 0.1));
    assert!((o.0 - o.1).abs() < 1e-6 && o.0.hypot(o.1) > DRAG_DEAD_ZONE);
    let full = drag_output((1.0, 0.0));
    assert!((full.0 - 1.0).abs() < 1e-6);
}

#[test]
fn puzzle_drag_recenters_on_release_and_starts_from_the_center() {
    let mut slot = None;
    assert!(advance_drag(&mut slot, true, 400.0, 0.0, 400.0, false).is_some());
    let held = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false).unwrap();
    assert!(
        (held.0 - 1.0).abs() < 1e-5 && held.1 == 0.0,
        "held where the mouse left it"
    );
    assert_eq!(
        advance_drag(&mut slot, false, 50.0, 0.0, 400.0, false),
        None
    );
    assert_eq!(slot, None);
    let again = advance_drag(&mut slot, true, 0.0, 0.0, 400.0, false);
    assert_eq!(again, Some((0.0, 0.0)), "a new hold starts centered");
}

#[test]
fn radial_wheel_stick_discards_pre_open_delta_holds_slice_and_resets_on_close() {
    let mut wheel = RadialWheelStick::default();
    // Stale camera motion on the opening edge is discarded so the highlight starts centered.
    assert_eq!(wheel.advance(true, 300.0, -200.0), Some((0.0, 0.0)));
    // Tiny jitter stays inside the center rest zone.
    assert_eq!(wheel.advance(true, 4.0, -3.0), Some((0.0, 0.0)));
    // Crisp flick up-right (negative dy = up, never inverted) firmly clears the slot threshold.
    let flick = wheel.advance(true, 80.0, -80.0).unwrap();
    assert!(flick.0 > 0.5 && flick.1 > 0.5, "got {flick:?}");
    // Stopping the mouse holds the highlighted slice indefinitely (no 40 ms snap-back).
    for _ in 0..10 {
        assert_eq!(wheel.advance(true, 0.0, 0.0), Some(flick));
    }
    // Sliding smoothly around the rim downward selects bottom-right.
    let down = wheel.advance(true, 0.0, 240.0).unwrap();
    assert!(down.1 < -0.5, "got {down:?}");
    // Keyboard override recenters the mouse virtual stick cleanly.
    wheel.recenter();
    assert_eq!(wheel.advance(true, 0.0, 0.0), Some((0.0, 0.0)));
    // Closing the wheel resets state and returns None.
    assert_eq!(wheel.advance(false, 50.0, 50.0), None);
    assert!(!wheel.active);
    assert_eq!(wheel.pos, (0.0, 0.0));
}

#[test]
fn radial_wheel_activates_on_sustained_key_hold_and_latches_release_edge() {
    let mut wheel = RadialWheelStick::default();
    let t0 = 1_000_000u64;
    // Quick tap (< RADIAL_HOLD_DELAY_US) with hud_open == false does not hijack camera.
    assert_eq!(wheel.update_gate(true, false, true, t0), (false, false));
    assert_eq!(
        wheel.update_gate(true, false, true, t0 + RADIAL_HOLD_DELAY_US - 1),
        (false, false)
    );
    assert_eq!(
        wheel.update_gate(true, false, false, t0 + 120_000),
        (false, false)
    );

    // Sustained Tab / driving Q hold activates wheel even without HUD_QUICK_SELECT.
    let t1 = 2_000_000u64;
    assert_eq!(wheel.update_gate(true, false, true, t1), (false, false));
    assert_eq!(
        wheel.update_gate(true, false, true, t1 + RADIAL_HOLD_DELAY_US),
        (true, true)
    );
    // Opening edge discards stale camera motion, then flick locks onto top-left slice.
    assert_eq!(wheel.advance(true, 200.0, 200.0), Some((0.0, 0.0)));
    let chosen = wheel.advance(true, -90.0, -90.0).unwrap();
    assert!(chosen.0 < -0.5 && chosen.1 > 0.5, "got {chosen:?}");

    // Releasing Tab latches the chosen slice across RADIAL_RELEASE_LATCH_US so the
    // title confirms the weapon/radio slot on its release read, then clears cleanly.
    let t_rel = t1 + RADIAL_HOLD_DELAY_US + 50_000;
    assert_eq!(wheel.update_gate(true, false, false, t_rel), (true, true));
    assert_eq!(wheel.advance(true, 100.0, 100.0), Some(chosen));
    assert_eq!(
        wheel.update_gate(true, false, false, t_rel + RADIAL_RELEASE_LATCH_US + 1),
        (false, false)
    );
    assert_eq!(wheel.advance(false, 0.0, 0.0), None);
}

#[test]
fn stepped_radio_menu_emits_single_non_persistent_pulses_on_swipe_and_scroll() {
    let mut radio = SteppedMenuStick::default();
    let t0 = 1_000_000u64;
    // Quick Q tap (< RADIAL_HOLD_DELAY_US) does not hijack the camera.
    assert!(!radio.update_gate(true, true, t0));
    assert!(!radio.update_gate(true, true, t0 + RADIAL_HOLD_DELAY_US - 1));
    assert!(!radio.update_gate(true, false, t0 + 120_000));

    // Sustained Q hold activates stepped navigation; opening edge discards pre-open delta.
    let t1 = 2_000_000u64;
    assert!(!radio.update_gate(true, true, t1));
    let t_open = t1 + RADIAL_HOLD_DELAY_US;
    assert!(radio.update_gate(true, true, t_open));
    assert_eq!(
        radio.advance(true, 400.0, -300.0, 0, t_open),
        Some((0.0, 0.0))
    );

    // Small drift stays at neutral (0, 0).
    let t_drift = t_open + 16_000;
    assert_eq!(
        radio.advance(true, 20.0, 15.0, 0, t_drift),
        Some((0.0, 0.0))
    );

    // Horizontal swipe right crosses RADIO_STEP_X and emits ONE finite pulse (+1, 0),
    // then automatically returns to (0, 0) once RADIO_PULSE_US expires (never stuck!).
    let t_swipe = t_drift + 16_000;
    assert_eq!(
        radio.advance(true, RADIO_STEP_X, 10.0, 0, t_swipe),
        Some((1.0, 0.0))
    );
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 0, t_swipe + RADIO_PULSE_US - 1),
        Some((1.0, 0.0))
    );
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 0, t_swipe + RADIO_PULSE_US),
        Some((0.0, 0.0)),
        "pulse must return to neutral instead of holding joystick continuously"
    );

    // Extra mouse tail during cooldown does not double-step.
    let t_cool = t_swipe + RADIO_PULSE_US + RADIO_COOLDOWN_US / 2;
    assert_eq!(radio.advance(true, 200.0, 0.0, 0, t_cool), Some((0.0, 0.0)));

    // After cooldown, a deliberate vertical swipe up emits ONE (0, +1) section pulse.
    let t_vert = t_swipe + RADIO_PULSE_US + RADIO_COOLDOWN_US + 1_000;
    assert_eq!(
        radio.advance(true, 10.0, -RADIO_STEP_Y, 0, t_vert),
        Some((0.0, 1.0))
    );
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 0, t_vert + RADIO_PULSE_US),
        Some((0.0, 0.0))
    );

    // Mouse scroll notches emit crisp horizontal pulses (-1 up / +1 down), with
    // rapid multi-notch spins separated by a RADIO_WHEEL_GAP_US neutral gap so
    // the title always sees distinct stick edges instead of one merged hold.
    let t_scroll = t_vert + RADIO_PULSE_US + RADIO_WHEEL_GAP_US + 1_000;
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 1, t_scroll),
        Some((-1.0, 0.0))
    );
    // Second notch arriving mid-pulse queues instead of extending the first pulse.
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 1, t_scroll + 8_000),
        Some((-1.0, 0.0))
    );
    // Neutral gap between pulse 1 and pulse 2.
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 0, t_scroll + RADIO_PULSE_US),
        Some((0.0, 0.0))
    );
    // Pulse 2 fires cleanly after RADIO_WHEEL_GAP_US.
    let t_scroll2 = t_scroll + RADIO_PULSE_US + RADIO_WHEEL_GAP_US;
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 0, t_scroll2),
        Some((-1.0, 0.0))
    );
    assert_eq!(
        radio.advance(true, 0.0, 0.0, 0, t_scroll2 + RADIO_PULSE_US),
        Some((0.0, 0.0))
    );
    // Reverse scroll emits (+1, 0).
    let t_scroll3 = t_scroll2 + RADIO_PULSE_US + RADIO_WHEEL_GAP_US;
    assert_eq!(
        radio.advance(true, 0.0, 0.0, -1, t_scroll3),
        Some((1.0, 0.0))
    );

    // Releasing Q resets immediately so free vehicle camera resumes without drift.
    assert!(!radio.update_gate(true, false, t_scroll3 + 100_000));
    assert_eq!(radio.advance(false, 0.0, 0.0, 0, t_scroll3 + 100_000), None);
}

#[cfg(windows)]
#[test]
fn f8_auto_center_cycle_requires_active_capture_and_stays_in_memory() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(false);
    let prev_hook = crate::vehicle::set_auto_center_hook_active_for_test(true);
    let prev_mode = AutoCenterMode::from_u8(VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed));

    VEHICLE_AUTO_CENTER_MODE.store(AutoCenterMode::Off as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(AutoCenterMode::Off);

    const TEST_RAW: usize = 0x10F8;
    let hwnd = TEST_RAW as windows_sys::Win32::Foundation::HWND;

    // Uncaptured F8 (e.g. during loading or alt-tab) must be ignored.
    assert!(!handle_window_message(hwnd, wm::WM_KEYDOWN, 0x77, 0));
    assert_eq!(
        VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed),
        AutoCenterMode::Off as u8
    );

    // Once actively captured, F8 cycles Off -> On in-memory without touching controls.ini.
    assert!(set_capture(hwnd, true));
    assert!(handle_window_message(hwnd, wm::WM_KEYDOWN, 0x77, 0));
    assert_eq!(
        VEHICLE_AUTO_CENTER_MODE.load(Ordering::Relaxed),
        AutoCenterMode::On as u8
    );

    VEHICLE_AUTO_CENTER_MODE.store(prev_mode as u8, Ordering::Relaxed);
    crate::vehicle::set_auto_center_mode(prev_mode);
    crate::vehicle::set_auto_center_hook_active_for_test(prev_hook);
}

#[test]
fn side_buttons_bound_to_a_drag_do_not_press_lb_rb_or_show_in_prompts() {
    let b = build_bindings(&preset_entries(Profile::Classic));
    assert_eq!(eval_buttons(&b, &[], MB_X1, false, false, true), 0);
    assert_eq!(eval_buttons(&b, &[], MB_X2, false, false, true), 0);
    use luna_core::pad::PadControl as C;
    let bound = bound_keys_of(&b);
    assert!(!keys_of(&bound, C::LeftShoulder).contains(&0x05));
    assert!(!keys_of(&bound, C::RightShoulder).contains(&0x06));
    // Modern PC default: the side buttons are still LB / RB.
    let d = default_bindings();
    assert_eq!(
        eval_buttons(&d, &[], MB_X1, false, false, true),
        LEFT_SHOULDER
    );
    assert_eq!(
        eval_buttons(&d, &[], MB_X2, false, false, true),
        RIGHT_SHOULDER
    );
}

#[test]
fn raw_input_retarget_and_capture_ownership_policies() {
    // Null HWND never triggers registration; initial non-null HWND does.
    assert!(!needs_raw_input_registration(0, 0, false));
    assert!(!needs_raw_input_registration(0, 0, true));
    assert!(!needs_raw_input_registration(0x1000, 0, true));
    assert!(needs_raw_input_registration(0, 0x1000, false));
    assert!(needs_raw_input_registration(0, 0x1000, true));

    // Same HWND never re-registers even with `force_retarget = true`.
    assert!(!needs_raw_input_registration(0x1000, 0x1000, false));
    assert!(!needs_raw_input_registration(0x1000, 0x1000, true));

    // Distinct HWND only retargets when `force_retarget = true`.
    assert!(!needs_raw_input_registration(0x1000, 0x2000, false));
    assert!(needs_raw_input_registration(0x1000, 0x2000, true));

    // Active capture ownership requires `captured == true`, non-null HWND, and exact match.
    assert!(!active_capture_matches(false, 0, 0));
    assert!(!active_capture_matches(false, 0x2000, 0x2000));
    assert!(!active_capture_matches(true, 0, 0));
    assert!(!active_capture_matches(true, 0, 0x1000));
    assert!(!active_capture_matches(true, 0x2000, 0));
    assert!(active_capture_matches(true, 0x2000, 0x2000));
    assert!(!active_capture_matches(true, 0x2000, 0x1000));

    // Window focus ownership rejects null HWNDs and falls back to RAW_INPUT_HWND when released for F10/map.
    assert!(!owns_window_focus(0, 0, 0));
    assert!(!owns_window_focus(0x2000, 0x2000, 0));
    assert!(owns_window_focus(0x2000, 0x1000, 0x2000));
    assert!(!owns_window_focus(0x2000, 0x1000, 0x1000));
    assert!(owns_window_focus(0, 0, 0x1000));
    assert!(owns_window_focus(0, 0x2000, 0x2000));
    assert!(!owns_window_focus(0, 0x2000, 0x1000));
}

#[cfg(windows)]
struct MockOsGuard;

#[cfg(windows)]
impl MockOsGuard {
    fn install() -> Self {
        let mut guard = MOCK_OS.lock_or_poison();
        *guard = Some(MockOsState {
            register_result: true,
            register_hook: None,
            raw_mouse_delta: None,
            ops: Vec::new(),
            thread_cursor_counts: HashMap::new(),
        });
        Self
    }

    fn set_register_result(ok: bool) {
        let mut guard = MOCK_OS.lock_or_poison();
        if let Some(mock) = guard.as_mut() {
            mock.register_result = ok;
        }
    }

    fn set_register_hook(hook: Option<RegisterHook>) {
        let mut guard = MOCK_OS.lock_or_poison();
        if let Some(mock) = guard.as_mut() {
            mock.register_hook = hook;
        }
    }

    fn set_raw_mouse_delta(delta: Option<(i32, i32)>) {
        let mut guard = MOCK_OS.lock_or_poison();
        if let Some(mock) = guard.as_mut() {
            mock.raw_mouse_delta = delta;
        }
    }

    fn take_ops() -> Vec<MockOsOp> {
        let mut guard = MOCK_OS.lock_or_poison();
        guard
            .as_mut()
            .map(|mock| std::mem::take(&mut mock.ops))
            .unwrap_or_default()
    }

    fn thread_cursor_counts(tid: std::thread::ThreadId) -> (usize, usize) {
        let guard = MOCK_OS.lock_or_poison();
        guard
            .as_ref()
            .and_then(|mock| mock.thread_cursor_counts.get(&tid).copied())
            .unwrap_or((0, 0))
    }
}

#[cfg(windows)]
impl Drop for MockOsGuard {
    fn drop(&mut self) {
        let mut guard = MOCK_OS.lock_or_poison();
        *guard = None;
    }
}

#[cfg(windows)]
struct CaptureStateReset {
    prev_presenter_handler: Option<luna_gpu::WindowMessageHandler>,
    install_presenter: bool,
    captured: bool,
    raw_input_hwnd: usize,
    capture_hwnd: usize,
    thread_hidden_by_hwnd: usize,
    mnk_live_enabled: bool,
    rebind_capturing: bool,
    map_released: bool,
    menu_open: bool,
    menu_capture: u8,
    mouse_buttons: u32,
    right_stick_mouse_active: bool,
    raw_delta: (i32, i32),
    wheel_notches: (i32, i32),
    raw_thread_mouse_active: bool,
}

#[cfg(windows)]
impl CaptureStateReset {
    fn save_and_reset(install_presenter: bool) -> Self {
        let _ = mnk_enabled();
        let prev_presenter_handler = if install_presenter {
            luna_gpu::on_presenter_message(Some(handle_window_message))
        } else {
            None
        };
        let saved = Self {
            prev_presenter_handler,
            install_presenter,
            captured: CAPTURED.load(Ordering::Relaxed),
            raw_input_hwnd: raw_input_hwnd(),
            capture_hwnd: CAPTURE_HWND.load(Ordering::Relaxed),
            thread_hidden_by_hwnd: thread_hidden_by_hwnd(),
            mnk_live_enabled: MNK_LIVE_ENABLED.load(Ordering::Relaxed),
            rebind_capturing: REBIND_CAPTURING.load(Ordering::Relaxed),
            map_released: MAP_RELEASED.load(Ordering::Relaxed),
            menu_open: crate::settings::is_open(),
            menu_capture: MENU_CAPTURE.load(Ordering::Relaxed),
            mouse_buttons: MOUSE_BUTTONS.raw_bits(),
            right_stick_mouse_active: RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed),
            raw_delta: RAW_DELTA.load(),
            wheel_notches: WHEEL_NOTCHES.snapshot(),
            raw_thread_mouse_active: RAW_THREAD_MOUSE_ACTIVE.load(Ordering::Relaxed),
        };
        MNK_LIVE_ENABLED.store(true, Ordering::Relaxed);
        REBIND_CAPTURING.store(false, Ordering::Relaxed);
        MAP_RELEASED.store(false, Ordering::Relaxed);
        crate::settings::set_menu_open_for_test(false);
        MENU_CAPTURE.store(MENU_CAP_IDLE, Ordering::Relaxed);
        CAPTURED.store(false, Ordering::Relaxed);
        RAW_THREAD_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
        *RAW_INPUT_HWND.lock_or_poison() = 0;
        CAPTURE_HWND.store(0, Ordering::Relaxed);
        set_thread_hidden_by_hwnd_for_test(0);
        MOUSE_BUTTONS.clear();
        RIGHT_STICK_MOUSE_ACTIVE.store(false, Ordering::Relaxed);
        RAW_DELTA.clear();
        WHEEL_NOTCHES.clear();
        saved
    }
}

#[cfg(windows)]
impl Drop for CaptureStateReset {
    fn drop(&mut self) {
        if self.install_presenter {
            let _ = luna_gpu::on_presenter_message(self.prev_presenter_handler);
        }
        CAPTURED.store(self.captured, Ordering::Relaxed);
        RAW_THREAD_MOUSE_ACTIVE.store(self.raw_thread_mouse_active, Ordering::Relaxed);
        *RAW_INPUT_HWND.lock_or_poison() = self.raw_input_hwnd;
        CAPTURE_HWND.store(self.capture_hwnd, Ordering::Relaxed);
        set_thread_hidden_by_hwnd_for_test(self.thread_hidden_by_hwnd);
        MNK_LIVE_ENABLED.store(self.mnk_live_enabled, Ordering::Relaxed);
        REBIND_CAPTURING.store(self.rebind_capturing, Ordering::Relaxed);
        MAP_RELEASED.store(self.map_released, Ordering::Relaxed);
        crate::settings::set_menu_open_for_test(self.menu_open);
        MENU_CAPTURE.store(self.menu_capture, Ordering::Relaxed);
        MOUSE_BUTTONS.set_raw_bits(self.mouse_buttons);
        RIGHT_STICK_MOUSE_ACTIVE.store(self.right_stick_mouse_active, Ordering::Relaxed);
        RAW_DELTA.store(self.raw_delta.0, self.raw_delta.1);
        WHEEL_NOTCHES.restore(self.wheel_notches);
    }
}

#[test]
fn controls_candidates_add_the_data_folder_last_and_each_place_once() {
    let bin = PathBuf::from("/larp/bin/controls.ini");
    let got = controls_candidates(
        vec![
            PathBuf::from("/larp/controls.ini"),
            bin.clone(),
            bin.clone(),
        ],
        std::path::Path::new("/data/7952987A/settings.ini"),
    );
    assert_eq!(
        got,
        vec![
            PathBuf::from("/larp/controls.ini"),
            bin,
            PathBuf::from("/data/7952987A/controls.ini"),
        ]
    );
}

#[test]
fn controls_candidates_take_a_folder_once_whatever_its_case_or_slashes() {
    let got = controls_candidates(
        vec![
            PathBuf::from(r"C:\Games\Larp\controls.ini"),
            PathBuf::from(r"c:\games\larp\CONTROLS.INI"),
            PathBuf::from("c:/Games/Larp/controls.ini"),
        ],
        std::path::Path::new(r"C:\GAMES\LARP\settings.ini"),
    );
    // The first spelling met is the one kept.
    assert_eq!(got, vec![PathBuf::from(r"C:\Games\Larp\controls.ini")]);
}

#[test]
fn first_controls_takes_the_first_readable_file_even_when_empty() {
    let root = std::env::temp_dir().join(format!("larp-controls-first-{}", std::process::id()));
    let (high, data) = (root.join("larp"), root.join("data").join("7952987A"));
    std::fs::create_dir_all(&high).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    let missing = root.join("bin").join("controls.ini");
    std::fs::write(data.join("controls.ini"), "sensitivity=2.5\n").unwrap();

    // Only the title's data folder has one: it is loaded, its keys read.
    let order = [
        missing.clone(),
        high.join("controls.ini"),
        data.join("controls.ini"),
    ];
    let (found, tried) = first_controls(&order);
    let (path, text) = found.unwrap();
    assert_eq!(path, data.join("controls.ini"));
    assert_eq!(
        parse_ini_text(&text).get("sensitivity").map(String::as_str),
        Some("2.5")
    );
    assert_eq!(tried.len(), 3);

    // An empty file earlier in the order wins: loaded (no warning), no keys.
    std::fs::write(high.join("controls.ini"), "").unwrap();
    let (found, tried) = first_controls(&order);
    let (path, text) = found.unwrap();
    assert_eq!(path, high.join("controls.ini"));
    assert!(parse_ini_text(&text).is_empty());
    assert_eq!(tried.len(), 2);

    // None anywhere: nothing loaded, every place tried.
    let none = [missing.clone(), root.join("nowhere").join("controls.ini")];
    assert_eq!(
        first_controls(&none),
        (None, none.iter().map(|p| p.display().to_string()).collect())
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn controls_candidates_skip_a_settings_file_with_no_folder() {
    let got = controls_candidates(
        vec![PathBuf::from("controls.ini")],
        std::path::Path::new("settings.ini"),
    );
    assert_eq!(got, vec![PathBuf::from("controls.ini")]);
}

#[cfg(windows)]
#[test]
fn syskeydown_f10_releases_mouse_capture_without_releasing_on_other_syskeys() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(false);

    const TEST_RAW: usize = 0x1001;
    let hwnd = TEST_RAW as windows_sys::Win32::Foundation::HWND;
    assert!(set_capture(hwnd, true));

    // Non-F10 system key (VK_MENU / Alt) must leave capture intact.
    assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x12, 0));
    assert!(mouse_captured());
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);

    // Windows delivers F10 via WM_SYSKEYDOWN: releases capture and arms handoff.
    assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x79, 0));
    assert!(!mouse_captured());
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_F10_PENDING);

    // Mouse motion before the 8 ms poll thread opens the menu must not re-capture early.
    assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!mouse_captured());

    // Once the menu opens, the handoff promotes to MENU_CAP_OPEN while staying released.
    crate::settings::set_menu_open_for_test(true);
    assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!mouse_captured());
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);

    // Closing the menu by any route restores mouse capture on the next mouse event.
    crate::settings::set_menu_open_for_test(false);
    assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert!(mouse_captured());
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);

    // If capture was already off before F10 (e.g. F6), opening/closing does not hijack it.
    assert!(!set_capture(hwnd, false));
    assert!(!handle_window_message(hwnd, wm::WM_KEYDOWN, 0x79, 0));
    crate::settings::set_menu_open_for_test(true);
    assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
    crate::settings::set_menu_open_for_test(false);
    assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!mouse_captured());

    // Losing focus while the menu is open cancels pending re-capture.
    assert!(set_capture(hwnd, true));
    assert!(!handle_window_message(hwnd, wm::WM_SYSKEYDOWN, 0x79, 0));
    crate::settings::set_menu_open_for_test(true);
    assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!handle_window_message(hwnd, wm::WM_KILLFOCUS, 0, 0));
    crate::settings::set_menu_open_for_test(false);
    assert!(!handle_window_message(hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!mouse_captured());
}

#[cfg(windows)]
#[test]
fn presenter_hwnd_captures_retargets_raw_input_and_handles_f10_focus_and_teardown() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(true);

    const TITLE_RAW: usize = 0x1001;
    const PRESENTER_RAW: usize = 0x2002;
    const NEXT_PRESENTER_RAW: usize = 0x3003;
    let title_hwnd = TITLE_RAW as windows_sys::Win32::Foundation::HWND;
    let presenter_hwnd = PRESENTER_RAW as windows_sys::Win32::Foundation::HWND;
    let next_presenter_hwnd = NEXT_PRESENTER_RAW as windows_sys::Win32::Foundation::HWND;

    // (a) Initial title HWND registration (plus failed registration does not latch).
    MockOsGuard::set_register_result(false);
    assert!(!handle_window_message(title_hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert_eq!(raw_input_hwnd(), 0);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::RegisterRaw(TITLE_RAW)]
    );

    MockOsGuard::set_register_result(true);
    assert!(!handle_window_message(title_hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert_eq!(raw_input_hwnd(), TITLE_RAW);
    assert!(!mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::RegisterRaw(TITLE_RAW)]
    );

    // Passive mouse move on presenter does not steal Raw Input before focus/click.
    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_MOUSEMOVE,
        0,
        0,
    ));
    assert_eq!(raw_input_hwnd(), TITLE_RAW);
    assert!(MockOsGuard::take_ops().is_empty());

    // (b) Clicking PRESENTER_HWND captures on PRESENTER_HWND and retargets Raw Input.
    assert!(luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_LBUTTONDOWN,
        1,
        0,
    ));
    assert!(mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
    assert_eq!(raw_input_hwnd(), PRESENTER_RAW);
    assert_eq!(MOUSE_BUTTONS.held_live() & MB_LEFT, 0);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![
            MockOsOp::RegisterRaw(PRESENTER_RAW),
            MockOsOp::ClipCenter(PRESENTER_RAW),
            MockOsOp::HideCursor,
        ]
    );

    // Subsequent click while captured on PRESENTER_HWND records MB_LEFT without re-capturing.
    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_LBUTTONDOWN,
        1,
        0,
    ));
    assert_ne!(MOUSE_BUTTONS.held_live() & MB_LEFT, 0);
    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_LBUTTONUP,
        0,
        0,
    ));
    assert_eq!(MOUSE_BUTTONS.held_live() & MB_LEFT, 0);
    assert!(MockOsGuard::take_ops().is_empty());

    // (c) Background TITLE_HWND focus loss, deactivation, resize, or teardown must NOT
    // release PRESENTER_HWND's capture or wipe PRESENTER_HWND's Raw Input target.
    assert!(!handle_window_message(title_hwnd, wm::WM_KILLFOCUS, 0, 0));
    assert!(!handle_window_message(title_hwnd, wm::WM_ACTIVATE, 0, 0));
    assert!(!handle_window_message(title_hwnd, wm::WM_SIZE, 0, 0));
    assert!(!handle_window_message(title_hwnd, wm::WM_DESTROY, 0, 0));
    assert!(!handle_window_message(title_hwnd, wm::WM_NCDESTROY, 0, 0));
    assert!(mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
    assert_eq!(raw_input_hwnd(), PRESENTER_RAW);
    assert!(MockOsGuard::take_ops().is_empty());

    // (d) VK_F10 (WM_SYSKEYDOWN) on PRESENTER_HWND releases and re-acquires after menu close.
    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_SYSKEYDOWN,
        0x79,
        0,
    ));
    assert!(!mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
    assert_eq!(raw_input_hwnd(), PRESENTER_RAW);
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_F10_PENDING);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
    );

    crate::settings::set_menu_open_for_test(true);
    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_MOUSEMOVE,
        0,
        0,
    ));
    assert!(!mouse_captured());
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);

    // Background TITLE_HWND focus loss while F10 menu is open on PRESENTER_HWND must
    // preserve MENU_CAPTURE, and a stray TITLE_HWND mouse move after close cannot
    // steal recapture from PRESENTER_HWND.
    assert!(!handle_window_message(title_hwnd, wm::WM_KILLFOCUS, 0, 0));
    assert!(!handle_window_message(title_hwnd, wm::WM_ACTIVATE, 0, 0));
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);

    crate::settings::set_menu_open_for_test(false);
    assert!(!handle_window_message(title_hwnd, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!mouse_captured());
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_OPEN);
    assert!(MockOsGuard::take_ops().is_empty());

    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_MOUSEMOVE,
        0,
        0,
    ));
    assert!(mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
    assert_eq!(MENU_CAPTURE.load(Ordering::Relaxed), MENU_CAP_IDLE);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::ClipCenter(PRESENTER_RAW), MockOsOp::HideCursor]
    );

    // (e) WM_KILLFOCUS on PRESENTER_HWND releases capture.
    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_KILLFOCUS,
        0,
        0,
    ));
    assert!(!mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
    );

    // (f) WM_DESTROY / WM_NCDESTROY on PRESENTER_HWND releases capture AND clears
    // RAW_INPUT_HWND to 0 so a new presenter HWND re-registers cleanly.
    assert!(luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_LBUTTONDOWN,
        1,
        0,
    ));
    assert!(mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), PRESENTER_RAW);
    let _ = MockOsGuard::take_ops();

    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_DESTROY,
        0,
        0,
    ));
    assert!(!luna_gpu::dispatch_presenter_message(
        presenter_hwnd,
        wm::WM_NCDESTROY,
        0,
        0,
    ));
    assert!(!mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), 0);
    assert_eq!(raw_input_hwnd(), 0);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
    );

    assert!(!luna_gpu::dispatch_presenter_message(
        next_presenter_hwnd,
        wm::WM_MOUSEMOVE,
        0,
        0,
    ));
    assert_eq!(raw_input_hwnd(), NEXT_PRESENTER_RAW);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::RegisterRaw(NEXT_PRESENTER_RAW)]
    );

    // WM_SETFOCUS retargets Raw Input, and clicking a new foreground window on the
    // same thread hands off cursor hide ownership without double-hiding.
    assert!(handle_window_message(title_hwnd, wm::WM_LBUTTONDOWN, 1, 0));
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), TITLE_RAW);
    assert_eq!(raw_input_hwnd(), TITLE_RAW);
    let _ = MockOsGuard::take_ops();

    assert!(!luna_gpu::dispatch_presenter_message(
        next_presenter_hwnd,
        wm::WM_SETFOCUS,
        0,
        0,
    ));
    assert_eq!(raw_input_hwnd(), NEXT_PRESENTER_RAW);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::RegisterRaw(NEXT_PRESENTER_RAW)]
    );

    assert!(luna_gpu::dispatch_presenter_message(
        next_presenter_hwnd,
        wm::WM_LBUTTONDOWN,
        1,
        0,
    ));
    assert!(mouse_captured());
    assert_eq!(CAPTURE_HWND.load(Ordering::Acquire), NEXT_PRESENTER_RAW);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::ClipCenter(NEXT_PRESENTER_RAW)]
    );

    // WM_DESTROY clears RAW_INPUT_HWND even when MNK is temporarily disabled.
    MNK_LIVE_ENABLED.store(false, Ordering::Relaxed);
    assert!(!luna_gpu::dispatch_presenter_message(
        next_presenter_hwnd,
        wm::WM_DESTROY,
        0,
        0,
    ));
    assert_eq!(raw_input_hwnd(), 0);
}

#[cfg(windows)]
#[test]
fn per_thread_cursor_balances_across_thread_transfer_release_and_same_thread_retarget() {
    use std::sync::mpsc::sync_channel;
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(false);

    const HWND_A: usize = 0x1101;
    const HWND_B: usize = 0x2202;

    enum Step {
        Capture(usize),
        Message(usize, u32),
        Release(usize),
        Quit,
    }

    std::thread::scope(|scope| {
        let (cmd_a_tx, cmd_a_rx) = sync_channel::<Step>(0);
        let (ack_a_tx, ack_a_rx) = sync_channel::<usize>(0);
        let (cmd_b_tx, cmd_b_rx) = sync_channel::<Step>(0);
        let (ack_b_tx, ack_b_rx) = sync_channel::<usize>(0);

        let handle_a = scope.spawn(move || {
            while let Ok(step) = cmd_a_rx.recv() {
                match step {
                    Step::Capture(raw) => {
                        let h = raw as windows_sys::Win32::Foundation::HWND;
                        assert!(handle_window_message(h, wm::WM_LBUTTONDOWN, 1, 0));
                    }
                    Step::Message(raw, msg) => {
                        let h = raw as windows_sys::Win32::Foundation::HWND;
                        let _ = handle_window_message(h, msg, 0, 0);
                    }
                    Step::Release(raw) => {
                        let h = raw as windows_sys::Win32::Foundation::HWND;
                        assert!(!set_capture(h, false));
                    }
                    Step::Quit => break,
                }
                ack_a_tx.send(thread_hidden_by_hwnd()).unwrap();
            }
        });

        let handle_b = scope.spawn(move || {
            while let Ok(step) = cmd_b_rx.recv() {
                match step {
                    Step::Capture(raw) => {
                        let h = raw as windows_sys::Win32::Foundation::HWND;
                        assert!(handle_window_message(h, wm::WM_LBUTTONDOWN, 1, 0));
                    }
                    Step::Message(raw, msg) => {
                        let h = raw as windows_sys::Win32::Foundation::HWND;
                        let _ = handle_window_message(h, msg, 0, 0);
                    }
                    Step::Release(raw) => {
                        let h = raw as windows_sys::Win32::Foundation::HWND;
                        assert!(!set_capture(h, false));
                    }
                    Step::Quit => break,
                }
                ack_b_tx.send(thread_hidden_by_hwnd()).unwrap();
            }
        });

        let tid_a = handle_a.thread().id();
        let tid_b = handle_b.thread().id();

        // 1. Thread A acquires capture for hwnd_a (hides cursor once on A).
        cmd_a_tx.send(Step::Capture(HWND_A)).unwrap();
        assert_eq!(ack_a_rx.recv().unwrap(), HWND_A);
        assert!(owns_capture(HWND_A));
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (1, 0));
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (0, 0));
        let _ = MockOsGuard::take_ops();

        // 2. Thread B transfers capture to hwnd_b: hides cursor once on B and posts WM_NULL to hwnd_a.
        cmd_b_tx.send(Step::Capture(HWND_B)).unwrap();
        assert_eq!(ack_b_rx.recv().unwrap(), HWND_B);
        assert!(owns_capture(HWND_B));
        assert!(!owns_capture(HWND_A));
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![
                MockOsOp::RegisterRaw(HWND_B),
                MockOsOp::ClipCenter(HWND_B),
                MockOsOp::HideCursor,
                MockOsOp::PostCursorSync(HWND_A),
            ]
        );
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (1, 0));
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 0));

        // 3. Thread A processes WM_NULL and reconciles ShowCursor back to balanced (1 == 1).
        cmd_a_tx.send(Step::Message(HWND_A, wm::WM_NULL)).unwrap();
        assert_eq!(ack_a_rx.recv().unwrap(), 0);
        assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::ShowCursor]);
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (1, 1));
        assert!(owns_capture(HWND_B));
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 0));

        // 4. Thread B releases capture on focus loss and balances ShowCursor back to (1 == 1).
        cmd_b_tx
            .send(Step::Message(HWND_B, wm::WM_KILLFOCUS))
            .unwrap();
        assert_eq!(ack_b_rx.recv().unwrap(), 0);
        assert!(!mouse_captured());
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
        );
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 1));

        // 5. Cross-thread release: Thread A captures hwnd_a, Thread B releases hwnd_a,
        //    emitting PostCursorSync(HWND_A) without corrupting B's ShowCursor count.
        cmd_a_tx.send(Step::Capture(HWND_A)).unwrap();
        assert_eq!(ack_a_rx.recv().unwrap(), HWND_A);
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (2, 1));
        let _ = MockOsGuard::take_ops();

        cmd_b_tx.send(Step::Release(HWND_A)).unwrap();
        assert_eq!(ack_b_rx.recv().unwrap(), 0);
        assert!(!mouse_captured());
        assert_eq!(
            MockOsGuard::take_ops(),
            vec![MockOsOp::Unclip, MockOsOp::PostCursorSync(HWND_A)]
        );
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_b), (1, 1));

        cmd_a_tx.send(Step::Message(HWND_A, wm::WM_NULL)).unwrap();
        assert_eq!(ack_a_rx.recv().unwrap(), 0);
        assert_eq!(MockOsGuard::thread_cursor_counts(tid_a), (2, 2));

        cmd_a_tx.send(Step::Quit).unwrap();
        cmd_b_tx.send(Step::Quit).unwrap();
    });

    // 6. Same-thread transfer hwnd_a -> hwnd_b does NOT double-hide and does NOT unhide
    //    on stray messages for hwnd_a while hwnd_b holds capture.
    let tid_main = std::thread::current().id();
    let hwnd_a = HWND_A as windows_sys::Win32::Foundation::HWND;
    let hwnd_b = HWND_B as windows_sys::Win32::Foundation::HWND;
    let _ = MockOsGuard::take_ops();

    assert!(handle_window_message(hwnd_a, wm::WM_LBUTTONDOWN, 1, 0));
    assert_eq!(thread_hidden_by_hwnd(), HWND_A);
    assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 0));
    let _ = MockOsGuard::take_ops();

    assert!(handle_window_message(hwnd_b, wm::WM_LBUTTONDOWN, 1, 0));
    assert!(owns_capture(HWND_B));
    assert!(!owns_capture(HWND_A));
    assert_eq!(thread_hidden_by_hwnd(), HWND_B);
    assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 0));
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::RegisterRaw(HWND_B), MockOsOp::ClipCenter(HWND_B)]
    );

    // Stray messages on hwnd_a on the same thread must not unhide hwnd_b's cursor.
    assert!(!handle_window_message(hwnd_a, wm::WM_NULL, 0, 0));
    assert!(!handle_window_message(hwnd_a, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!handle_window_message(hwnd_a, wm::WM_KILLFOCUS, 0, 0));
    assert!(owns_capture(HWND_B));
    assert_eq!(thread_hidden_by_hwnd(), HWND_B);
    assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 0));
    assert!(MockOsGuard::take_ops().is_empty());

    assert!(!handle_window_message(hwnd_b, wm::WM_KILLFOCUS, 0, 0));
    assert!(!mouse_captured());
    assert_eq!(thread_hidden_by_hwnd(), 0);
    assert_eq!(MockOsGuard::thread_cursor_counts(tid_main), (1, 1));
}

#[cfg(windows)]
#[test]
fn raw_input_hwnd_serializes_concurrent_registrations_and_teardowns() {
    use std::sync::Barrier;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(false);

    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let overlap_violations = Arc::new(AtomicUsize::new(0));
    let call_seq = Arc::new(AtomicUsize::new(0));
    let os_registered = Arc::new(AtomicUsize::new(0));

    {
        let in_flight = Arc::clone(&in_flight);
        let max_in_flight = Arc::clone(&max_in_flight);
        let overlap_violations = Arc::clone(&overlap_violations);
        let call_seq = Arc::clone(&call_seq);
        let os_registered = Arc::clone(&os_registered);
        MockOsGuard::set_register_hook(Some(Arc::new(move |hwnd| {
            let active = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            max_in_flight.fetch_max(active, Ordering::SeqCst);
            if active != 1 {
                overlap_violations.fetch_add(1, Ordering::SeqCst);
            }
            std::thread::yield_now();
            let seq = call_seq.fetch_add(1, Ordering::SeqCst);
            let ok = (seq + hwnd) % 3 != 1;
            if ok {
                os_registered.store(hwnd, Ordering::SeqCst);
            }
            in_flight.fetch_sub(1, Ordering::SeqCst);
            ok
        })));
    }

    // Null HWND never enters OS registration or mutates tracked state.
    assert!(!register_raw_mouse_for(0));
    assert!(!clear_raw_input_hwnd(0));
    assert_eq!(call_seq.load(Ordering::SeqCst), 0);

    const HWNDS: [usize; 4] = [0x4101, 0x4202, 0x4303, 0x4404];
    let barrier = Barrier::new(HWNDS.len());

    // Phase 1: concurrent register_raw_mouse_for + clear_raw_input_hwnd across 4 threads.
    std::thread::scope(|scope| {
        for (idx, &my_hwnd) in HWNDS.iter().enumerate() {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                for step in 0..96usize {
                    let candidate = HWNDS[(idx + step) % HWNDS.len()];
                    if step % 3 == 2 {
                        let _ = clear_raw_input_hwnd(candidate);
                    } else {
                        let _ = register_raw_mouse_for(my_hwnd);
                    }
                }
            });
        }
    });

    assert_eq!(overlap_violations.load(Ordering::SeqCst), 0);
    assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);
    let tracked_after_mixed = raw_input_hwnd();
    assert!(
        tracked_after_mixed == 0 || tracked_after_mixed == os_registered.load(Ordering::SeqCst)
    );

    // Phase 2: concurrent register_raw_mouse_for without clears must converge to the
    // exact last successful OS registration target.
    std::thread::scope(|scope| {
        for &my_hwnd in &HWNDS {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                for _ in 0..64 {
                    let _ = register_raw_mouse_for(my_hwnd);
                }
            });
        }
    });

    assert_eq!(overlap_violations.load(Ordering::SeqCst), 0);
    assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);
    let final_os_target = os_registered.load(Ordering::SeqCst);
    assert_ne!(final_os_target, 0);
    assert_eq!(raw_input_hwnd(), final_os_target);

    // Phase 3: clearing a non-owning HWND preserves the tracked target; clearing the
    // active target resets it to 0.
    let non_owner = HWNDS.into_iter().find(|&h| h != final_os_target).unwrap();
    assert!(!clear_raw_input_hwnd(non_owner));
    assert_eq!(raw_input_hwnd(), final_os_target);
    assert!(clear_raw_input_hwnd(final_os_target));
    assert_eq!(raw_input_hwnd(), 0);
}

#[cfg(windows)]
#[test]
fn failed_raw_input_retarget_preserves_prior_capture_and_wm_input_ignores_non_owner() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(false);

    const HWND_A: usize = 0x5101;
    const HWND_B: usize = 0x5202;
    let hwnd_a = HWND_A as windows_sys::Win32::Foundation::HWND;
    let hwnd_b = HWND_B as windows_sys::Win32::Foundation::HWND;

    // hwnd_a acquires capture cleanly.
    assert!(handle_window_message(hwnd_a, wm::WM_LBUTTONDOWN, 1, 0));
    assert!(mouse_captured());
    assert!(owns_capture(HWND_A));
    assert!(!owns_capture(HWND_B));
    assert_eq!(raw_input_hwnd(), HWND_A);
    assert_eq!(thread_hidden_by_hwnd(), HWND_A);
    let _ = MockOsGuard::take_ops();

    // Simulate RegisterRawInputDevices failing when attempting to transfer to hwnd_b.
    MockOsGuard::set_register_result(false);
    assert!(!set_capture(std::ptr::null_mut(), true));
    assert!(!set_capture(hwnd_b, true));
    // WM_LBUTTONDOWN on hwnd_b must NOT swallow the click or latch MB_LEFT on failure.
    assert!(!handle_window_message(hwnd_b, wm::WM_LBUTTONDOWN, 1, 0));

    assert!(mouse_captured());
    assert!(owns_capture(HWND_A));
    assert!(!owns_capture(HWND_B));
    assert_eq!(capture_hwnd(), HWND_A);
    assert_eq!(raw_input_hwnd(), HWND_A);
    assert_eq!(thread_hidden_by_hwnd(), HWND_A);
    assert_eq!(MOUSE_BUTTONS.held_live() & MB_LEFT, 0);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::RegisterRaw(HWND_B), MockOsOp::RegisterRaw(HWND_B)]
    );

    // WM_INPUT arriving on non-owner hwnd_b (or null HWND) is ignored while hwnd_a owns capture.
    MockOsGuard::set_raw_mouse_delta(Some((18, -11)));
    RAW_DELTA.clear();

    assert!(!handle_window_message(hwnd_b, wm::WM_INPUT, 0, 0xCAFE));
    assert!(!handle_window_message(
        std::ptr::null_mut(),
        wm::WM_INPUT,
        0,
        0xCAFE,
    ));
    assert_eq!(RAW_DELTA.load(), (0, 0));

    // WM_INPUT arriving on owning hwnd_a accumulates relative motion normally.
    assert!(!handle_window_message(hwnd_a, wm::WM_INPUT, 0, 0xCAFE));
    assert_eq!(RAW_DELTA.load(), (18, -11));

    // Also verify uncaptured click when RegisterRawInputDevices fails falls through unhandled.
    assert!(!set_capture(hwnd_a, false));
    let _ = MockOsGuard::take_ops();
    assert!(!handle_window_message(hwnd_b, wm::WM_LBUTTONDOWN, 1, 0));
    assert!(!mouse_captured());
    assert_eq!(capture_hwnd(), 0);
    assert_eq!(thread_hidden_by_hwnd(), 0);
    assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::RegisterRaw(HWND_B)]);
}

#[cfg(windows)]
#[test]
fn disabled_mnk_releases_capture_only_for_owning_hwnd() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(false);

    const HWND_A: usize = 0x6101;
    const HWND_B: usize = 0x6202;
    let hwnd_a = HWND_A as windows_sys::Win32::Foundation::HWND;
    let hwnd_b = HWND_B as windows_sys::Win32::Foundation::HWND;

    assert!(handle_window_message(hwnd_a, wm::WM_LBUTTONDOWN, 1, 0));
    assert!(owns_capture(HWND_A));
    assert_eq!(thread_hidden_by_hwnd(), HWND_A);
    let _ = MockOsGuard::take_ops();

    // Disable KB+M live: messages on non-owning hwnd_b must NOT drop hwnd_a's capture.
    MNK_LIVE_ENABLED.store(false, Ordering::Relaxed);
    assert!(!mnk_enabled());

    assert!(!handle_window_message(hwnd_b, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!handle_window_message(hwnd_b, wm::WM_KILLFOCUS, 0, 0));
    assert!(!handle_window_message(hwnd_b, wm::WM_ACTIVATE, 0, 0));
    assert!(mouse_captured());
    assert!(owns_capture(HWND_A));
    assert_eq!(capture_hwnd(), HWND_A);
    assert_eq!(thread_hidden_by_hwnd(), HWND_A);
    assert!(MockOsGuard::take_ops().is_empty());

    // A message on owning hwnd_a releases capture cleanly.
    assert!(!handle_window_message(hwnd_a, wm::WM_MOUSEMOVE, 0, 0));
    assert!(!mouse_captured());
    assert!(!owns_capture(HWND_A));
    assert_eq!(capture_hwnd(), 0);
    assert_eq!(thread_hidden_by_hwnd(), 0);
    assert_eq!(
        MockOsGuard::take_ops(),
        vec![MockOsOp::Unclip, MockOsOp::ShowCursor]
    );
}

#[test]
fn flight_claimed_mouse_trigger_and_ijkl_do_not_bleed_into_throttle_or_camera() {
    let map = parse_ini_text(
        "flight_throttle_up = W\n\
         flight_pitch_down = I\n\
         flight_pitch_up = K\n\
         flight_roll_left = A, J\n\
         flight_roll_right = D, L\n\
         flight_yaw_left = X\n\
         flight_fire = SPACE, MOUSE1\n",
    );
    let cfg = build_bindings(&map);

    // On foot: LMB still drives RT via the hard fallback, and shoot_key (X) drives RT.
    assert_eq!(
        trigger_for_seat(
            &[],
            MB_LEFT,
            cfg.right_trigger_vk,
            MB_LEFT,
            0x01,
            false,
            &cfg.flight
        ),
        1.0
    );
    assert_eq!(
        trigger_for_seat(
            &[ks(b'X')],
            0,
            cfg.right_trigger_vk,
            MB_LEFT,
            0x01,
            false,
            &cfg.flight
        ),
        1.0
    );

    // Flying: LMB claimed by flight_fire and X claimed by flight_yaw_left do not bleed into RT,
    // while unclaimed RMB still drives LT.
    assert_eq!(
        trigger_for_seat(
            &[],
            MB_LEFT,
            cfg.right_trigger_vk,
            MB_LEFT,
            0x01,
            true,
            &cfg.flight
        ),
        0.0
    );
    assert_eq!(
        trigger_for_seat(
            &[ks(b'X')],
            0,
            cfg.right_trigger_vk,
            MB_LEFT,
            0x01,
            true,
            &cfg.flight
        ),
        0.0
    );
    assert_eq!(
        trigger_for_seat(
            &[],
            MB_RIGHT,
            cfg.left_trigger_vk,
            MB_RIGHT,
            0x02,
            true,
            &cfg.flight
        ),
        1.0
    );

    // I/J/K/L drive the right-stick fallback on foot, but not while claimed by flight keys.
    assert_eq!(
        keyboard_right_stick(&cfg, &[ks(b'I')], 0, false),
        (0.0, 1.0)
    );
    assert_eq!(keyboard_right_stick(&cfg, &[ks(b'I')], 0, true), (0.0, 0.0));
    assert_eq!(keyboard_right_stick(&cfg, &[ks(b'J')], 0, true), (0.0, 0.0));
    assert_eq!(keyboard_right_stick(&cfg, &[ks(b'K')], 0, true), (0.0, 0.0));
    assert_eq!(keyboard_right_stick(&cfg, &[ks(b'L')], 0, true), (0.0, 0.0));
}

#[test]
fn wheel_scroll_steps_radial_panels_when_enabled_and_wheel_open() {
    // Default off: always D-pad Left / Right regardless of wheel_open.
    assert_eq!(wheel_scroll_buttons(1, false, false), LEFT);
    assert_eq!(wheel_scroll_buttons(-1, false, false), RIGHT);
    assert_eq!(wheel_scroll_buttons(1, true, false), LEFT);
    assert_eq!(wheel_scroll_buttons(-1, true, false), RIGHT);
    assert_eq!(wheel_scroll_buttons(0, true, true), 0);

    // Enabled: D-pad outside radial wheel, LB/RB while radial wheel is open.
    assert_eq!(wheel_scroll_buttons(1, false, true), LEFT);
    assert_eq!(wheel_scroll_buttons(-1, false, true), RIGHT);
    assert_eq!(wheel_scroll_buttons(1, true, true), LEFT_SHOULDER);
    assert_eq!(wheel_scroll_buttons(-1, true, true), RIGHT_SHOULDER);
}

#[test]
fn only_a_deliberate_mouse_movement_counts_as_using_the_mouse() {
    assert!(!deliberate_motion(0, 0));
    assert!(!deliberate_motion(1, -2));
    assert!(deliberate_motion(-4, 0));
    assert!(deliberate_motion(2, 2));
    assert!(deliberate_motion(i32::MIN, i32::MIN));
}

/// 9soqko, 2026-12-09: on a bike, Tab opened the item wheel but Q (its
/// "next panel" RB prompt) did nothing, because Q was the radio key there.
#[test]
fn vehicle_keys_keep_their_on_foot_action_while_the_wheel_key_is_held() {
    let b = build_bindings(&preset_entries(Profile::Classic));
    let tab_q = [ks(0x09), ks(b'Q')];
    // At the wheel, Tab + Q is LB + RB (switch the wheel's panel), not LB + D-pad Left.
    assert_eq!(
        eval_buttons(&b, &tab_q, 0, true, false, false),
        LEFT_SHOULDER | RIGHT_SHOULDER
    );
    // Q alone at the wheel is still the radio / vehicle menu.
    assert_eq!(eval_buttons(&b, &[ks(b'Q')], 0, true, false, false), LEFT);
    // On foot nothing changes.
    assert_eq!(
        eval_buttons(&b, &tab_q, 0, false, false, false),
        LEFT_SHOULDER | RIGHT_SHOULDER
    );
    // Tab + H at the wheel: H has no on-foot action, so no headlights (X) either.
    assert_eq!(
        eval_buttons(&b, &[ks(0x09), ks(b'H')], 0, true, false, false),
        LEFT_SHOULDER
    );
}

/// #3227 / #3449: in a non-gameplay vehicle camera (Cinematic Camera, shop
/// menus) Classic PC Ctrl is B, Shift is L3, and the left stick is left alone.
/// From #3247 by guhttps.
#[test]
fn lean_keys_keep_their_bindings_in_non_gameplay_vehicle_cameras() {
    let b = build_bindings(&preset_entries(Profile::Classic));
    for vk in [0xA2u8, 0xA3] {
        let mut buttons = eval_buttons(&b, &[ks(vk)], 0, true, true, false);
        assert_eq!(buttons, B);
        let (mut lt, mut rt, mut ly) = (0.0, 0.0, 0.25);
        apply_driving_overrides(
            &b,
            &[ks(vk)],
            0,
            false,
            true,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(ly, 0.25, "no lean in a non-gameplay camera");
        // With the gameplay camera Ctrl still only leans.
        let mut buttons = eval_buttons(&b, &[ks(vk)], 0, true, false, false);
        assert_eq!(buttons, 0);
        apply_driving_overrides(
            &b,
            &[ks(vk)],
            0,
            false,
            false,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(ly, -1.0);
    }
    assert_eq!(
        eval_buttons(&b, &[ks(0xA0)], 0, true, true, false),
        LEFT_STICK
    );
}

/// The radial wheel guard covers the triggers only: with the gameplay
/// camera, Shift / Ctrl still lean while the wheel is open, and in a
/// non-gameplay camera they do not lean with it open either.
#[test]
fn the_radial_wheel_leaves_the_lean_to_the_camera() {
    let b = build_bindings(&preset_entries(Profile::Classic));
    for (vk, lean) in [(0xA0u8, 1.0), (0xA2, -1.0)] {
        let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.25);
        apply_driving_overrides(
            &b,
            &[ks(vk)],
            0,
            true,
            false,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(
            ly, lean,
            "lean with the wheel open, gameplay camera ({vk:#x})"
        );
        let mut ly = 0.25;
        apply_driving_overrides(
            &b,
            &[ks(vk)],
            0,
            true,
            true,
            &mut buttons,
            &mut lt,
            &mut rt,
            &mut ly,
        );
        assert_eq!(
            ly, 0.25,
            "no lean with the wheel open, non-gameplay camera ({vk:#x})"
        );
    }
}

#[test]
fn mouse_button_latch_preserves_quick_click_and_reconciles_stuck_hold() {
    let latch = MouseButtonLatch::new();
    // Press and release between polls -> quick click survives one poll, then clears.
    latch.note(MB_LEFT, true, 10_000);
    latch.note(MB_LEFT, false, 14_000);
    assert_eq!(latch.held_live(), 0);
    assert_eq!(latch.poll(Some(0), 18_000), MB_LEFT);
    assert_eq!(latch.poll(Some(0), 26_000), 0);
    // Stale click older than 500 ms expires cleanly.
    latch.note(MB_RIGHT, true, 100_000);
    latch.note(MB_RIGHT, false, 105_000);
    assert_eq!(latch.poll(Some(0), 700_000), 0);
    // Stuck held button (missed WM_LBUTTONUP outside window) reconciles via physical mask.
    latch.note(MB_MIDDLE, true, 800_000);
    assert_eq!(latch.poll(Some(MB_MIDDLE), 808_000), MB_MIDDLE);
    assert_eq!(latch.poll(Some(0), 816_000), 0);
    assert_eq!(latch.held_live(), 0);
}

#[test]
fn wheel_notches_accumulate_sub_notches_and_emit_multi_notch_spins_one_by_one() {
    let w = WheelNotches::new();
    // Sub-notch precision wheel ticks accumulate until reaching 120.
    w.add_delta(60);
    assert_eq!(w.take_notch(), 0);
    w.add_delta(60);
    assert_eq!(w.take_notch(), 1);
    assert_eq!(w.take_notch(), 0);
    // Fast 3-notch spin emits 3 separate polls so Taps does not collapse them.
    w.add_delta(-360);
    assert_eq!(
        [
            w.take_notch(),
            w.take_notch(),
            w.take_notch(),
            w.take_notch()
        ],
        [-1, -1, -1, 0]
    );
    // Reversing direction drops stale sub-notch remainder.
    w.add_delta(80);
    w.add_delta(-120);
    assert_eq!(w.take_notch(), -1);
    assert_eq!(w.take_notch(), 0);
}

#[test]
fn driving_overrides_honor_mouse_button_rebound_triggers() {
    let mut b = build_bindings(&preset_entries(Profile::Classic));
    b.left_trigger_vk = 0x05; // Mouse4
    b.right_trigger_vk = 0x06; // Mouse5
    let (mut buttons, mut lt, mut rt, mut ly) = (0u32, 0.0, 0.0, 0.0);
    apply_driving_overrides(
        &b,
        &[],
        MB_X1 | MB_X2,
        false,
        false,
        &mut buttons,
        &mut lt,
        &mut rt,
        &mut ly,
    );
    assert_eq!(lt, 1.0);
    assert_eq!(rt, 1.0);
}

#[cfg(windows)]
#[test]
fn double_click_and_dpi_change_messages_are_handled_while_captured() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;

    let _guard = MOUSE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mock = MockOsGuard::install();
    let _reset = CaptureStateReset::save_and_reset(false);

    let hwnd = 0x7001usize as windows_sys::Win32::Foundation::HWND;
    assert!(set_capture(hwnd, true));
    let _ = MockOsGuard::take_ops();

    // WM_LBUTTONDBLCLK latches MB_LEFT instead of silently dropping rapid second clicks.
    assert!(!handle_window_message(hwnd, wm::WM_LBUTTONDBLCLK, 1, 0));
    assert_ne!(MOUSE_BUTTONS.held_live() & MB_LEFT, 0);
    assert!(!handle_window_message(hwnd, wm::WM_LBUTTONUP, 0, 0));
    assert_eq!(MOUSE_BUTTONS.held_live() & MB_LEFT, 0);

    // WM_DPICHANGED (0x02E0) re-clips to the new DPI client center.
    assert!(!handle_window_message(hwnd, 0x02E0, 0, 0));
    assert_eq!(MockOsGuard::take_ops(), vec![MockOsOp::ClipCenter(0x7001)]);
}

#[cfg(windows)]
#[test]
fn raw_device_owner_distinguishes_ours_other_and_unregistered() {
    use windows_sys::Win32::UI::Input::RAWINPUTDEVICE;
    let ours = 0x1111usize as *mut std::ffi::c_void;
    let other = 0x2222usize as *mut std::ffi::c_void;
    let list = [
        RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x02,
            dwFlags: 0,
            hwndTarget: ours,
        },
        RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x06,
            dwFlags: 0,
            hwndTarget: other,
        },
    ];
    assert_eq!(
        raw_device_owner(&list, 0x01, 0x02, ours),
        RawDeviceOwner::Ours
    );
    assert_eq!(
        raw_device_owner(&list, 0x01, 0x06, ours),
        RawDeviceOwner::Other(0x2222)
    );
    assert_eq!(
        raw_device_owner(&list, 0x01, 0x05, ours),
        RawDeviceOwner::Unregistered
    );
}
