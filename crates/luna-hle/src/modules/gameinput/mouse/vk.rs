/// Every named key: its virtual-key code, the name [`vk_name`] writes for
/// it, and every name [`parse_vk`] accepts for it (aliases, any case). The
/// single-character and `0x` names are not here: they are fast paths in
/// [`parse_vk`]/[`vk_name`], above and below this table.
static NAMED: &[(u8, &str, &[&str])] = &[
    (0x01, "Mouse1", &["MOUSE1", "LMB", "LEFTMOUSE"]),
    (0x02, "Mouse2", &["MOUSE2", "RMB", "RIGHTMOUSE"]),
    (0x04, "Mouse3", &["MOUSE3", "MMB"]),
    (0x05, "Mouse4", &["MOUSE4", "XBUTTON1"]),
    (0x06, "Mouse5", &["MOUSE5", "XBUTTON2"]),
    (0x20, "Space", &["SPACE", "SPACEBAR"]),
    (0x10, "Shift", &["SHIFT"]),
    (0xA0, "LShift", &["LSHIFT", "LEFT_SHIFT", "LEFTSHIFT"]),
    (0xA1, "RShift", &["RSHIFT", "RIGHT_SHIFT", "RIGHTSHIFT"]),
    (0x11, "Ctrl", &["CTRL", "CONTROL"]),
    (
        0xA2,
        "LCtrl",
        &["LCTRL", "LCONTROL", "LEFT_CTRL", "LEFTCTRL"],
    ),
    (
        0xA3,
        "RCtrl",
        &["RCTRL", "RCONTROL", "RIGHT_CTRL", "RIGHTCTRL"],
    ),
    (0x12, "Alt", &["ALT", "MENU"]),
    (0xA4, "LAlt", &["LALT", "LMENU", "LEFT_ALT", "LEFTALT"]),
    (0xA5, "RAlt", &["RALT", "RMENU", "RIGHT_ALT", "RIGHTALT"]),
    (0x09, "Tab", &["TAB"]),
    (0x0D, "Enter", &["ENTER", "RETURN"]),
    (0x1B, "Esc", &["ESC", "ESCAPE"]),
    (0x08, "Backspace", &["BACKSPACE", "BACK"]),
    (0x26, "Up", &["UP", "ARROW_UP"]),
    (0x28, "Down", &["DOWN", "ARROW_DOWN"]),
    (0x25, "Left", &["LEFT", "ARROW_LEFT"]),
    (0x27, "Right", &["RIGHT", "ARROW_RIGHT"]),
    (0x14, "CapsLock", &["CAPSLOCK", "CAPS"]),
    (0x2D, "Insert", &["INSERT", "INS"]),
    (0x2E, "Delete", &["DELETE", "DEL"]),
    (0x24, "Home", &["HOME"]),
    (0x23, "End", &["END"]),
    (0x21, "PageUp", &["PAGEUP", "PGUP"]),
    (0x22, "PageDown", &["PAGEDOWN", "PGDN"]),
    (0x70, "F1", &["F1"]),
    (0x71, "F2", &["F2"]),
    (0x72, "F3", &["F3"]),
    (0x73, "F4", &["F4"]),
    (0x74, "F5", &["F5"]),
    (0x75, "F6", &["F6"]),
    (0x76, "F7", &["F7"]),
    (0x77, "F8", &["F8"]),
    (0x78, "F9", &["F9"]),
    (0x79, "F10", &["F10"]),
    (0x7A, "F11", &["F11"]),
    (0x7B, "F12", &["F12"]),
    (0x60, "Num0", &["NUM0", "NUMPAD0"]),
    (0x61, "Num1", &["NUM1", "NUMPAD1"]),
    (0x62, "Num2", &["NUM2", "NUMPAD2"]),
    (0x63, "Num3", &["NUM3", "NUMPAD3"]),
    (0x64, "Num4", &["NUM4", "NUMPAD4"]),
    (0x65, "Num5", &["NUM5", "NUMPAD5"]),
    (0x66, "Num6", &["NUM6", "NUMPAD6"]),
    (0x67, "Num7", &["NUM7", "NUMPAD7"]),
    (0x68, "Num8", &["NUM8", "NUMPAD8"]),
    (0x69, "Num9", &["NUM9", "NUMPAD9"]),
    (
        0x6A,
        "NumMultiply",
        &["NUMMULTIPLY", "NUMPADMULTIPLY", "NUM*"],
    ),
    (0x6B, "NumAdd", &["NUMADD", "NUMPADADD", "NUMPLUS", "NUM+"]),
    (
        0x6D,
        "NumSubtract",
        &["NUMSUBTRACT", "NUMPADSUBTRACT", "NUMMINUS", "NUM-"],
    ),
    (0x6E, "NumDecimal", &["NUMDECIMAL", "NUMPADDECIMAL", "NUM."]),
    (0x6F, "NumDivide", &["NUMDIVIDE", "NUMPADDIVIDE", "NUM/"]),
    (0xBD, "Minus", &["MINUS", "-"]),
    (0xBB, "Equals", &["EQUALS", "PLUS", "="]),
    (0xBC, "Comma", &["COMMA", ","]),
    (0xBE, "Period", &["PERIOD", "DOT", "."]),
    (0xBF, "Slash", &["SLASH", "/"]),
    (0xBA, "Semicolon", &["SEMICOLON", ";"]),
    (0xDB, "LBracket", &["LBRACKET", "["]),
    (0xDD, "RBracket", &["RBRACKET", "]"]),
    (0xDC, "Backslash", &["BACKSLASH", "\\"]),
    (0xC0, "Grave", &["GRAVE", "TILDE", "`"]),
    (0xDE, "Quote", &["QUOTE", "'"]),
];

pub(super) fn parse_vk(name: &str) -> Option<u8> {
    let s = name.trim().to_ascii_uppercase();
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if b.is_ascii_alphanumeric() {
            return Some(b);
        }
    }
    if let Some(hex) = s.strip_prefix("0X")
        && let Ok(v) = u8::from_str_radix(hex, 16)
    {
        return Some(v);
    }
    NAMED
        .iter()
        .find(|&&(_, _, aliases)| aliases.contains(&s.as_str()))
        .map(|&(vk, _, _)| vk)
}

pub(super) fn vk_name(vk: u8) -> String {
    if vk.is_ascii_uppercase() || vk.is_ascii_digit() {
        return (vk as char).to_string();
    }
    NAMED
        .iter()
        .find(|&&(code, _, _)| code == vk)
        .map_or_else(|| format!("0x{vk:02X}"), |&(_, name, _)| name.to_owned())
}

pub(super) fn normalize_rebind_vk(vk: u8) -> u8 {
    match vk {
        0xA0 | 0xA1 => 0x10, // LShift / RShift -> Shift
        0xA2 | 0xA3 => 0x11, // LCtrl / RCtrl -> Ctrl
        0xA4 | 0xA5 => 0x12, // LAlt / RAlt -> Alt
        other => other,
    }
}
