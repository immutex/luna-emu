//! Full Mouse & Keyboard support for `larp` (`LARP_CONTROLS=auto|mnk|pad`).
//!
//! - Raw Input (`WM_INPUT`) mouse look mapped smoothly to the right analog stick
//! - Mouse buttons: LMB = Right Trigger (Shoot/Gas), RMB = Left Trigger (Aim/Brake),
//!   MMB = Right Stick Click, XButton1 = LB, XButton2 = RB
//! - Scroll wheel (`WM_MOUSEWHEEL`) for weapon/radio cycling (`LARP_WHEEL_SENS`, `LARP_WHEEL_SCROLL_INVERT`)
//! - Natural PC action-game keybinds + customizable `controls.ini` beside `larp`
//! - Auto cursor capture on window click (when in `mnk` mode or no controller used),
//!   auto release on focus loss, `F10` menu open, or `Alt+Tab`
//! - In gamepad-only mode, hide the OS cursor only over the client area while
//!   the game window is foreground; keep title-bar and resize cursors visible
//! - While captured, the OS cursor is centre-locked (`ClipCursor` 1×1) so relative
//!   Raw Input look does not stall at the window edges (#1063)
//! - On the world map the mouse is let go and drives the map (`crate::mapmouse`:
//!   click = waypoint, drag = pan, wheel = zoom); it is taken back when the map closes.
//!   With `LARP_MAP_MOUSE=wheel` it stays captured there (no cursor): the wheel
//!   zooms and the buttons press what they press in play

use luna_core::LockOrPoison as _;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

mod binds;
mod boundkeys;
mod capture;
mod drag;
mod eval;
mod flight;
mod import;
mod ini;
mod look;
mod messages;
mod meta;
mod mockos;
mod mode;
mod paths;
mod profile;
mod rawinput;
mod rebind;
mod reset;
mod save;
mod sens;
mod setters;
mod state;
mod store;
mod vk;

pub use boundkeys::{bound_keys, bound_keys_driving};
pub(super) use flight::mnk_pad;
pub(crate) use import::{ControlsImport, import_controls};
pub(crate) use ini::decode_controls;
pub use messages::{handle_keyboard_message, handle_window_message};
pub(crate) use meta::{CONTROLS, MAX_SENS, MIN_SENS};
pub use mode::{ControlsMode, controls_mode, mnk_enabled};
pub(crate) use profile::{Profile, profile, set_profile};
pub use rawinput::{register_raw_mouse, set_capture};
pub(crate) use rebind::{
    binding_text, clean_binding, clear_control, format_binding, rebind_control,
};
pub(crate) use reset::reset_defaults;
pub(super) use sens::discard_motion;
pub use sens::{
    camera_look_sensitivity, flight_keys_wanted, keyboard_driving_wanted, look_invert_y,
    look_sensitivity, mouse_captured, vehicle_auto_center, vehicle_auto_center_mode,
    weapon_read_wanted,
};
pub(crate) use setters::{
    controls_path, live_enabled, set_capturing_rebind, set_invert_y, set_keyboard_driving,
    set_live_enabled, set_sensitivity, set_vehicle_auto_center_mode, set_wheel_invert,
    take_rebind_mouse_vk, wheel_invert,
};
pub use state::{AutoCenterMode, driving_prompts_active, right_stick_mouse_active};
/// Held by every test that touches this module's process-wide globals or
/// its `controls.ini` file (in `tests`, and in `crate::settings::extra`'s
/// live Controls test): the harness runs tests on parallel threads.
#[cfg(test)]
pub(crate) static MOUSE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests;
