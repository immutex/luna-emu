//! PlayStation pads read straight from HID: the PS4's DualShock 4 (both
//! revisions and Sony's wireless adapter) and the PS5's DualSense and
//! DualSense Edge. They are not XInput devices, so without a remapper (Steam
//! Input, DS4Windows) XInput never lists them. Reports can be USB or
//! Bluetooth. A scan thread looks for new pads every [`SCAN`]; each pad has a
//! reader thread that keeps its latest state until the pad goes away, and
//! sends the pad the motor speeds the title last asked for. By default XInput
//! has priority over HID, since a remapper can present the same pad twice.
//!
//! Unset, `LARP_DS_TRIGGERS` defaults to on when a PlayStation controller is
//! detected (forwarding the title's PS5 adaptive-trigger effects, light bar, R2
//! vehicle notch and PS5 rumble curve); set `0` to turn them off.
//!
//! The DualShock 4 reading and the rumble reports (both pads, with the CRC
//! that Bluetooth output reports carry) are ported from
//! FrancescoGelosoEterea/VIscosity, commit d8db7a0 (`gameinput/hid.rs`, by
//! marquezini), GPL-3.0 like this crate. Its report layouts are the ones
//! Linux's `hid-playstation` and `hid-sony` drivers read and write. This
//! reader opens Sony's pads only; other HID pads are [`super::generic`]'s.

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};
mod effects;
mod hook;
#[cfg(windows)]
mod host;
mod lightbar;
mod mode;
mod parse;
mod reports;
mod sony;
mod state;
pub(super) mod title_presets;
mod triggerset;
mod trigstate;

#[cfg(any(feature = "diagnostics", test))]
pub(super) use effects::configured_lightbar;
pub(super) use effects::{effect_off, encode_multi_position};
pub(super) use hook::install_hook;
#[cfg(windows)]
pub(super) use host::{hid_paths, pads_into, rumble, stop_rumble};
pub(super) use lightbar::{lightbar, set_live_lightbar};
#[cfg(any(feature = "diagnostics", test))]
pub(super) use mode::in_path;
#[cfg(test)]
pub(super) use mode::slots;
pub(crate) use mode::touchpad_map_enabled;
pub(super) use mode::{Mode, mode, present};
pub(super) use parse::parse;
use parse::{apply_split_click, mac, raw_clicks, serial_mac};
use reports::dongle_empty;
#[cfg(test)]
pub(super) use reports::rumble_report;
pub(super) use reports::{release_report, rumble_report_with_lightbar};
use sony::{DONGLE, SONY};
pub(super) use sony::{Sony, Trigger, Triggers};
use state::{CONNECTED_NOW, RELEASING, clear_effects, sync_active_hooks};
pub(super) use state::{enabled, hooks_enabled};
pub(super) use triggerset::env_flag;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use triggerset::parse_flag;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use trigstate::trigger_intensity;
pub(super) use trigstate::{
    resolve_trigger_transition, set_levels, set_live_trigger_intensity, triggers,
};
#[cfg(test)]
mod tests;
