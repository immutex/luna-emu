use super::lightbar::*;
use super::mode::*;
use super::sony::*;
use super::triggerset::*;
use super::trigstate::*;

/// Whether a PlayStation pad is currently connected (initialized from
/// [`present`] at startup and updated dynamically by the HID scan/reader
/// threads when pads connect or disconnect after launch).
pub(super) static CONNECTED_NOW: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Set when the process is exiting so every open pad sends a trigger release
/// (`0x05`) and motor stop `(0, 0)` before termination.
pub(super) static RELEASING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether the startup trigger/notch/rumble hooks should be placed (active
/// immediately if a pad is present or forced on, otherwise in standby until a
/// PlayStation pad connects). `false` when `LARP_DS_TRIGGERS=0`, or in auto
/// mode when `LARP_DUALSENSE=0`.
pub(crate) fn hooks_enabled() -> bool {
    match trigger_setting() {
        TriggerSetting::Off => false,
        TriggerSetting::ForceOn | TriggerSetting::Test | TriggerSetting::Demo => true,
        TriggerSetting::Auto => {
            #[cfg(windows)]
            {
                mode() != Mode::Off
            }
            #[cfg(not(windows))]
            {
                false
            }
        }
    }
}

/// `LARP_DS_TRIGGERS=0`: disable adaptive triggers, title light bar, R2 notch and PS5 rumble curve.
/// `LARP_DS_TRIGGERS=1`: forward the title's DualSense effects & trigger rumble (default when a PlayStation controller is connected, including pads connected after launch).
/// `LARP_DS_TRIGGERS=2`: fixed strong feedback test on both triggers.
/// `LARP_DS_TRIGGERS=3`: the title's PlayStation preset demo (left = brake curve, right = rifle break).
pub(crate) fn enabled() -> bool {
    use std::sync::atomic::Ordering;
    match trigger_setting() {
        TriggerSetting::Off => false,
        TriggerSetting::ForceOn | TriggerSetting::Test | TriggerSetting::Demo => true,
        TriggerSetting::Auto => {
            #[cfg(windows)]
            {
                mode() != Mode::Off && CONNECTED_NOW.load(Ordering::Acquire)
            }
            #[cfg(not(windows))]
            {
                false
            }
        }
    }
}

#[cfg(windows)]
pub(super) fn sync_active_hooks() {
    let active = enabled();
    luna_loader::vehicle_notch::set_active(active);
    luna_loader::ps5_rumble::set_active(active);
}

pub(super) fn clear_effects() {
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Triggers::default();
    *LEVELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Triggers::default();
    *TITLE_LIGHTBAR
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}
