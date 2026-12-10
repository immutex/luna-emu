use super::effects::*;
use super::sony::*;
use super::state::*;
use super::triggerset::*;

pub(super) static HOOKED: std::sync::Mutex<Triggers> = std::sync::Mutex::new(Triggers {
    left: [0; 11],
    right: [0; 11],
});
pub(super) static LEVELS: std::sync::Mutex<Triggers> = std::sync::Mutex::new(Triggers {
    left: [0; 11],
    right: [0; 11],
});

pub(super) fn lock_triggers(slot: &'static std::sync::Mutex<Triggers>) -> Triggers {
    *slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Live PS5-style trigger effect intensity (`0xFF` = not overridden live; falls
/// back to `LARP_DS_TRIGGER_STRENGTH` env var, defaulting to `Strong`).
pub(super) static LIVE_TRIGGER_INTENSITY: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0xFF);

pub(super) fn configured_trigger_intensity() -> super::super::ps5_trigger::Intensity {
    static INTENSITY: std::sync::LazyLock<super::super::ps5_trigger::Intensity> =
        std::sync::LazyLock::new(|| {
            let word = luna_core::switch::word(
                "LARP_DS_TRIGGER_STRENGTH",
                &["strong", "medium", "weak", "off"],
            );
            super::super::ps5_trigger::Intensity::parse(word)
        });
    *INTENSITY
}

pub(crate) fn trigger_intensity() -> super::super::ps5_trigger::Intensity {
    let raw = LIVE_TRIGGER_INTENSITY.load(std::sync::atomic::Ordering::Acquire);
    if raw == 0xFF {
        configured_trigger_intensity()
    } else {
        super::super::ps5_trigger::Intensity::from_raw(raw)
    }
}

/// Updates the DualSense trigger effect intensity live from the F10 menu.
pub(crate) fn set_live_trigger_intensity(spec: &str) {
    let intensity = super::super::ps5_trigger::Intensity::parse(Some(spec));
    LIVE_TRIGGER_INTENSITY.store(intensity as u8, std::sync::atomic::Ordering::Release);
}

/// The effects to send: the title's own effects (from the hook) when it
/// built any this frame, otherwise the trigger levels GameInput's
/// `SetRumble` carries, scaled by the active [`trigger_intensity`].
pub(crate) fn triggers() -> Triggers {
    if RELEASING.load(std::sync::atomic::Ordering::Acquire) || !enabled() {
        return Triggers::default();
    }
    // Debug sanity modes (`LARP_DS_TRIGGERS=2` test, `3` demo) bypass intensity
    // scaling so hardware checks stay deterministic even when strength is Off.
    match trigger_setting() {
        TriggerSetting::Test => return test_effect(),
        TriggerSetting::Demo => return title_demo_effect(),
        _ => {}
    }
    let intensity = trigger_intensity();
    if intensity == super::super::ps5_trigger::Intensity::Off {
        return Triggers::default();
    }
    let raw = per_trigger(lock_triggers(&HOOKED), lock_triggers(&LEVELS));
    Triggers {
        left: super::super::ps5_trigger::scale_encoded(raw.left, intensity),
        right: super::super::ps5_trigger::scale_encoded(raw.right, intensity),
    }
}

/// Each trigger's effect: the title's own (from the hook) when it has one on
/// that trigger, else the level `SetRumble` carries for it. The title keeps
/// an effect until it changes or releases it, so an effect on one trigger
/// must not hide the other trigger's level.
pub(super) fn per_trigger(built: Triggers, levels: Triggers) -> Triggers {
    let pick = |own: Trigger, level: Trigger| if own[0] != 0 { own } else { level };
    Triggers {
        left: pick(built.left, levels.left),
        right: pick(built.right, levels.right),
    }
}

/// Resolves the hardware report triggers from the previous sent state and the
/// newly desired state: if a previously active trigger (`mode != 0 && mode != 0x05`)
/// drops to zero, emit `effect_off()` (`0x05`) so the hardware releases it.
pub(crate) fn resolve_trigger_transition(sent: Triggers, wanted: Triggers) -> Triggers {
    let transition = |prev: Trigger, next: Trigger| -> Trigger {
        if next[0] != 0 {
            next
        } else if prev[0] != 0 && prev[0] != 0x05 {
            effect_off()
        } else {
            [0u8; 11]
        }
    };
    Triggers {
        left: transition(sent.left, wanted.left),
        right: transition(sent.right, wanted.right),
    }
}

/// The title's trigger levels from `SetRumble` (`params[2]`, `params[3]`).
pub(crate) fn set_levels(left: f32, right: f32) {
    if RELEASING.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut levels = LEVELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *levels = Triggers {
        left: vibration(left),
        right: vibration(right),
    };
}

/// `LARP_DS_TRIGGER_RUMBLE=wall`, as [`luna_core::switch::word`] reads it.
pub(super) fn parse_wall_mode(raw: Option<&str>) -> bool {
    let raw = raw.map(std::ffi::OsStr::new);
    luna_core::switch::word_in("LARP_DS_TRIGGER_RUMBLE", raw, &["wall"]).is_some()
}

pub(super) fn trigger_rumble_wall() -> bool {
    static WALL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        parse_wall_mode(
            luna_core::config::env_var_result("DS_TRIGGER_RUMBLE")
                .ok()
                .as_deref(),
        )
    });
    *WALL
}

/// Maps a scalar trigger rumble level (`0.0..=1.0`) to DualSense adaptive-trigger
/// vibration (`0x26`) with dynamic frequency (`28..=80` Hz), or `0x21` rigid wall
/// when `LARP_DS_TRIGGER_RUMBLE=wall`.
pub(super) fn vibration(level: f32) -> Trigger {
    vibration_for_mode(level, trigger_rumble_wall())
}

pub(super) fn vibration_for_mode(level: f32, wall: bool) -> Trigger {
    if level <= 0.0 {
        return [0u8; 11];
    }
    let clamped = level.clamp(0.0, 1.0);
    let force = (clamped * 7.0).round() as u8;
    // Preserve #875: never emit all-zones-enabled mode 0x26/0x21 with packed
    // force=0, which DualSense latches as resistance level 1.
    if force == 0 {
        return [0u8; 11];
    }
    if wall {
        zone_effect(0x21, force, 0)
    } else {
        let freq = (28.0 + clamped * 52.0).round() as u8;
        zone_effect(0x26, force, freq)
    }
}
