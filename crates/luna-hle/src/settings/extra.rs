//! The new look's rows for what the layer reads at its start from
//! elsewhere than the settings file: the start options kept in the menu's
//! own file (read by `larp run` before the title starts, the environment
//! and the command line going first), the mouse and camera lines of
//! `controls.ini` (read by `crate::modules::gameinput`), and NVIDIA's
//! shader heap (read at the start, set by `larp nv-profile` as
//! Administrator).

use luna_core::LockOrPoison as _;
use std::sync::Mutex;

use super::State;
use super::menu;

/// Where a start option is kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Store {
    /// The menu's own file, by its key.
    Menu,
    /// `controls.ini`, by its key.
    Controls,
}

/// A row the layer takes at its next start.
pub(super) struct Start {
    pub(super) key: &'static str,
    pub(super) store: Store,
    /// Its values as kept and the message key of each one's name (or the
    /// name itself when it has no key); the first is the default.
    pub(super) values: &'static [(&'static str, &'static str)],
    /// The variable or option of the command line that goes first.
    pub(super) first: Option<&'static str>,
}

const OFF_ON: &[(&str, &str)] = &[("0", "menu.choice.off"), ("1", "menu.choice.on")];
const ON_OFF: &[(&str, &str)] = &[("1", "menu.choice.on"), ("0", "menu.choice.off")];

/// Every start option, by its key in `LAYOUT` (`+key`).
pub(super) const STARTS: &[Start] = &[
    Start {
        key: "vehicle_auto_center",
        store: Store::Controls,
        values: &[
            ("1", "menu.choice.on"),
            ("auto", "menu.choice.auto"),
            ("0", "menu.choice.off"),
        ],
        first: Some("LARP_VEHICLE_AUTO_CENTER"),
    },
    Start {
        key: "sensitivity",
        store: Store::Controls,
        values: &[
            ("1", "1"),
            ("0.25", "0.25"),
            ("0.5", "0.5"),
            ("0.75", "0.75"),
            ("1.25", "1.25"),
            ("1.5", "1.5"),
            ("2", "2"),
            ("3", "3"),
        ],
        first: Some("LARP_MOUSE_SENS"),
    },
    Start {
        key: "invert_y",
        store: Store::Controls,
        values: OFF_ON,
        first: Some("LARP_MOUSE_INVERT_Y"),
    },
    Start {
        key: "wheel_invert",
        store: Store::Controls,
        values: OFF_ON,
        first: Some("LARP_WHEEL_SCROLL_INVERT"),
    },
    Start {
        key: "controls",
        store: Store::Menu,
        values: &[
            ("auto", "menu.choice.auto"),
            ("mnk", "look.controls.mnk"),
            ("pad", "look.controls.pad"),
        ],
        first: Some("LARP_CONTROLS"),
    },
    Start {
        key: "prompts",
        store: Store::Menu,
        values: &[
            ("auto", "menu.choice.auto"),
            ("xbox", "Xbox"),
            ("playstation", "PlayStation"),
            ("keys", "look.prompts.keys"),
        ],
        first: Some("LARP_PROMPTS"),
    },
    Start {
        key: "ds_triggers",
        store: Store::Menu,
        values: &[
            ("auto", "menu.choice.auto"),
            ("1", "menu.choice.on"),
            ("0", "menu.choice.off"),
        ],
        first: Some("LARP_DS_TRIGGERS"),
    },
    Start {
        key: "ds_trigger_strength",
        store: Store::Menu,
        values: &[
            ("strong", "look.intensity.strong"),
            ("medium", "look.intensity.medium"),
            ("weak", "look.intensity.weak"),
            ("off", "menu.choice.off"),
        ],
        first: Some("LARP_DS_TRIGGER_STRENGTH"),
    },
    Start {
        key: "ds_lightbar",
        store: Store::Menu,
        values: &[
            ("dynamic", "look.lightbar.dynamic"),
            ("off", "menu.choice.off"),
            ("blue", "look.lightbar.blue"),
            ("red", "look.lightbar.red"),
            ("amber", "look.lightbar.amber"),
            ("magenta", "look.lightbar.magenta"),
            ("white", "look.lightbar.white"),
        ],
        first: Some("LARP_DS_LIGHTBAR"),
    },
    Start {
        key: "ds_haptics",
        store: Store::Menu,
        values: &[
            ("auto", "menu.choice.auto"),
            ("1", "menu.choice.on"),
            ("0", "menu.choice.off"),
        ],
        first: Some("LARP_DS_HAPTICS"),
    },
    Start {
        key: "haptics_gain",
        store: Store::Menu,
        values: &[
            ("8", "+8 dB"),
            ("0", "0 dB"),
            ("4", "+4 dB"),
            ("6", "+6 dB"),
            ("10", "+10 dB"),
            ("12", "+12 dB"),
            ("14", "+14 dB"),
        ],
        first: Some("LARP_HAPTICS_GAIN_DB"),
    },
    Start {
        key: "mfg_unlocker",
        store: Store::Menu,
        values: OFF_ON,
        first: Some("LARP_MFG_UNLOCKER"),
    },
    Start {
        key: "fg_backend",
        store: Store::Menu,
        values: &[
            ("ngx", "look.fg_backend.larp"),
            ("streamline", "Streamline"),
        ],
        first: Some("LARP_FG_BACKEND"),
    },
    Start {
        key: "perf_overlay",
        store: Store::Menu,
        values: &[
            ("0", "menu.choice.off"),
            ("mini", "look.perf.small"),
            ("1", "look.perf.medium"),
        ],
        first: Some("LARP_PERF_OVERLAY"),
    },
    Start {
        key: "advisor",
        store: Store::Menu,
        values: ON_OFF,
        first: Some("LARP_NO_ADVISOR"),
    },
    Start {
        key: "panel_shown",
        store: Store::Menu,
        values: &[
            ("0", "menu.choice.off"),
            ("mini", "look.perf.small"),
            ("1", "look.perf.medium"),
        ],
        first: None,
    },
    Start {
        key: "panel_scale",
        store: Store::Menu,
        values: &[
            ("50", "50%"),
            ("60", "60%"),
            ("70", "70%"),
            ("80", "80%"),
            ("90", "90%"),
            ("100", "100%"),
            ("110", "110%"),
            ("120", "120%"),
            ("130", "130%"),
            ("140", "140%"),
            ("150", "150%"),
        ],
        first: Some("LARP_PANEL_SCALE"),
    },
    Start {
        key: "panel_corner",
        store: Store::Menu,
        values: &[
            ("top-left", "look.corner.top_left"),
            ("top-right", "look.corner.top_right"),
            ("bottom-left", "look.corner.bottom_left"),
            ("bottom-right", "look.corner.bottom_right"),
        ],
        first: Some("LARP_PANEL_CORNER"),
    },
    Start {
        key: "panel_opacity",
        store: Store::Menu,
        values: &[
            ("50", "50%"),
            ("0", "0%"),
            ("25", "25%"),
            ("75", "75%"),
            ("100", "100%"),
        ],
        first: Some("LARP_PANEL_OPACITY"),
    },
    Start {
        key: "panel_color",
        store: Store::Menu,
        values: &[
            ("black", "look.color.black"),
            ("plum", "look.color.plum"),
            ("graphite", "look.color.graphite"),
            ("navy", "look.color.navy"),
            ("petrol", "look.color.petrol"),
            ("forest", "look.color.forest"),
            ("wine", "look.color.wine"),
            ("violet", "look.color.violet"),
            ("brown", "look.color.brown"),
            ("midnight", "look.color.midnight"),
        ],
        first: Some("LARP_PANEL_COLOR"),
    },
    Start {
        key: "panel_small_detail",
        store: Store::Menu,
        values: ON_OFF,
        first: Some("LARP_PANEL_SMALL_DETAIL"),
    },
    Start {
        key: "display_mode",
        store: Store::Menu,
        values: &[
            ("windowed", "look.display.windowed"),
            ("borderless", "look.display.borderless"),
        ],
        first: Some("LARP_DISPLAY_MODE"),
    },
    Start {
        key: "stretch",
        store: Store::Menu,
        values: OFF_ON,
        first: Some("LARP_STRETCH"),
    },
    Start {
        key: "stream_budget",
        store: Store::Menu,
        values: &[
            ("", "menu.value.default"),
            ("2000", "2000 MB"),
            ("3000", "3000 MB"),
            ("4000", "4000 MB"),
            ("5000", "5000 MB"),
            ("6000", "6000 MB"),
        ],
        first: Some("--stream-budget"),
    },
    Start {
        key: "card_budget",
        store: Store::Menu,
        values: &[
            ("", "menu.value.default"),
            ("4096", "4096 MB"),
            ("6144", "6144 MB"),
            ("8192", "8192 MB"),
            ("10240", "10240 MB"),
            ("12288", "12288 MB"),
        ],
        first: Some("--card-budget"),
    },
    Start {
        key: "graphics_preset",
        store: Store::Menu,
        values: &[
            ("performance", "menu.choice.performance"),
            ("restore", "look.preset.performance.restore"),
        ],
        first: None,
    },
];

pub(super) fn start(key: &str) -> Option<usize> {
    STARTS.iter().position(|s| s.key == key)
}

/// A value's name as shown.
pub(super) fn name(text: &'static str) -> &'static str {
    luna_core::i18n::lookup(text).unwrap_or(text)
}

/// A Controls-stored start option's kept value, read live from the mouse
/// module (`crate::modules::gameinput::mouse`), which owns `controls.ini`
/// and keeps these in step with it: the row shows what the layer reads now,
/// and a change below is live, not only kept for the next start.
fn controls_value(key: &str) -> Option<String> {
    use crate::modules::gameinput::mouse;
    match key {
        "sensitivity" => Some(mouse::look_sensitivity().to_string()),
        "invert_y" => Some((if mouse::look_invert_y() { "1" } else { "0" }).to_owned()),
        "wheel_invert" => Some((if mouse::wheel_invert() { "1" } else { "0" }).to_owned()),
        "vehicle_auto_center" => Some(mouse::vehicle_auto_center_mode().ini_value().to_owned()),
        _ => None,
    }
}

/// The index of `key`'s live Controls value in `o.values`, when it names
/// one: sensitivity picks the nearest offered step (matching Classic Controls
/// so custom or `[`/`]` values like `0.20` do not fall back to `1`), and the
/// rest match their kept text (`1`/`0`, or the auto-center mode's `ini_value`).
fn controls_index(o: &Start) -> Option<usize> {
    if o.key == "sensitivity" {
        let sens = crate::modules::gameinput::mouse::look_sensitivity();
        return o
            .values
            .iter()
            .enumerate()
            .filter_map(|(idx, (v, _))| {
                v.parse::<f32>().ok().map(|cand| (idx, (cand - sens).abs()))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(idx, _)| idx);
    }
    let kept = controls_value(o.key)?;
    o.values.iter().position(|(v, _)| *v == kept)
}

/// The index of a start option's active value: what goes first (environment
/// or command line) when it fixes the option and matches a known choice,
/// otherwise the value kept in its file (or the default when not kept).
pub(super) fn current(s: &State, i: usize) -> usize {
    current_with(|k| menu::value(s, k), i)
}

/// [`current`] against a menu-file reader instead of a state: the menu's
/// load baseline is taken this way, before any state exists. Controls
/// options are read live from the mouse module either way.
pub(super) fn current_with<F: Fn(&str) -> Option<String>>(value: F, i: usize) -> usize {
    if STARTS[i].key == "graphics_preset" {
        return usize::from(value(PERFORMANCE_BACKUP_MARKER).as_deref() == Some("1"));
    }
    let o = &STARTS[i];
    if o.key == "panel_shown" {
        // (What shows now: F9 changes it too.)
        return luna_gpu::overlay::perf::size() as usize;
    }
    if fixed(i)
        && let Some(raw) = o.first.and_then(first_raw)
        && let Some(idx) = match_first_value(o, &raw)
    {
        return idx;
    }
    if o.store == Store::Controls {
        return controls_index(o).unwrap_or_else(|| default_of(o));
    }
    value(o.key)
        .and_then(|k| o.values.iter().position(|(v, _)| *v == k))
        .unwrap_or_else(|| default_of(o))
}

/// The raw value supplied by the command line or environment for `first`, if any.
/// A `LARP_` name also resolves through `luna_core::config` (`LUNA_` first),
/// matching how the runtime readers take these variables.
fn first_raw(first: &str) -> Option<String> {
    if first.starts_with("--") {
        cli_arg_value(std::env::args(), first)
    } else {
        std::env::var(first)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                first
                    .strip_prefix("LARP_")
                    .and_then(luna_core::config::env_var)
                    .filter(|v| !v.trim().is_empty())
            })
    }
}

/// Extracts the value of `--flag=VALUE` or `--flag VALUE` from an argument list.
fn cli_arg_value<I: IntoIterator<Item = String>>(args: I, flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        if let Some(rest) = arg.strip_prefix(&prefix) {
            return Some(rest.to_owned());
        }
        if arg == flag {
            return it.next();
        }
    }
    None
}

/// Maps a raw environment-variable or command-line value for `o` onto its index
/// in `o.values`, handling the aliases accepted by the option's runtime reader.
fn match_first_value(o: &Start, raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let find = |needle: &str| {
        o.values
            .iter()
            .position(|(v, _)| v.eq_ignore_ascii_case(needle))
    };

    // `LARP_NO_ADVISOR` is inverted relative to the `advisor` on/off row.
    if o.key == "advisor" {
        return match lower.as_str() {
            "1" | "true" | "on" | "yes" => find("0"),
            "0" | "false" | "off" | "no" => find("1"),
            _ => None,
        };
    }

    if let Some(idx) = find(&lower) {
        return Some(idx);
    }

    match o.key {
        "fg_backend" => match lower.as_str() {
            "sl" => find("streamline"),
            "larp" => find("ngx"),
            _ => None,
        },
        "perf_overlay" => match lower.as_str() {
            "medium" | "on" | "true" | "yes" => find("1"),
            "small" => find("mini"),
            "off" | "false" | "no" => find("0"),
            _ => None,
        },
        "controls" => match lower.as_str() {
            "kbm" | "mouse" | "keyboard" => find("mnk"),
            "gamepad" | "controller" => find("pad"),
            _ => None,
        },
        "prompts" => match lower.as_str() {
            "ps" | "ps5" | "dualsense" => find("playstation"),
            "mnk" | "kbm" | "keyboard" => find("keys"),
            _ => None,
        },
        "panel_scale" | "panel_opacity" => find(lower.trim_end_matches('%').trim()),
        "panel_corner" => find(&lower.replace('_', "-")),
        "sensitivity" => {
            let parsed = lower.parse::<f32>().ok()?;
            o.values.iter().position(|(v, _)| {
                v.parse::<f32>()
                    .ok()
                    .is_some_and(|cand| (cand - parsed).abs() < 1e-4)
            })
        }
        _ => match lower.as_str() {
            "true" | "on" | "yes" => find("1"),
            "false" | "off" | "no" => find("0"),
            _ => None,
        },
    }
}

/// The value an option has when the file has none: the first, but for the panels' size, whose
/// default (100 %) is in the middle so that smaller sizes come before it.
pub(super) fn default_of(o: &Start) -> usize {
    if o.key == "panel_scale" {
        o.values.iter().position(|(v, _)| *v == "100").unwrap_or(0)
    } else {
        0
    }
}

/// Whether what goes first (the environment, the command line) fixes the option.
/// Controls options (`Store::Controls`) are never env-locked because `controls.ini`
/// overrides env defaults and edits take effect live (matching Classic Controls).
pub(super) fn fixed(i: usize) -> bool {
    let o = &STARTS[i];
    if o.store == Store::Controls {
        return false;
    }
    match o.first {
        Some(first) if first.starts_with("--") => {
            std::env::args().any(|a| a == first || a.starts_with(&format!("{first}=")))
        }
        Some(var) => first_raw(var).is_some() && !SET_BY_MENU.lock_or_poison().contains(&var),
        None => false,
    }
}

/// Whether a start option's variable, of the value `value`, chooses for it:
/// set and not blank. Every reader of these variables takes a blank value
/// (cmd keeps the space of `set LARP_CONTROLS= && ...`) as unset, so it
/// neither fixes the option here nor keeps `larp run` from taking the
/// menu's choice.
pub fn env_chooses(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.to_string_lossy().trim().is_empty())
}

/// The variables `larp run` set from the menu's file (not fixed by the user).
static SET_BY_MENU: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes that `var` was set from the menu's file at the start.
pub fn set_by_menu(var: &'static str) {
    SET_BY_MENU.lock_or_poison().push(var);
}

/// A start option set to its value `to` and kept.
pub(super) fn set(s: &mut State, i: usize, to: usize) {
    set_inner(s, i, to, false);
}

/// [`set`] with the menu file's write deferred when `defer` (an import
/// batch; [`super::menu::flush_menu`] writes it once). Controls options
/// and the live ones below are applied and saved at once either way: the
/// mouse module owns `controls.ini` and there is no batching to share.
pub(super) fn set_inner(s: &mut State, i: usize, to: usize, defer: bool) {
    let o = &STARTS[i];
    let value = o.values[to].0;
    if o.key == "panel_shown" {
        // At once and not kept: the panel at the start is `perf_overlay`'s.
        luna_gpu::overlay::perf::set_size(luna_gpu::overlay::perf::Size::of(to as u32));
        println!(
            "settings       menu: panel_shown -> {}",
            name(o.values[to].1)
        );
        return;
    }
    match o.store {
        Store::Menu => menu::set_value_inner(
            s,
            o.key,
            (to != default_of(o) && !value.is_empty()).then_some(value),
            defer,
        ),
        Store::Controls => {
            // Live, through the mouse module, which also saves it.
            use crate::modules::gameinput::mouse::{self, AutoCenterMode};
            let result = match o.key {
                "sensitivity" => value
                    .parse::<f32>()
                    .map_err(|e| e.to_string())
                    .and_then(mouse::set_sensitivity),
                "invert_y" => mouse::set_invert_y(value == "1"),
                "wheel_invert" => mouse::set_wheel_invert(value == "1"),
                "vehicle_auto_center" => AutoCenterMode::parse(value)
                    .ok_or_else(|| format!("`{value}` is not a vehicle auto-center mode"))
                    .and_then(mouse::set_vehicle_auto_center_mode),
                _ => Err(format!("{} is not a Controls option", o.key)),
            };
            match result {
                Ok(_) => println!("settings       menu: {} -> {}", o.key, name(o.values[to].1)),
                Err(e) => println!("settings       menu: controls.ini not written ({e})"),
            }
            return;
        }
    }
    if o.key.starts_with("panel_") {
        // At once: the panels read it at their next painting.
        luna_gpu::overlay::panels::set(o.key, value);
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return;
    }
    if o.key == "display_mode" {
        // Also at once, as Alt+Enter does.
        let now = luna_gpu::set_borderless(value == "borderless");
        println!(
            "settings       menu: display_mode -> {}{}",
            name(o.values[to].1),
            if now { "" } else { " at the next start" }
        );
        return;
    }
    if o.key == "ds_trigger_strength" {
        crate::modules::gameinput::set_dualsense_trigger_intensity(value);
        println!(
            "settings       menu: ds_trigger_strength -> {}",
            name(o.values[to].1)
        );
        return;
    }
    if o.key == "ds_lightbar" {
        crate::modules::gameinput::set_dualsense_lightbar((value != "dynamic").then_some(value));
        println!(
            "settings       menu: ds_lightbar -> {}",
            name(o.values[to].1)
        );
        return;
    }
    if o.key == "ds_haptics" {
        let now = crate::modules::gameinput::set_dualsense_haptics(value);
        println!(
            "settings       menu: ds_haptics -> {}{}",
            name(o.values[to].1),
            if now { "" } else { " at the next start" }
        );
        return;
    }
    if o.key == "haptics_gain" {
        if let Ok(db) = value.parse::<f32>() {
            crate::modules::gameinput::set_dualsense_haptics_gain_db(db);
        }
        println!(
            "settings       menu: haptics_gain -> {}",
            name(o.values[to].1)
        );
        return;
    }
    println!(
        "settings       menu: {} at the next start -> {}",
        o.key,
        name(o.values[to].1)
    );
}

/// Alt+Enter switched the window (`luna_gpu::on_alt_enter`): the display
/// mode is kept as the menu's row keeps it, so the row shows what is on the
/// screen and the next start opens in it. Nothing is kept while the
/// environment or the command line fixes the option, as it goes first at the
/// next start anyway.
pub(super) fn alt_enter_switched(s: &mut State, borderless: bool) {
    let Some(i) = STARTS.iter().position(|o| o.key == "display_mode") else {
        return;
    };
    if fixed(i) {
        return;
    }
    let o = &STARTS[i];
    let wanted = if borderless { "borderless" } else { "windowed" };
    let to = o.values.iter().position(|(v, _)| *v == wanted).unwrap_or(0);
    if current(s, i) == to {
        return;
    }
    menu::set_value(s, o.key, (to != 0).then_some(o.values[to].0));
    println!(
        "settings       Alt+Enter: display_mode -> {} (kept for the next start)",
        name(o.values[to].1)
    );
}

const PERFORMANCE_SETTINGS: &[(&str, &str)] = &[
    ("upscaler_mode", "ultra performance"),
    ("texture_detail", "2 levels down"),
];
const PERFORMANCE_BACKUP_MARKER: &str = "performance_preset_backup";

fn performance_backup_key(key: &str) -> String {
    format!("{PERFORMANCE_BACKUP_MARKER}_{key}")
}

pub(super) fn performance_backup_available(s: &State) -> bool {
    menu::value(s, PERFORMANCE_BACKUP_MARKER).as_deref() == Some("1")
}

/// Apply only the two graphics options with a documented, direct performance
/// trade-off. Save their previous values in menu_style.ini for later restore.
pub(super) fn apply_performance_preset(s: &mut State) {
    let had_backup = performance_backup_available(s);
    let targets: Vec<(usize, &str, super::Pick)> = PERFORMANCE_SETTINGS
        .iter()
        .filter_map(|&(key, value)| {
            let index = s.opts.iter().position(|o| o.def.key == key)?;
            let opt = &s.opts[index];
            if opt.env.is_some() {
                return None;
            }
            Some((index, key, super::parse(opt.def, value)?))
        })
        .collect();

    if targets.is_empty() {
        s.menu.note = Some(luna_core::i18n::text("look.preset.performance.fixed").to_owned());
        return;
    }

    if !had_backup {
        for &(index, key, _) in &targets {
            let opt = &s.opts[index];
            let previous = opt.wanted.map_or_else(
                || "default".to_owned(),
                |i| opt.def.choices[i].text.to_owned(),
            );
            menu::set_value(s, &performance_backup_key(key), Some(&previous));
        }
        menu::set_value(s, PERFORMANCE_BACKUP_MARKER, Some("1"));
    }

    for (index, _, value) in targets {
        menu::change(s, index, value);
    }
    s.menu.note = Some(luna_core::i18n::text("look.preset.performance.applied").to_owned());
}

/// Restore the exact values captured before the first preset application.
pub(super) fn restore_performance_preset(s: &mut State) {
    if !performance_backup_available(s) {
        s.menu.note = Some(luna_core::i18n::text("look.preset.performance.no_backup").to_owned());
        return;
    }

    let previous: Vec<(usize, super::Pick)> = PERFORMANCE_SETTINGS
        .iter()
        .filter_map(|&(key, _)| {
            let value = menu::value(s, &performance_backup_key(key))?;
            let index = s.opts.iter().position(|o| o.def.key == key)?;
            Some((index, super::parse(s.opts[index].def, &value)?))
        })
        .collect();

    for (index, value) in previous {
        menu::change(s, index, value);
    }
    for &(key, _) in PERFORMANCE_SETTINGS {
        menu::set_value(s, &performance_backup_key(key), None);
    }
    menu::set_value(s, PERFORMANCE_BACKUP_MARKER, None);
    s.menu.note = Some(luna_core::i18n::text("look.preset.performance.restored").to_owned());
}

pub(super) fn toggle_performance_preset(s: &mut State) {
    if performance_backup_available(s) {
        restore_performance_preset(s);
    } else {
        apply_performance_preset(s);
    }
}

/// Whether a start option's change waits for the next start: not the display
/// mode (set at once, as Alt+Enter does), not the panels' (read at their next
/// painting), not live DualSense controls (`ds_trigger_strength`,
/// `ds_lightbar`, `haptics_gain`, or `ds_haptics` while its mixer is live),
/// and not the Controls options (set live through `controls.ini` above).
pub(super) fn start_needs_restart(key: &str) -> bool {
    start_needs_restart_with_haptics(key, crate::modules::gameinput::dualsense_haptics_live())
}

pub(super) fn start_needs_restart_with_haptics(key: &str, haptics_live: bool) -> bool {
    !matches!(
        key,
        "display_mode"
            | "graphics_preset"
            | "ds_trigger_strength"
            | "ds_lightbar"
            | "haptics_gain"
            | "sensitivity"
            | "invert_y"
            | "wheel_invert"
            | "vehicle_auto_center"
    ) && !key.starts_with("panel_")
        && !(key == "ds_haptics" && haptics_live)
}

// ---------------------------------------------------------------- restart

/// Starts larp again with the same command line and ends this run. The
/// variables `larp run` set from the menu's file are left out, so the new
/// run reads that file again. False if the new run could not be started.
pub(super) fn restart() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1));
    for var in SET_BY_MENU.lock_or_poison().iter() {
        cmd.env_remove(var);
    }
    match cmd.spawn() {
        Ok(_) => {
            println!("settings       menu: restarting");
            crate::modules::gameinput::shutdown();
            std::process::exit(0);
        }
        Err(e) => {
            println!("settings       menu: restart not started ({e})");
            false
        }
    }
}

// ------------------------------------------------------------ shader heap

/// NVIDIA's shader heap for larp.exe as read at the start: none if it
/// could not be read (no NVIDIA driver), else the profile's size in MiB
/// (none: the driver's default, 512).
static HEAP: Mutex<Option<Option<u32>>> = Mutex::new(None);

/// The shader heap as `larp run` read it at the start; said in the log, as
/// device-removed reports need it (the driver's 512 MiB default is a known
/// cause of 0x887A0005, #2925).
pub fn shader_heap_is(read: Option<Option<u32>>) {
    if let Some(line) = heap_line(read) {
        println!("nvidia         {line}");
    }
    *HEAP.lock_or_poison() = read;
}

/// The log's line for the heap read at the start (`None`: no NVIDIA driver,
/// nothing to say).
fn heap_line(read: Option<Option<u32>>) -> Option<String> {
    Some(match read? {
        None => {
            "shader heap: 512 MiB, the driver's default (`larp nv-profile` raises it)".to_owned()
        }
        Some(mb) => format!("shader heap: {mb} MiB, from the driver profile"),
    })
}

pub(super) fn heap() -> Option<Option<u32>> {
    *HEAP.lock_or_poison()
}

/// The sizes `larp nv-profile` sets.
pub(super) const HEAPS: [u32; 2] = [1024, 2048];

/// The heap's size asked of `larp nv-profile` in this run, if any.
static ASKED: Mutex<Option<u32>> = Mutex::new(None);

pub(super) fn asked() -> Option<u32> {
    *ASKED.lock_or_poison()
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(
        hwnd: *mut std::ffi::c_void,
        verb: *const u16,
        file: *const u16,
        params: *const u16,
        dir: *const u16,
        show: i32,
    ) -> isize;
}

/// Runs `larp nv-profile --mb <mb>` as Administrator (Windows asks first)
/// for larp.exe and the title's executable. True if it was started.
pub(super) fn set_heap(mb: u32) -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    let mut params = format!("nv-profile --mb {mb}");
    // `larp run <title exe> ...`: the title's executable by its name.
    if let Some(title) = std::env::args().nth(2).as_deref().and_then(|a| {
        std::path::Path::new(a)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
    }) && title.to_ascii_lowercase().ends_with(".exe")
    {
        params.push_str(&format!(" --exe \"{title}\""));
    }
    let wide = |t: &str| t.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (verb, file, params) = (wide("runas"), wide(&exe.to_string_lossy()), wide(&params));
    // SAFETY: zero-ended strings that live through the call; no window.
    let r = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            file.as_ptr(),
            params.as_ptr(),
            std::ptr::null(),
            0,
        )
    };
    let started = r > 32;
    if started {
        *ASKED.lock_or_poison() = Some(mb);
    }
    println!(
        "settings       menu: shader heap {mb} MiB {}",
        if started {
            "asked as Administrator"
        } else {
            "not asked (refused)"
        }
    );
    started
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty or blank variable chooses nothing, as its readers take it:
    /// the menu's choice is used at the start and the row is not shown as
    /// fixed by the environment.
    #[test]
    fn a_blank_variable_leaves_the_choice_to_the_menu() {
        use std::ffi::OsStr;
        for value in [None, Some(""), Some(" "), Some("\t"), Some(" \r")] {
            assert!(!env_chooses(value.map(OsStr::new)), "{value:?}");
        }
        for value in ["pad", " mnk ", "0"] {
            assert!(env_chooses(Some(OsStr::new(value))), "{value:?}");
        }
    }

    /// The heap's size reaches the log at the start (#2925), and nothing is
    /// said without an NVIDIA driver.
    #[test]
    fn heap_line_says_the_size_and_nothing_without_an_nvidia_driver() {
        assert_eq!(heap_line(None), None);
        assert_eq!(
            heap_line(Some(None)).as_deref(),
            Some("shader heap: 512 MiB, the driver's default (`larp nv-profile` raises it)")
        );
        assert_eq!(
            heap_line(Some(Some(2048))).as_deref(),
            Some("shader heap: 2048 MiB, from the driver profile")
        );
    }

    #[test]
    fn performance_preset_only_uses_known_picture_settings() {
        for &(key, value) in PERFORMANCE_SETTINGS {
            let setting = luna_game::settings::SETTINGS
                .iter()
                .find(|setting| setting.key == key)
                .unwrap();
            assert_eq!(
                setting.page,
                luna_game::settings::Page::Picture,
                "{key} must remain a tested picture setting"
            );
            assert!(
                super::super::parse(setting, value).is_some(),
                "{key} must offer {value}"
            );
        }
    }

    /// Alt+Enter keeps the mode it switched to in the menu's file, the way
    /// the menu's row does: borderless written, windowed (the default) taken
    /// out, and a switch to what is already kept writes nothing.
    #[test]
    fn alt_enter_keeps_the_display_mode_for_the_next_start() {
        if fixed(
            STARTS
                .iter()
                .position(|o| o.key == "display_mode")
                .expect("display_mode"),
        ) {
            return; // LARP_DISPLAY_MODE set where the tests run: the option is fixed
        }
        let dir = std::env::temp_dir().join(format!("larp-extra-alt-enter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let mut s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        let kept = |s: &State| menu::value(s, "display_mode");
        alt_enter_switched(&mut s, true);
        let after_on = kept(&s);
        let file_on = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        alt_enter_switched(&mut s, true);
        let after_again = kept(&s);
        alt_enter_switched(&mut s, false);
        let after_off = kept(&s);
        let file_off = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(after_on.as_deref(), Some("borderless"));
        assert!(file_on.contains("display_mode = borderless"), "{file_on:?}");
        assert_eq!(after_again.as_deref(), Some("borderless"));
        assert_eq!(after_off, None);
        assert!(!file_off.contains("display_mode"), "{file_off:?}");
    }

    /// A Controls row is live: setting the sensitivity here goes through
    /// the mouse module at once, the row then shows that value, and
    /// `controls.ini` holds it (`2.00`, as the mouse module writes it).
    #[test]
    fn a_controls_row_sets_the_sensitivity_live() {
        use crate::modules::gameinput::mouse;
        // The mouse module's globals and its file are process-wide: hold
        // its test lock (shared with `mouse::tests`) for the whole test.
        let _guard = mouse::MOUSE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let i = start("sensitivity").expect("sensitivity start");
        if fixed(i) {
            return; // LARP_MOUSE_SENS set where the tests run: the row is fixed
        }
        let to = STARTS[i]
            .values
            .iter()
            .position(|(v, _)| *v == "2")
            .expect("the 2 choice");
        let prior = mouse::look_sensitivity();
        let path = mouse::controls_path();
        let existed = path.is_file();
        let dir = std::env::temp_dir().join(format!("larp-extra-live-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let mut s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        set(&mut s, i, to);
        let (sens, shown) = (mouse::look_sensitivity(), current(&s, i));
        let file = std::fs::read_to_string(&path).unwrap_or_default();
        // Restore the globals (and the file, through the same setter).
        let _ = mouse::set_sensitivity(prior);
        let _ = std::fs::remove_dir_all(&dir);
        if !existed {
            let _ = std::fs::remove_file(&path);
        }
        assert_eq!(sens, 2.0);
        assert_eq!(shown, to);
        assert!(file.contains("sensitivity = 2.00"), "{file:?}");
    }

    #[test]
    fn every_start_option_has_a_default_first_and_distinct_values() {
        for o in STARTS {
            let mut seen: Vec<&str> = Vec::new();
            for (v, _) in o.values {
                assert!(!seen.contains(v), "{}: {v} twice", o.key);
                seen.push(v);
            }
        }
    }

    #[test]
    fn env_and_cli_values_map_to_start_option_choices() {
        let by_key = |k: &str| &STARTS[start(k).unwrap_or_else(|| panic!("missing start {k}"))];
        let val = |k: &str, raw: &str| {
            let o = by_key(k);
            match_first_value(o, raw).map(|idx| o.values[idx].0)
        };

        assert_eq!(val("fg_backend", "streamline"), Some("streamline"));
        assert_eq!(val("fg_backend", " STREAMLINE "), Some("streamline"));
        assert_eq!(val("fg_backend", "sl"), Some("streamline"));
        assert_eq!(val("fg_backend", "ngx"), Some("ngx"));
        assert_eq!(val("fg_backend", "larp"), Some("ngx"));
        assert_eq!(val("fg_backend", "unknown"), None);

        assert_eq!(val("advisor", "1"), Some("0"));
        assert_eq!(val("advisor", "true"), Some("0"));
        assert_eq!(val("advisor", "0"), Some("1"));
        assert_eq!(val("advisor", "off"), Some("1"));

        assert_eq!(val("mfg_unlocker", "1"), Some("1"));
        assert_eq!(val("mfg_unlocker", "true"), Some("1"));
        assert_eq!(val("perf_overlay", "medium"), Some("1"));
        assert_eq!(val("perf_overlay", "small"), Some("mini"));
        assert_eq!(val("panel_scale", "120%"), Some("120"));
        assert_eq!(val("panel_corner", "top_right"), Some("top-right"));
        assert_eq!(val("sensitivity", "1.0"), Some("1"));
        assert_eq!(val("stream_budget", "4000"), Some("4000"));

        let args = |s: &[&str]| s.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            cli_arg_value(
                args(&["lup", "run", "--stream-budget=4000"]),
                "--stream-budget"
            )
            .as_deref(),
            Some("4000")
        );
        assert_eq!(
            cli_arg_value(
                args(&["lup", "run", "--card-budget", "8192"]),
                "--card-budget"
            )
            .as_deref(),
            Some("8192")
        );
    }

    #[test]
    fn current_shows_env_override_when_fixed_by_environment() {
        let fg_idx = start("fg_backend").expect("fg_backend");
        let dir = std::env::temp_dir().join(format!("luna-extra-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };

        let prev = std::env::var_os("LARP_FG_BACKEND");
        // SAFETY: isolated single-var test, restored before returning.
        unsafe { std::env::set_var("LARP_FG_BACKEND", "streamline") };
        let shown = STARTS[fg_idx].values[current(&s, fg_idx)].0;
        let is_fixed = fixed(fg_idx);
        match prev {
            Some(v) => unsafe { std::env::set_var("LARP_FG_BACKEND", v) },
            None => unsafe { std::env::remove_var("LARP_FG_BACKEND") },
        }
        let _ = std::fs::remove_dir_all(&dir);

        assert!(is_fixed);
        assert_eq!(shown, "streamline");
    }

    #[test]
    fn controls_rows_and_graphics_preset_never_need_restart_and_controls_are_not_env_fixed() {
        for key in [
            "sensitivity",
            "invert_y",
            "wheel_invert",
            "vehicle_auto_center",
            "graphics_preset",
            "display_mode",
            "panel_scale",
        ] {
            assert!(
                !start_needs_restart_with_haptics(key, false),
                "{key} must be live (not pending restart)"
            );
        }
        assert!(start_needs_restart_with_haptics("ds_haptics", false));
        assert!(!start_needs_restart_with_haptics("ds_haptics", true));
        assert!(start_needs_restart_with_haptics("controls", false));

        // Controls rows stay editable even if LARP_VEHICLE_AUTO_CENTER is set.
        let ac_idx = start("vehicle_auto_center").expect("vehicle_auto_center");
        assert!(!fixed(ac_idx));
    }
}
