use std::sync::atomic::AtomicUsize;

use luna_game::hooks::Function;

use super::audio::should_report_audio_change;
use super::crowd::install_population_group;
use super::fence::fence_reached;
use super::upscaler::map_upscaler_mode;
use std::sync::atomic::AtomicBool;

#[test]
fn fence_wait_uses_the_titles_wrapping_comparison() {
    assert!(fence_reached(42, 42));
    assert!(!fence_reached(41, 42));
    assert!(fence_reached(1, u64::MAX - 1));
    assert!(!fence_reached(0x0080_0000_0000_0000, 0));
}

#[test]
fn audio_output_changes_during_play_are_reported_once_and_shutdown_is_quiet() {
    let no_output = AtomicBool::new(false);
    assert!(!should_report_audio_change(&no_output, false, false));
    assert!(should_report_audio_change(&no_output, true, false));
    assert!(!should_report_audio_change(&no_output, true, false));
    assert!(should_report_audio_change(&no_output, false, false));
    assert!(!should_report_audio_change(&no_output, true, true));

    let already_silent = AtomicBool::new(true);
    assert!(!should_report_audio_change(&already_silent, false, true));
}

#[test]
fn install_population_group_requires_every_detour_in_group() {
    static S0: AtomicUsize = AtomicUsize::new(0);
    static S1: AtomicUsize = AtomicUsize::new(0);
    static S2: AtomicUsize = AtomicUsize::new(0);
    const F: Function = Function {
        rva: 0,
        entry: &[],
        rip_relative: &[],
    };
    let specs = [("a", &F, 1, &S0), ("b", &F, 2, &S1), ("c", &F, 3, &S2)];

    assert!(install_population_group(&specs, |_, _, _, _| true));
    assert!(!install_population_group(&specs, |name, _, _, _| name != "b"));
    assert!(!install_population_group(&specs, |_, _, _, _| false));
}

#[test]
fn map_upscaler_mode_handles_series_s_fallback_and_pc_upscaler() {
    // Without a PC upscaler answering, Series S native mode 7 falls back to TAA2 (6).
    assert_eq!(map_upscaler_mode(7, 0x40, false), 6);
    assert_eq!(map_upscaler_mode(7, 0x00, false), 6);
    assert_eq!(map_upscaler_mode(6, 0x40, false), 6);

    // With a ready PC upscaler answering, mode 6 with cap bit 0x40 maps to 7,
    // mode 6 without cap bit stays 6, and native mode 7 stays 7.
    assert_eq!(map_upscaler_mode(6, 0x40, true), 7);
    assert_eq!(map_upscaler_mode(6, 0x00, true), 6);
    assert_eq!(map_upscaler_mode(7, 0x40, true), 7);

    // Unrelated modes remain unchanged in both directions.
    for mode in [0, 1, 5, 8] {
        assert_eq!(map_upscaler_mode(mode, 0x40, false), mode);
        assert_eq!(map_upscaler_mode(mode, 0x40, true), mode);
    }
}
