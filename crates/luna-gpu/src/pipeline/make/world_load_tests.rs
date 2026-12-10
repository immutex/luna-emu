use super::boost::*;
use super::budget::*;
use super::budget::{GAMEPLAY_FRAMES, NON_GAMEPLAY_WINDOWS, should_skip_wait_in_play};
use super::done::*;
use super::leaveout::*;
use super::pending::*;
use super::preconfig::*;
use super::progress::PHASES_DONE;
use super::progress::*;
use super::queues::*;
use super::residency::*;
use super::runwait::*;
use super::shared::*;
use super::watchdog::*;
use super::workers::*;
use luna_core::{LockOrPoison as _, RwLockOrPoison as _};
use std::sync::{Mutex, atomic::Ordering};

static TEST_LOCK: Mutex<()> = Mutex::new(());

struct ResetGuard {
    prev_frames: u64,
    prev_non_gp: u64,
    prev_phases: bool,
}

impl Drop for ResetGuard {
    fn drop(&mut self) {
        GAMEPLAY_FRAMES.store(self.prev_frames, Ordering::Relaxed);
        NON_GAMEPLAY_WINDOWS.store(self.prev_non_gp, Ordering::Relaxed);
        PHASES_DONE.store(self.prev_phases, Ordering::Relaxed);
    }
}

#[test]
fn world_loaded_resets_across_menu_and_world_reload() {
    let _serial = TEST_LOCK.lock_or_poison();
    let _guard = ResetGuard {
        prev_frames: GAMEPLAY_FRAMES.swap(0, Ordering::Relaxed),
        prev_non_gp: NON_GAMEPLAY_WINDOWS.swap(0, Ordering::Relaxed),
        prev_phases: PHASES_DONE.swap(false, Ordering::Relaxed),
    };

    // Even >=120 high-draw frames before PHASES_DONE must not unlock async skips.
    note_gameplay_frames(150);
    assert!(!world_loaded());

    PHASES_DONE.store(true, Ordering::Relaxed);
    assert!(world_loaded());

    note_non_gameplay_window();
    note_non_gameplay_window();
    assert!(world_loaded());
    note_non_gameplay_window();
    assert!(!world_loaded());

    note_gameplay_frames(60);
    assert!(!world_loaded());
    note_gameplay_frames(60);
    assert!(world_loaded());
}

#[test]
fn pending_non_lasting_pipeline_bounds_drops_unless_opted_in() {
    assert!(!should_skip_wait_in_play(false, false, false, false));
    assert!(!should_skip_wait_in_play(true, true, false, true));
    // Default: bounded to first miss (dropped_once == false), waits on second use.
    assert!(should_skip_wait_in_play(false, true, false, false));
    assert!(!should_skip_wait_in_play(false, true, true, false));
    // Opt-in (LARP_ASYNC_PIPELINES=1): allows repeated async misses while pending.
    assert!(should_skip_wait_in_play(false, true, true, true));
}
