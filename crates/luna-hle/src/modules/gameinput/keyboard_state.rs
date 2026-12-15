use luna_core::LockOrPoison as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MAPVK_VSC_TO_VK_EX, MapVirtualKeyW,
};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

const FIRST_VK: u8 = 0x08;
const LAST_VK: u8 = 0xFE;
const WORD_COUNT: usize = 4;

// Windows/system and multimedia keys may be intercepted by the shell
// or delivered through WM_APPCOMMAND rather than ordinary key messages.
const POLLED_SYSTEM_KEYS: [u8; 25] = [
    0x13, 0x2C, 0x5B, 0x5C, 0x5D, 0x5F, 0x7B, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE,
    0xAF, 0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
];

static KEY_STATE: [AtomicU64; WORD_COUNT] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Rising-edge key presses not yet observed by the 8 ms poll's [`snapshot`].
/// A fast key tap (press + release between polls) clears `KEY_STATE` on key-up
/// while staying latched here for one snapshot so `Taps` never misses it.
static LATCHED_KEYS: [AtomicU64; WORD_COUNT] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

static ACTIVE: AtomicBool = AtomicBool::new(false);
/// True while the dedicated raw-input thread owns keyboard `WM_INPUT`
/// (`RIM_TYPEKEYBOARD`), decoupling key detection from the title's
/// once-per-frame `PeekMessage` loop.
static RAW_KEYBOARD_ACTIVE: AtomicBool = AtomicBool::new(false);
static KEYBOARD_LOCK: Mutex<()> = Mutex::new(());

const RI_KEY_BREAK: u16 = 0x01;
const RI_KEY_E0: u16 = 0x02;
const RI_KEY_E1: u16 = 0x04;

#[cfg(not(test))]
pub(super) fn set_raw_keyboard_active(active: bool) {
    RAW_KEYBOARD_ACTIVE.store(active, Ordering::Release);
}

fn key_bit(vk: u8) -> Option<(usize, u64)> {
    if !(FIRST_VK..=LAST_VK).contains(&vk) || (0x10..=0x12).contains(&vk) {
        return None;
    }

    Some((usize::from(vk) / 64, 1u64 << (vk % 64)))
}

fn set_word(words: &mut [u64; WORD_COUNT], vk: u8, down: bool) {
    if let Some((index, mask)) = key_bit(vk) {
        if down {
            words[index] |= mask;
        } else {
            words[index] &= !mask;
        }
    }
}

pub(super) fn held_vks(words: [u64; WORD_COUNT]) -> impl Iterator<Item = u8> {
    (FIRST_VK..=LAST_VK)
        .filter(move |vk| key_bit(*vk).is_some_and(|(index, mask)| words[index] & mask != 0))
}

fn window_belongs_to_process(hwnd: HWND) -> bool {
    if hwnd.is_null() {
        return false;
    }

    let mut process = 0u32;

    unsafe {
        wm::GetWindowThreadProcessId(hwnd, &mut process);
        process == GetCurrentProcessId()
    }
}

fn clear_locked() {
    ACTIVE.store(false, Ordering::Release);

    for (word, latched) in KEY_STATE.iter().zip(&LATCHED_KEYS) {
        word.store(0, Ordering::Relaxed);
        latched.store(0, Ordering::Relaxed);
    }
}

pub(super) fn focus_lost_if_active() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }

    let _guard = KEYBOARD_LOCK.lock_or_poison();

    clear_locked();
}

fn ensure_synced() {
    if ACTIVE.load(Ordering::Acquire) {
        return;
    }

    let _guard = KEYBOARD_LOCK.lock_or_poison();

    if ACTIVE.load(Ordering::Acquire) {
        return;
    }

    if !window_belongs_to_process(unsafe { wm::GetForegroundWindow() }) {
        clear_locked();
        return;
    }

    // One complete snapshot on startup/focus regain.
    let mut words = [0u64; WORD_COUNT];

    for vk in FIRST_VK..=LAST_VK {
        if key_bit(vk).is_some_and(|_| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0) {
            set_word(&mut words, vk, true);
        }
    }

    for (state, value) in KEY_STATE.iter().zip(words) {
        state.store(value, Ordering::Relaxed);
    }

    ACTIVE.store(true, Ordering::Release);
}

/// Pure step for [`snapshot`]: merges `latched` rising edges into `held`,
/// reconciles any bit currently set in `held` (and not freshly latched) against
/// `is_physically_down`, and returns `(reported, stale_to_clear)`.
fn reconcile_snapshot(
    mut held: [u64; WORD_COUNT],
    latched: [u64; WORD_COUNT],
    mut is_physically_down: impl FnMut(u8) -> bool,
) -> ([u64; WORD_COUNT], [u64; WORD_COUNT]) {
    let mut stale = [0u64; WORD_COUNT];
    for index in 0..WORD_COUNT {
        let mut check = held[index] & !latched[index];
        while check != 0 {
            let bit_pos = check.trailing_zeros();
            let mask = 1u64 << bit_pos;
            check &= !mask;
            let vk = (index * 64 + bit_pos as usize) as u8;
            if !is_physically_down(vk) {
                held[index] &= !mask;
                stale[index] |= mask;
            }
        }
        held[index] |= latched[index];
    }
    (held, stale)
}

pub(super) fn snapshot() -> [u64; WORD_COUNT] {
    ensure_synced();

    let mut held = [0u64; WORD_COUNT];
    let mut latched = [0u64; WORD_COUNT];

    for index in 0..WORD_COUNT {
        held[index] = KEY_STATE[index].load(Ordering::Acquire);
        latched[index] = LATCHED_KEYS[index].swap(0, Ordering::AcqRel);
    }

    // Reconcile only the handful of keys currently marked held (0-4 typical,
    // never 247) so missed key-ups (e.g. dual-Shift or modal dialogs) never
    // stick, while preserving unread fast taps latched since the last poll.
    let (mut words, stale) = reconcile_snapshot(held, latched, |vk| {
        // SAFETY: plain async key state query for a single VK.
        unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
    });
    for (state, clear) in KEY_STATE.iter().zip(stale) {
        if clear != 0 {
            state.fetch_and(!clear, Ordering::Relaxed);
        }
    }

    // Preserve current state for keys that Windows may consume itself.
    for vk in POLLED_SYSTEM_KEYS {
        let down = unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
        set_word(&mut words, vk, down);
    }

    words
}

fn normalize_vk(vk: u8, scan: u8, extended: bool, mapped: u8) -> Option<u8> {
    let normalized = match vk {
        0x10 => {
            if (0xA0..=0xA1).contains(&mapped) {
                mapped
            } else {
                match scan {
                    0x2A => 0xA0,
                    0x36 => 0xA1,
                    _ => return None,
                }
            }
        }
        0x11 => {
            if (0xA2..=0xA3).contains(&mapped) {
                mapped
            } else if extended {
                0xA3
            } else {
                0xA2
            }
        }
        0x12 => {
            if (0xA4..=0xA5).contains(&mapped) {
                mapped
            } else if extended {
                0xA5
            } else {
                0xA4
            }
        }
        _ => vk,
    };

    key_bit(normalized).map(|_| normalized)
}

/// Normalizes a Win32 `RAWKEYBOARD` packet (`vkey`, `make_code`, `flags`) into
/// our `0x08..=0xFE` VK domain, resolving left/right modifiers and discarding
/// fake/overrun packets (`0xFF`, `E0` fake shifts).
fn normalize_raw_vk(vkey: u16, make_code: u16, flags: u16, mapped: u8) -> Option<u8> {
    if vkey == 0xFF || vkey == 0 {
        return None;
    }
    let e0 = (flags & RI_KEY_E0) != 0;
    let e1 = (flags & RI_KEY_E1) != 0;
    let vk = u8::try_from(vkey).ok()?;
    // Windows emits synthetic E0-prefixed Shift packets around PrintScreen/NumLock.
    if vk == 0x10 && e0 {
        return None;
    }
    // Pause arrives as E1 + 0x1D (Ctrl make code) with VKey 0x13 (VK_PAUSE).
    if e1 && vk == 0x11 {
        return None;
    }
    let scan = (make_code & 0xFF) as u8;
    normalize_vk(vk, scan, e0, mapped).or_else(|| {
        // Never drop a Shift key whose scancode wasn't 0x2A/0x36 on exotic boards.
        (vk == 0x10).then_some(0xA0)
    })
}

fn record_key_edge(vk: u8, down: bool) -> bool {
    let Some((index, mask)) = key_bit(vk) else {
        return false;
    };
    if down {
        let prev = KEY_STATE[index].fetch_or(mask, Ordering::AcqRel);
        if prev & mask == 0 {
            LATCHED_KEYS[index].fetch_or(mask, Ordering::Release);
            return true;
        }
        false
    } else {
        let prev = KEY_STATE[index].fetch_and(!mask, Ordering::Release);
        prev & mask != 0
    }
}

/// Processes a `RAWKEYBOARD` packet from the dedicated raw-input thread in real
/// time, independent of the title's once-per-frame `PeekMessage` loop.
#[cfg(not(test))]
pub(super) fn raw_keyboard_event(vkey: u16, make_code: u16, flags: u16) {
    let mapped = if vkey == 0x10 {
        // SAFETY: plain scan-code mapping query.
        (unsafe { MapVirtualKeyW(u32::from(make_code & 0xFF), MAPVK_VSC_TO_VK_EX) }) as u8
    } else {
        0
    };
    let Some(vk) = normalize_raw_vk(vkey, make_code, flags, mapped) else {
        return;
    };
    let down = (flags & RI_KEY_BREAK) == 0;
    let changed = if down {
        if !window_belongs_to_process(unsafe { wm::GetForegroundWindow() }) {
            focus_lost_if_active();
            return;
        }
        ensure_synced();
        ACTIVE.load(Ordering::Acquire) && record_key_edge(vk, true)
    } else {
        // Always process releases so keys never stick across focus transitions.
        record_key_edge(vk, false)
    };
    if changed {
        super::wake_poll();
    }
}

fn message_vk(wparam: usize, lparam: isize) -> Option<u8> {
    let vk = u8::try_from(wparam).ok()?;
    let raw = lparam as u64;

    let scan = ((raw >> 16) & 0xFF) as u8;
    let extended = ((raw >> 24) & 1) != 0;

    let mapped = if (0x10..=0x12).contains(&vk) {
        let scan_code = u32::from(scan) | (if extended { 0xE000 } else { 0 });

        (unsafe { MapVirtualKeyW(scan_code, MAPVK_VSC_TO_VK_EX) }) as u8
    } else {
        0
    };

    normalize_vk(vk, scan, extended, mapped)
}

fn update_key(wparam: usize, lparam: isize, down: bool) {
    // When the dedicated raw-input thread owns keyboard input, it already
    // tracks keys in real time; avoid re-injecting stale queued WM_KEYDOWN
    // messages from the title's once-per-frame PeekMessage pump.
    if RAW_KEYBOARD_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let Some(vk) = message_vk(wparam, lparam) else {
        return;
    };
    if down && !ACTIVE.load(Ordering::Acquire) {
        ensure_synced();
    }
    let _guard = KEYBOARD_LOCK.lock_or_poison();

    if down && !ACTIVE.load(Ordering::Acquire) {
        return;
    }

    // Do NOT filter against live `GetAsyncKeyState` here: at 25-30 FPS, a fast
    // tap is often physically released before the title pumps `WM_KEYDOWN`,
    // and checking `GetAsyncKeyState` silently discarded those taps (and
    // dropped rapid double-tap `WM_KEYUP`s). `record_key_edge` latches the
    // rising edge for one poll, and `snapshot()` reconciles stuck holds.
    record_key_edge(vk, down);
}

pub(super) fn handle_window_message(message: u32, wparam: usize, lparam: isize) {
    match message {
        wm::WM_KEYDOWN | wm::WM_SYSKEYDOWN => {
            update_key(wparam, lparam, true);
        }
        wm::WM_KEYUP | wm::WM_SYSKEYUP => {
            update_key(wparam, lparam, false);
        }
        wm::WM_KILLFOCUS => {
            if !window_belongs_to_process(wparam as HWND) {
                focus_lost_if_active();
            }
        }
        wm::WM_ACTIVATE => {
            if (wparam & 0xFFFF) == 0 {
                if !window_belongs_to_process(lparam as HWND) {
                    focus_lost_if_active();
                }
            } else {
                ensure_synced();
            }
        }
        wm::WM_ACTIVATEAPP => {
            if wparam == 0 {
                focus_lost_if_active();
            } else {
                ensure_synced();
            }
        }
        wm::WM_SETFOCUS => ensure_synced(),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_domain_matches_legacy_poll() {
        assert!(key_bit(0x08).is_some());
        assert!(key_bit(0xFE).is_some());
        assert!(key_bit(0x07).is_none());
        assert!(key_bit(0xFF).is_none());

        for vk in 0x10..=0x12 {
            assert!(key_bit(vk).is_none());
        }

        for vk in 0xA0..=0xA5 {
            assert!(key_bit(vk).is_some());
        }
    }

    #[test]
    fn bitset_updates_are_idempotent_and_ordered() {
        let mut words = [0u64; WORD_COUNT];

        set_word(&mut words, 0x5A, true);
        set_word(&mut words, 0x41, true);
        set_word(&mut words, 0xA2, true);
        set_word(&mut words, 0x5A, true);

        assert_eq!(held_vks(words).collect::<Vec<_>>(), vec![0x41, 0x5A, 0xA2]);

        set_word(&mut words, 0x5A, false);

        assert_eq!(held_vks(words).collect::<Vec<_>>(), vec![0x41, 0xA2]);
    }

    #[test]
    fn generic_modifiers_resolve_to_left_and_right_keys() {
        assert_eq!(normalize_vk(0x10, 0x2A, false, 0), Some(0xA0));
        assert_eq!(normalize_vk(0x10, 0x36, false, 0), Some(0xA1));
        assert_eq!(normalize_vk(0x11, 0x1D, false, 0), Some(0xA2));
        assert_eq!(normalize_vk(0x11, 0x1D, true, 0), Some(0xA3));
        assert_eq!(normalize_vk(0x12, 0x38, false, 0), Some(0xA4));
        assert_eq!(normalize_vk(0x12, 0x38, true, 0), Some(0xA5));
    }

    #[test]
    fn mapped_modifier_result_is_preferred() {
        assert_eq!(normalize_vk(0x11, 0x1D, true, 0xA2), Some(0xA2));
    }

    #[test]
    fn system_fallback_keys_are_supported() {
        assert!(POLLED_SYSTEM_KEYS.iter().all(|vk| key_bit(*vk).is_some()));
    }

    #[test]
    fn cleared_bitset_has_no_held_keys() {
        let mut words = [u64::MAX; WORD_COUNT];
        words.fill(0);

        assert_eq!(held_vks(words).count(), 0);
    }

    #[test]
    fn reconcile_snapshot_preserves_latched_fast_tap_and_clears_stuck_hold() {
        let mut held = [0u64; WORD_COUNT];
        let mut latched = [0u64; WORD_COUNT];
        // 'E' (0x45) was tapped and already released before snapshot -> only in latched.
        set_word(&mut latched, b'E', true);
        // 'W' (0x57) is physically still held.
        set_word(&mut held, b'W', true);
        // 'Q' (0x51) missed its key-up -> in held, not latched, not physically down.
        set_word(&mut held, b'Q', true);

        let (reported, stale) = reconcile_snapshot(held, latched, |vk| vk == b'W');
        assert_eq!(held_vks(reported).collect::<Vec<_>>(), vec![b'E', b'W']);
        assert_eq!(held_vks(stale).collect::<Vec<_>>(), vec![b'Q']);
    }

    #[test]
    fn raw_keyboard_normalization_resolves_modifiers_and_drops_fake_packets() {
        assert_eq!(normalize_raw_vk(0xFF, 0, 0, 0), None);
        assert_eq!(normalize_raw_vk(0x00, 0, 0, 0), None);
        // Fake E0-prefixed Shift around PrintScreen / NumLock.
        assert_eq!(normalize_raw_vk(0x10, 0x2A, RI_KEY_E0, 0), None);
        // Real Left / Right Shift, Ctrl, Alt.
        assert_eq!(normalize_raw_vk(0x10, 0x2A, 0, 0), Some(0xA0));
        assert_eq!(normalize_raw_vk(0x10, 0x36, 0, 0), Some(0xA1));
        assert_eq!(normalize_raw_vk(0x11, 0x1D, 0, 0), Some(0xA2));
        assert_eq!(normalize_raw_vk(0x11, 0x1D, RI_KEY_E0, 0), Some(0xA3));
        assert_eq!(normalize_raw_vk(0x12, 0x38, 0, 0), Some(0xA4));
        assert_eq!(normalize_raw_vk(0x12, 0x38, RI_KEY_E0, 0), Some(0xA5));
        // E1 Ctrl prefix for Pause is ignored; Pause VK itself passes through.
        assert_eq!(normalize_raw_vk(0x11, 0x1D, RI_KEY_E1, 0), None);
        assert_eq!(normalize_raw_vk(0x13, 0x45, 0, 0), Some(0x13));
        // Ordinary key with break flag still normalizes so key-up clears it.
        assert_eq!(
            normalize_raw_vk(u16::from(b'E'), 0x12, RI_KEY_BREAK, 0),
            Some(b'E')
        );
    }

    #[test]
    fn record_key_edge_reports_only_real_transitions_not_key_repeats() {
        let _guard = KEYBOARD_LOCK.lock_or_poison();
        // Use VK_F24 (0x87) so this test does not collide with user keys.
        let vk = 0x87u8;
        let _ = record_key_edge(vk, false);
        assert!(record_key_edge(vk, true), "initial press is a transition");
        assert!(
            !record_key_edge(vk, true),
            "held key-repeat must not trigger duplicate wakeups"
        );
        assert!(record_key_edge(vk, false), "release is a transition");
        assert!(
            !record_key_edge(vk, false),
            "redundant release is not a transition"
        );
    }
}
