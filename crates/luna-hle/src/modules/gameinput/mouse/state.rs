use super::*;

/// Two `i32` mouse counters packed into one `AtomicU64` so `(dx, dy)` are
/// accumulated and drained indivisibly without diagonal tearing.
pub(super) struct AtomicPair(AtomicU64);

impl AtomicPair {
    pub(super) const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    #[inline]
    fn pack(dx: i32, dy: i32) -> u64 {
        u64::from(dx as u32) | (u64::from(dy as u32) << 32)
    }

    #[inline]
    fn unpack(bits: u64) -> (i32, i32) {
        (bits as u32 as i32, (bits >> 32) as u32 as i32)
    }

    pub(super) fn add(&self, dx: i32, dy: i32) {
        if dx == 0 && dy == 0 {
            return;
        }
        let mut cur = self.0.load(Ordering::Relaxed);
        loop {
            let (cx, cy) = Self::unpack(cur);
            let next = Self::pack(cx.wrapping_add(dx), cy.wrapping_add(dy));
            match self
                .0
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    pub(super) fn take(&self) -> (i32, i32) {
        Self::unpack(self.0.swap(0, Ordering::AcqRel))
    }

    #[cfg(test)]
    pub(super) fn load(&self) -> (i32, i32) {
        Self::unpack(self.0.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(super) fn store(&self, dx: i32, dy: i32) {
        self.0.store(Self::pack(dx, dy), Ordering::Release);
    }

    pub(super) fn clear(&self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

/// Latched mouse button state: low 5 bits (`MB_LEFT..MB_X2`) track live holds,
/// bits `8..13` latch unread press edges across hitches/polls (`TAP_KEEP_US`)
/// so quick clicks between 8 ms polls are never dropped, and `poll` reconciles
/// holds with the OS physical state so releases outside the window never stick.
pub(super) struct MouseButtonLatch {
    bits: AtomicU32,
    pressed_at: [AtomicU64; 5],
}

const MB_MASK: u32 = 0x1F;
const MB_EDGE_SHIFT: u32 = 8;
const MB_TAP_KEEP_US: u64 = 500_000;

impl MouseButtonLatch {
    pub(super) const fn new() -> Self {
        Self {
            bits: AtomicU32::new(0),
            pressed_at: [const { AtomicU64::new(0) }; 5],
        }
    }

    pub(super) fn note(&self, mask: u32, down: bool, now_us: u64) {
        let mask = mask & MB_MASK;
        if mask == 0 {
            return;
        }
        if down {
            let mut m = mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                self.pressed_at[idx].store(now_us, Ordering::Relaxed);
            }
            self.bits
                .fetch_or(mask | (mask << MB_EDGE_SHIFT), Ordering::Release);
        } else {
            // Release clears only the held bit; any unread click edge stays latched
            // until the 8 ms poll consumes it (or MB_TAP_KEEP_US expires).
            self.bits.fetch_and(!mask, Ordering::Relaxed);
        }
    }

    pub(super) fn held_live(&self) -> u32 {
        self.bits.load(Ordering::Acquire) & MB_MASK
    }

    /// Consumes unread press edges and optionally reconciles held bits against
    /// `physical` (`Some(mask)` from `GetAsyncKeyState`, or `None` in mock tests).
    pub(super) fn poll(&self, physical: Option<u32>, now_us: u64) -> u32 {
        let raw = if let Some(phys) = physical {
            let keep = !MB_MASK | (phys & MB_MASK);
            let _ = self.bits.fetch_and(keep, Ordering::Relaxed);
            let taken = self
                .bits
                .fetch_and(!(MB_MASK << MB_EDGE_SHIFT), Ordering::AcqRel);
            (phys & MB_MASK) | (taken & (MB_MASK << MB_EDGE_SHIFT))
        } else {
            self.bits
                .fetch_and(!(MB_MASK << MB_EDGE_SHIFT), Ordering::AcqRel)
        };
        let mut out = raw & MB_MASK;
        let mut pending = (raw >> MB_EDGE_SHIFT) & MB_MASK & !out;
        while pending != 0 {
            let idx = pending.trailing_zeros() as usize;
            pending &= pending - 1;
            if now_us.saturating_sub(self.pressed_at[idx].load(Ordering::Relaxed)) <= MB_TAP_KEEP_US
            {
                out |= 1 << idx;
            }
        }
        out
    }

    pub(super) fn clear(&self) {
        self.bits.store(0, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn raw_bits(&self) -> u32 {
        self.bits.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn set_raw_bits(&self, bits: u32) {
        self.bits.store(bits, Ordering::Release);
    }
}

/// 120-unit Win32 `WHEEL_DELTA` remainder + queued notch counter: fast spins
/// queue multiple notches (emitted one per poll so `Taps` delivers each notch)
/// and precision wheels accumulate sub-notch deltas cleanly without over-firing.
pub(super) struct WheelNotches {
    state: Mutex<(i32, i32)>,
}

const WHEEL_UNIT: i32 = 120;
const WHEEL_MAX_QUEUED: i32 = 16;

impl WheelNotches {
    pub(super) const fn new() -> Self {
        Self {
            state: Mutex::new((0, 0)),
        }
    }

    pub(super) fn add_delta(&self, delta: i32) {
        if delta == 0 {
            return;
        }
        let mut g = self.state.lock_or_poison();
        // Reversing scroll direction discards stale sub-notch remainder.
        if (g.0 > 0 && delta < 0) || (g.0 < 0 && delta > 0) {
            g.0 = 0;
        }
        let total = g.0.saturating_add(delta);
        let notches = total / WHEEL_UNIT;
        g.0 = total % WHEEL_UNIT;
        if notches != 0 {
            g.1 =
                g.1.saturating_add(notches)
                    .clamp(-WHEEL_MAX_QUEUED, WHEEL_MAX_QUEUED);
        }
    }

    /// Pops at most one notch (`+1` or `-1`) per poll so rapid multi-notch spins
    /// feed distinct pulses into `Taps` instead of collapsing into one press.
    pub(super) fn take_notch(&self) -> i32 {
        let mut g = self.state.lock_or_poison();
        if g.1 > 0 {
            g.1 -= 1;
            1
        } else if g.1 < 0 {
            g.1 += 1;
            -1
        } else {
            0
        }
    }

    pub(super) fn clear(&self) {
        *self.state.lock_or_poison() = (0, 0);
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self) -> (i32, i32) {
        *self.state.lock_or_poison()
    }

    #[cfg(test)]
    pub(super) fn restore(&self, saved: (i32, i32)) {
        *self.state.lock_or_poison() = saved;
    }
}

pub(super) static RAW_DELTA: AtomicPair = AtomicPair::new();
pub(super) static WHEEL_NOTCHES: WheelNotches = WheelNotches::new();
pub(super) static MOUSE_BUTTONS: MouseButtonLatch = MouseButtonLatch::new();
pub(super) static CAPTURED: AtomicBool = AtomicBool::new(false);
/// True while the dedicated `HWND_MESSAGE` raw-input thread owns mouse `WM_INPUT`
/// (`RIDEV_INPUTSINK`), decoupling raw mouse reports from the title's once-per-frame
/// `PeekMessage` loop.
pub(super) static RAW_THREAD_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static RAW_INPUT_HWND: Mutex<usize> = Mutex::new(0);
pub(super) static CAPTURE_HWND: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
pub(super) static CAPTURE_STATE_LOCK: Mutex<()> = Mutex::new(());
pub(super) static STORE_INIT: AtomicBool = AtomicBool::new(false);
pub(super) static MNK_LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
pub(super) static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
pub(super) static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
pub(super) static CONFIG_REV: AtomicU64 = AtomicU64::new(0);
pub(super) static SENS_BITS: AtomicU32 = AtomicU32::new(0);
pub(super) static INVERT_Y: AtomicBool = AtomicBool::new(false);
pub(super) static WHEEL_INVERT: AtomicBool = AtomicBool::new(false);
/// `lmb_melee` / `LARP_LMB_MELEE` (off by default): on foot and unarmed, the
/// left mouse button also presses X (melee). Needs the weapon read
/// (`crate::vehicle::is_unarmed`, build 1.0.2.1).
pub(super) static LMB_MELEE: AtomicBool = AtomicBool::new(false);
/// `ads_sensitivity` / `LARP_ADS_SENS` (1.0 by default: no change): the look
/// sensitivity multiplier while aiming a weapon on foot (stick and direct camera).
pub(super) static ADS_SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// Aiming a weapon on foot now (set by `mnk_pad`).
pub(super) static ARMED_AIMING: AtomicBool = AtomicBool::new(false);
/// `walk_scale` / `LARP_WALK_SCALE`: the left stick's length while the walk key is held.
pub(super) static WALK_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
/// `wheel_radial_panels` / `LARP_WHEEL_RADIAL_PANELS`: when enabled, scrolling
/// the mouse wheel while the radial wheel is open steps panels (LB / RB)
/// instead of sending D-pad Left / Right (#5304).
pub(super) static WHEEL_RADIAL_PANELS: AtomicBool = AtomicBool::new(false);
pub(super) const DEFAULT_WALK_SCALE: f32 = 0.4;
/// Vehicle camera auto-center mode (`vehicle_auto_center` / `LARP_VEHICLE_AUTO_CENTER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AutoCenterMode {
    /// Stock title behavior: auto-center vehicle camera normally.
    #[default]
    On = 0,
    /// Hold camera free for 1.5 s after mouse motion, then auto-center smoothly.
    Auto = 1,
    /// Never auto-center vehicle camera while in a vehicle.
    Off = 2,
}

impl AutoCenterMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub fn ini_value(self) -> &'static str {
        match self {
            Self::On => "1",
            Self::Auto => "auto",
            Self::Off => "0",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Off,
            _ => Self::On,
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            _ => None,
        }
    }
}

pub(super) static VEHICLE_AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::On as u8);
/// `keyboard_driving` / `LARP_KEYBOARD_DRIVING` (on by default in Classic PC; `crate::vehicle`).
pub(super) static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
/// The capture was let go because the world map opened; taken back when it closes.
pub(super) static MAP_RELEASED: AtomicBool = AtomicBool::new(false);
/// Capture handoff across the F10 settings menu open/close lifecycle (matching
/// `MAP_RELEASED`): 0 = idle, 1 = F10 released capture before the 8 ms poll
/// thread opened the menu, 2 = menu observed open (re-capture once it closes).
pub(super) const MENU_CAP_IDLE: u8 = 0;
pub(super) const MENU_CAP_F10_PENDING: u8 = 1;
pub(super) const MENU_CAP_OPEN: u8 = 2;
pub(super) static MENU_CAPTURE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(MENU_CAP_IDLE);
/// True while the player holds `right_stick_mouse` (default Alt) under
/// `LARP_MOUSE_CAMERA=direct` to steer the 360-degree Right Stick with the mouse.
pub(super) static RIGHT_STICK_MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cached map-open flag updated every 8 ms poll so high-rate `WM_INPUT` packets
/// avoid calling `mapmouse::is_map_active()` during live captured gameplay (with
/// a 50 ms staleness guard for hybrid `HOST_PAD_USED` sessions).
pub(super) static MAP_OPEN_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static LAST_MAP_POLL_US: AtomicU64 = AtomicU64::new(0);
pub(super) const MAP_HINT_MAX_AGE_US: u64 = 50_000;

/// True while `mnk_pad` has active keyboard-driving button remaps (driver's
/// seat, `keyboard_driving = 1`, not in cinematic camera, not holding LB/Tab
/// weapon wheel, not overridden by `F5`). Polled on the UI thread by the live
/// Scaleform prompt hook to switch on-screen icons between on-foot and driving
/// key caps without touching title memory.
pub(super) static DRIVING_PROMPTS_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
}

pub fn driving_prompts_active() -> bool {
    DRIVING_PROMPTS_ACTIVE.load(Ordering::Relaxed)
}
