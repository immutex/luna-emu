use super::*;

pub(super) static RAW_DX: AtomicI32 = AtomicI32::new(0);
pub(super) static RAW_DY: AtomicI32 = AtomicI32::new(0);
pub(super) static WHEEL_ACCUM: AtomicI32 = AtomicI32::new(0);
pub(super) static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
pub(super) static CAPTURED: AtomicBool = AtomicBool::new(false);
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

pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_ACTIVE.load(Ordering::Relaxed)
}
