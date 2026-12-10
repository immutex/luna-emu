/// The keys that fly an aircraft from the pilot's seat (`flight_*`,
/// `flight_gear` in `controls.ini`). All unbound by default (the Modern PC
/// profile): mouse & keyboard then flies as before, through the on-foot keys.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct FlightBinds {
    pub(super) throttle_up: Vec<u8>,
    pub(super) throttle_down: Vec<u8>,
    pub(super) yaw_left: Vec<u8>,
    pub(super) yaw_right: Vec<u8>,
    pub(super) pitch_down: Vec<u8>,
    pub(super) pitch_up: Vec<u8>,
    pub(super) roll_left: Vec<u8>,
    pub(super) roll_right: Vec<u8>,
    pub(super) fire: Vec<u8>,
    pub(super) gear: Vec<u8>,
}

impl FlightBinds {
    pub(super) fn all(&self) -> impl Iterator<Item = u8> + '_ {
        [
            &self.throttle_up,
            &self.throttle_down,
            &self.yaw_left,
            &self.yaw_right,
            &self.pitch_down,
            &self.pitch_up,
            &self.roll_left,
            &self.roll_right,
            &self.fire,
            &self.gear,
        ]
        .into_iter()
        .flatten()
        .copied()
    }

    /// Any flight key is bound: only then is the pilot's seat read and flown.
    pub(super) fn any(&self) -> bool {
        self.all().next().is_some()
    }

    pub(super) fn claims(&self, vk: u8) -> bool {
        self.all().any(|k| k == vk)
    }
}

pub(super) const MB_LEFT: u32 = 1 << 0;
pub(super) const MB_RIGHT: u32 = 1 << 1;
pub(super) const MB_MIDDLE: u32 = 1 << 2;
pub(super) const MB_X1: u32 = 1 << 3;
pub(super) const MB_X2: u32 = 1 << 4;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Bindings {
    // Map of virtual key code -> button bit
    pub(super) buttons: Vec<(u8, u32)>,
    /// Keys or side mouse buttons that press LS + RS simultaneously (Focus / Special).
    pub(super) focus_vks: Vec<u8>,
    pub(super) left_trigger_vk: u8,
    pub(super) right_trigger_vk: u8,
    pub(super) move_up: Vec<u8>,
    pub(super) move_down: Vec<u8>,
    pub(super) move_left: Vec<u8>,
    pub(super) move_right: Vec<u8>,
    /// Vehicle handbrake key when `keyboard_driving = 1` (default Space -> Xbox A,
    /// yielding back to Xbox X in Cinematic Camera so holding Space enables Auto Drive).
    pub(super) handbrake_vk: u8,
    /// Modifier held under `LARP_MOUSE_CAMERA=direct` to steer the analog Right Stick
    /// with the mouse (carjacking, lockpicking, fishing; default Alt).
    pub(super) right_stick_mouse_vk: u8,
    /// Keyboard fallback for the right stick (default I/K/J/L).
    pub(super) right_stick_up: Vec<u8>,
    pub(super) right_stick_down: Vec<u8>,
    pub(super) right_stick_left: Vec<u8>,
    pub(super) right_stick_right: Vec<u8>,
    /// Held: walk (the left stick shortened to `walk_scale`). None unless
    /// `walk` in controls.ini or `LARP_WALK_KEY` names keys.
    pub(super) walk_vks: Vec<u8>,
    /// Held while driving (`keyboard_driving`): sounds the horn (presses LS). None by default.
    pub(super) horn_vks: Vec<u8>,
    /// Held while driving: radio / vehicle menu (presses D-pad Left). None by default.
    pub(super) radio_vks: Vec<u8>,
    /// Held while driving: headlights (presses X). None by default.
    pub(super) headlights_vks: Vec<u8>,
    /// Held: the mouse places the left / right stick (puzzle drag). None by default.
    pub(super) left_drag_vks: Vec<u8>,
    pub(super) right_drag_vks: Vec<u8>,
    /// Pilot-seat keys. None by default.
    pub(super) flight: FlightBinds,
}
