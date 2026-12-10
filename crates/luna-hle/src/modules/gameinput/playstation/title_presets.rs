use super::{Trigger, encode_multi_position};

/// 10-zone `Strength` curves (`0` = disabled, `1..=8` = resistance level).
pub const RIFLE_SHOTGUN_SNIPER: [u8; 10] = [1, 1, 1, 1, 1, 1, 1, 2, 2, 1];
pub const VEH_BRAKE_HEAVY: [u8; 10] = [0, 0, 0, 2, 3, 5, 5, 3, 2, 2];

/// Lightbar RGB colors from `<Category>lightEffects</Category>`.
pub const LIGHTBAR_MAGENTA: [u8; 3] = [0xF3, 0x30, 0xD9];
pub const LIGHTBAR_RED: [u8; 3] = [0xFF, 0x00, 0x00];
pub const LIGHTBAR_AMBER: [u8; 3] = [0x94, 0x4F, 0x00];
pub const LIGHTBAR_WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];

pub fn resistance(strengths: [u8; 10]) -> Trigger {
    encode_multi_position(0x21, strengths, 0)
}
