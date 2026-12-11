#[cfg(not(feature = "diagnostics"))]
use super::after::*;
#[cfg(not(feature = "diagnostics"))]
use super::alloc::*;
#[cfg(not(feature = "diagnostics"))]
use super::before::*;
#[cfg(not(feature = "diagnostics"))]
use super::config::*;
#[cfg(not(feature = "diagnostics"))]
use super::constants::*;
#[cfg(not(feature = "diagnostics"))]
use super::counts::*;
#[cfg(not(feature = "diagnostics"))]
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
#[cfg(not(feature = "diagnostics"))]
use super::saver::*;
#[cfg(not(feature = "diagnostics"))]
use super::session::*;
#[cfg(not(feature = "diagnostics"))]
use super::writer::*;
#[cfg(not(feature = "diagnostics"))]
use super::*;

/// Placed footprints start on 512 bytes.
pub(super) const ALIGN: u64 = 512;
/// The read-back buffer a save of the ring goes through.
pub(super) const STAGING: u64 = 64 << 20;
/// Frames after which a list's watched executions that were never
/// submitted, and a toggle chunk's copies whose lists were never submitted,
/// are given up.
pub(super) const GIVE_UP: u64 = 120;

// ----------------------------------------------------------------------------
// Switches

pub(super) struct Watch {
    /// 8 or 16 lowercase hex digits: the program hash's first digits.
    pub(super) prefix: String,
    /// Textures too (no `:c` suffix).
    pub(super) textures: bool,
}

/// Frames the ring keeps, sized to the flash detector's 4 slots (`SLOTS`): a
/// flash in frame b is found once frame b+1's rows are read, up to 3
/// presents later, so at that present the ring must still hold b-1 to b+4.
pub(super) const RING_FRAMES: usize = 8;
/// The most bytes of one constant range kept.
pub(super) const CONST_MAX: u32 = 4096;
/// Saves of the ring at most, and the frames between two.
pub(super) const MOST_SAVES: u32 = 6;
pub(super) const REARM: u64 = 120;
/// The flash detector: rows and columns of blocks sampled in the presented
/// picture (rows a multiple of 4), the jump from both neighbours that is a
/// flash where the neighbours agree within `AGREE`, and the blocks that must
/// show it.
pub(super) const FLASH_ROWS: u32 = 36;
pub(super) const FLASH_COLUMNS: u32 = 32;
pub(super) const JUMP: f32 = 0.06;
pub(super) const AGREE: f32 = 0.02;
pub(super) const FLASH_BLOCKS: u32 = 1;
/// The crop applies to textures of this many texels or more a side.
pub(super) const CROP_MIN: u32 = 64;

pub(super) struct Config {
    pub(super) watch: Vec<Watch>,
    /// Executions of a watched program recorded in full per frame.
    pub(super) first: u32,
    /// Texture copies and constant ranges a frame.
    pub(super) copies: u32,
    pub(super) consts: u32,
    pub(super) ring: u64,
    pub(super) flash: bool,
    /// x, y, w, h in fractions of each texture.
    pub(super) crop: Option<[f32; 4]>,
    /// Depth textures are copied too.
    pub(super) depth: bool,
    pub(super) pool: u64,
    pub(super) chunk: u64,
    pub(super) backlog: u64,
    pub(super) session_cap: u64,
}
