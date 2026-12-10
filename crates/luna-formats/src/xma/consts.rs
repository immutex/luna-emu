pub const PACKET_BYTES: usize = 2048;
pub(super) const PACKET_BITS: usize = PACKET_BYTES * 8;
pub(super) const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
pub(super) const LENGTH_BITS: u32 = 15;
/// 512 >> 2: the smallest subframe.
pub(super) const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
pub(super) const BLOCK_SIZES: usize = 3;
pub(super) const MAX_BANDS: usize = 29;
pub(super) const MAX_SUBFRAMES: usize = 32;
