//! XMA2, the console's hardware audio codec: mono or stereo WMA Pro frames of
//! 512 samples per channel, packed into 2048-byte packets.
//!
//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.

mod tables;

use std::sync::OnceLock;

use tables::*;
mod bits;
mod consts;
mod cursor;
mod deccoeff;
mod decframe;
mod decnew;
mod decsub;
mod imdct;
mod quant;
mod types;
mod windowfn;

pub use consts::{FRAME_SAMPLES, PACKET_BYTES, SUBFRAME_SAMPLES};
pub use cursor::{read_frame, read_frame_into};
pub use decnew::{Carry, Decoder};
pub use types::{Error, Frame, FrameMeta, Packet, packet};
#[cfg(test)]
mod tests;
