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
use super::consts::*;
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
use super::*;

/// Since the last report.
pub(super) static COUNTS: [AtomicU64; at::N] = [const { AtomicU64::new(0) }; at::N];
/// Since the start: flashes found, triggers that were not saved (no saves
/// left, not re-armed, the toggle on), saves written.
pub(super) static TRIGGERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Bytes handed to the writer and not yet written.
pub(super) static QUEUED: AtomicU64 = AtomicU64::new(0);
/// The largest flash score since the last report (f32 bits).
pub(super) static BEST: AtomicU32 = AtomicU32::new(0);

pub(super) fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

// ----------------------------------------------------------------------------
// Records

/// Where a copy's bytes are on the card.
#[derive(Clone, Copy)]
pub(super) enum Dest {
    /// At this position of the ring's stream (the byte is `pos % cap`).
    Ring { pos: u64, len: u64 },
    /// In a toggle chunk.
    Pool { chunk: usize, offset: u64 },
}

/// What came of a texture copy.
pub(super) enum Outcome {
    Copied(Dest),
    /// Copied before (this frame as an input, or this session as an asset
    /// texture): the execution and the place of that copy.
    Same(u64, String),
    Refused(&'static str),
}

pub(super) struct TexCopy {
    /// `in` (before the execution) or `out` (after it).
    pub(super) role: &'static str,
    pub(super) place: String,
    /// The title's resource and the host texture.
    pub(super) resource: usize,
    pub(super) host: usize,
    pub(super) format: u32,
    /// The footprint's format, and the texture's size (w, h, depth or
    /// slices).
    pub(super) footprint: u32,
    pub(super) size: [u32; 3],
    /// The box copied, in texels: x, y, w, h.
    pub(super) boxed: [u32; 4],
    pub(super) pitch: u32,
    pub(super) rows: u32,
    pub(super) state: u32,
    pub(super) outcome: Outcome,
}

impl TexCopy {
    pub(super) fn tail(&self, exec: u64) -> String {
        format!("e{exec}-{}-{}.prb", self.role, file_word(&self.place))
    }

    pub(super) fn header(&self) -> [u32; 5] {
        [
            self.boxed[2],
            self.boxed[3],
            self.footprint,
            self.pitch,
            self.rows,
        ]
    }
}
