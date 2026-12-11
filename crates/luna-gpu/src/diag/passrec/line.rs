#[cfg(not(feature = "diagnostics"))]
use super::after::*;
use super::alloc::*;
#[cfg(not(feature = "diagnostics"))]
use super::before::*;
use super::config::*;
use super::constants::*;
#[cfg(not(feature = "diagnostics"))]
use super::consts::*;
use super::counts::*;
#[cfg(not(feature = "diagnostics"))]
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
#[cfg(not(feature = "diagnostics"))]
use super::saver::*;
#[cfg(not(feature = "diagnostics"))]
use super::session::*;
#[cfg(not(feature = "diagnostics"))]
use super::writer::*;
use super::*;

/// The report's line, per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let n: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let f = |i: usize| n[i] as f64 / frames;
    let waiting: u64 = with_alloc(|a| {
        a.chunks
            .iter()
            .filter(|ch| ch.busy && ch.sealed.is_some())
            .map(|ch| ch.used)
            .sum()
    });
    tracing::debug!(
        "  pass recorder, per frame: {:.1} watched executions, {:.1} in full, {:.1} counted only; texture copies {:.1} \
         ({:.1} MiB), refused {:.2} at the frame's cap, {:.2} for room, {:.2} while saving, {:.2} the list had no use of, {:.2} \
         multisampled or other, {:.2} dropped with their frame; {:.1} inputs copied before this frame, {:.1} asset \
         textures copied before this session; constant ranges {:.1} ({:.2} over the cap, {:.2} cut short), {:.1} read on \
         the card, {:.1} not; ring {:.1} MiB a frame of {} MiB; {:.2} executions on lists never submitted; flash detector: {:.2} \
         frames read, {:.2} with no free slot, largest score {:.3}; triggers since the start: {} flashes, {} not \
         saved, {} saves written; toggle {}: {:.2} frames closed, {} dropped, {:.1} MiB queued to the writer and {:.1} \
         written, backlog {:.1} MiB, {:.2} copies lost",
        f(at::WATCHED),
        f(at::FULL),
        f(at::COUNTED),
        f(at::COPIES),
        f(at::COPY_BYTES) / f64::from(1 << 20),
        f(at::CAP),
        f(at::ROOM),
        f(at::FROZEN),
        f(at::STATE),
        f(at::KIND),
        f(at::DROPPED),
        f(at::SAME),
        f(at::ASSET),
        f(at::CONSTS),
        f(at::CONSTS_CAP),
        f(at::CONSTS_CUT),
        f(at::CARD),
        f(at::CARD_NONE),
        f(at::RING_BYTES) / f64::from(1 << 20),
        config().map_or(0, |c| c.ring >> 20),
        f(at::PENDING_LOST),
        f(at::ROWS),
        f(at::ROWS_BUSY),
        f32::from_bits(BEST.swap(0, Relaxed)),
        TRIGGERS[0].load(Relaxed),
        TRIGGERS[1].load(Relaxed),
        TRIGGERS[2].load(Relaxed),
        if TOGGLE.load(Relaxed) { "on" } else { "off" },
        f(at::TOGGLE_FRAMES),
        n[at::TOGGLE_DROPPED],
        f(at::QUEUED_BYTES) / f64::from(1 << 20),
        f(at::WRITTEN_BYTES) / f64::from(1 << 20),
        (QUEUED.load(Relaxed) + waiting) as f64 / f64::from(1 << 20),
        f(at::LOST),
    );
}
