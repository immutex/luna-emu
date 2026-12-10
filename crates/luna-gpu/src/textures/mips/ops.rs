use super::handles::*;
use super::notes::*;
use super::types::*;
use super::*;

/// What a drain puts on the queue for the handles (`Host::texture_send`),
/// in the order queued.
pub(crate) enum Op {
    /// Detiled levels into a change's texture: per subresource, the
    /// footprint of its bytes in `buffer`.
    Upload {
        into: Arc<Hosted>,
        buffer: ID3D12Resource,
        copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        arena: Option<usize>,
    },
    /// Raw tiled bytes detiled by compute into a copy-ready footprint.
    GpuUpload {
        into: Arc<Hosted>,
        subresource: u32,
        prepared: crate::detile_gpu::Prepared,
    },
    /// Levels a change keeps, from the texture the handle showed into the
    /// change's: (source subresource, destination subresource).
    Copy {
        from: Arc<Hosted>,
        into: Arc<Hosted>,
        subresources: Vec<(u32, u32)>,
    },
    /// `hosted` is the handle's texture from now on: the copies before
    /// this go ahead of the submission whose drain has it, and the slots
    /// showing the handle are made again after them.
    Shows { handle: u64, hosted: Arc<Hosted> },
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Op {}

pub(super) static OPS: Mutex<Vec<Op>> = Mutex::new(Vec::new());

pub(super) fn queue(ops: impl IntoIterator<Item = Op>) {
    OPS.lock_or_poison().extend(ops);
}

/// What waits for the submission about to start, in order.
pub(crate) fn take() -> Vec<Op> {
    std::mem::take(&mut *OPS.lock_or_poison())
}

/// The record of `handle`, or the premise its use breaks: not of a
/// handle's shape or never handed out ([`UNKNOWN`]), released ([`STALE`]).
pub(super) fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record_in(&mut m.slots, handle)
}

/// [`record`], in the handles' slots alone (beside the store).
pub(super) fn record_in(slots: &mut [Slot], handle: u64) -> Result<&mut Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = slots.get_mut(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_mut().ok_or(STALE)
}
