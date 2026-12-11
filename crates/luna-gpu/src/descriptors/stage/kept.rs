use super::live::*;
use super::staged::*;
use super::*;

/// A kept view: a record's staged view, the one all threads name.
pub(crate) struct Kept {
    pub(super) staged: Staged,
    pub(super) view: View,
    /// The record's words (generation above, `i` below).
    pub(super) key: u64,
    /// The addresses whose changes the view is made again for ([`range`]).
    pub(super) range: Option<(u64, u64)>,
    /// [`SEQ`] when its making began: every change up to it was there for
    /// the making to see.
    pub(super) stamp: u64,
    /// Kept by address ([`SHARED`]): a change told since its making met
    /// `range` ([`changed`], which finds the view in [`RANGED_PLACED`]). It
    /// answers no more.
    pub(super) met: AtomicBool,
    /// Of a buffer view: the host copy it reads, resolved at its making
    /// after `stamp` was taken. It stands while the view answers. It holds
    /// the copy no longer than `staged` holds the copy's buffer (a window
    /// outside buffers goes only when nothing holds either,
    /// `crate::shadow::let_go_idle`).
    pub(super) resolved: Option<Resolved>,
    /// Of a texture view: what a use of it finds it to be
    /// (`super::super::host::TextureUse`), found at its making after `stamp` was
    /// taken and after its host view was made. It stands while the view
    /// answers: each event that makes it another (`TextureUse` names them)
    /// makes the view again. It holds the host
    /// copy whose texture `staged` holds already, and no more: a view whose
    /// host side has a twin (an unordered view of a depth texture, whose
    /// host view is of the twin) keeps none, and its uses find it again.
    pub(super) texture: Option<super::super::host::TextureUse>,
    /// Kept by address: the frame of its last use plus one.
    pub(super) used: AtomicU64,
}

impl Drop for Kept {
    fn drop(&mut self) {
        if let Some(resource) = &self.staged.resource
            && let Some(heap) = super::heap::heap()
        {
            // Staged::drop publishes the slot to other threads and retires the resource.
            // Replace the descriptor while we still own both.
            super::super::host::null_for_retired(
                &self.view,
                super::heap::cpu(heap, self.staged.slot),
                resource,
            );
            super::super::host::write_shift(heap.shifts.as_deref(), self.staged.index, 0);
            super::super::host::write_view_addr(heap.view_addrs.as_deref(), self.staged.index, 0);
        }
    }
}
