use super::heap::*;
use super::*;

/// A host view in a staging slot, with the host resource it shows. Its
/// slot is given back and its resource let go when its kept view is
/// dropped, which only the order of lists does ([`retire`]).
pub(crate) struct Staged {
    pub(super) slot: u32,
    /// The slot's index in its heap.
    pub(super) index: u32,
    pub(super) resource: Option<ID3D12Resource>,
    /// Diagnostics: what its making noted (`crate::nullviews::last`), for
    /// the stages that read it.
    #[cfg(feature = "diagnostics")]
    pub(super) why: u8,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Staged {}
// SAFETY: as above.
unsafe impl Sync for Staged {}

impl Drop for Staged {
    fn drop(&mut self) {
        if let Some(heap) = heap() {
            heap.free.lock_or_poison().push(self.slot);
        }
        // A running submission may still read it.
        if let Some(resource) = self.resource.take() {
            crate::host::retire_release(0, resource);
        }
    }
}
