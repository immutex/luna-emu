/// Slots a thread takes from the region at a time.
pub(super) const BLOCK: u32 = 256;
/// Frames after its last use at which a kept view is let go, and how often
/// the submitting thread looks.
pub(super) const IDLE_FRAMES: u64 = 4;
pub(super) const SWEEP_FRAMES: u64 = 4;
/// The views of per-frame memory a thread has in one set at most: past it
/// the thread begins another set within the frame (a title that presents
/// nothing for a long time has no frames to end one).
pub(super) const FRAMED_MOST: usize = 1 << 15;
/// Changes of host copies kept for those that ask what was told since a
/// count ([`met_since`], [`changes_in`]).
///
/// The pass over the buffer views shaders pick by index (`crate::draw`'s
/// `heap_buffers`) asks once a frame for the changes since its last pass,
/// and looks at every buffer slot of the heap when the log no longer has
/// them all: 83,000-95,000 slots, about 0.1 s. A streaming burst (aiming,
/// upstream #3919: about 2,700 placed textures a frame, each told here,
/// beside the resources made and let go and the buffers registered) can
/// tell more than the 65,536 the log kept: each placed texture, each
/// buffer registered and let go (14,000-16,000 made a frame) is one
/// change. 262,144 holds such a frame four times over, even counting all
/// its 34,000-42,000 views besides. At 24 bytes an entry the log holds
/// 6 MiB once full.
pub(super) const LOG: usize = 1 << 18;
/// The changes [`met_since`] reads at most: past them it answers true, as
/// it did when the log kept no more. It is asked under the log's lock at
/// every staged view a recording thread checks, so a stale stamp must not
/// read the whole log.
pub(super) const MET_LOOK: u64 = 4096;
pub(super) const BUFFER: u32 = 1;
