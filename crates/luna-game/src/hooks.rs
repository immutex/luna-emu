//! The hooks we place in the title's own code, by build: where each
//! function is, what its first instructions are (the signature a detour
//! checks before it writes, and what it moves), and what the function
//! means to us. Offsets are for one exact executable.

/// A title function to detour.
pub use luna_core::title::Function;
mod copyback;
mod heapglobals;
mod hookstable;
mod hookstructs;
mod load;
mod mipcounts;
mod pieces;
mod speech;
mod streamed;
mod tables;
mod tailstructs;
mod viewports;

pub use copyback::{
    CopyBack, CopyBackCalls, CopyBackGlobals, RainHeightRange, VideoPlanes, WaterSetB,
};
pub use heapglobals::{FrameHeapGlobals, MaterialInstances, RecordPool, TransientPages, ViewItems};
pub use hookstructs::{FenceWait, Hooks};
pub use load::{Load, PiecesCalls, PiecesGlobals};
pub use mipcounts::{LodScale, MipCounts, ReadbackCalls, SettingsManager, StreamPager};
pub use pieces::Pieces;
pub use speech::{AudioMixUnlock, Speech};
pub use streamed::{StreamedChunks, WatchedRings, WcHeapWrites};
pub use tables::{DescriptorTables, GlobalTables, HeapEvents, RenderPhases};
pub use tailstructs::{FirstPerson, Population, hooks};
pub use viewports::{Capacities, RangeAllocator, UpscalerMode, Viewports};
#[cfg(test)]
mod tests;
