//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! By default, a graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with. Set `keep_graphics_pipelines = on` or
//! `LARP_KEEP_GRAPHICS_PIPELINES=1` to retain those pipelines through first use.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use luna_core::LockOrPoison as _;
use std::collections::{BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

mod boost;
mod budget;
mod done;
mod leaveout;
mod pending;
mod preconfig;
mod progress;
mod queues;
mod residency;
mod runwait;
mod shared;
mod watchdog;
mod workers;

pub(crate) use budget::{note_gameplay_frames, note_non_gameplay_window};
pub(crate) use done::{ready, waiting};
#[cfg(test)]
pub(crate) use pending::key_of;
pub(crate) use pending::{Pending, key_of_described};
pub(crate) use pending::{evict_idle_to, heap_budget, track};
#[cfg(feature = "diagnostics")]
pub(crate) use pending::{missing, note_dropped};
pub use preconfig::configure_preload_threads;
pub use progress::{holding_input, wait_until_all_made};
pub use residency::configure_graphics_pipeline_residency;
pub(crate) use shared::{created, render_phases_hooked, shared};
pub(crate) use watchdog::{feed_watchdog_at, making_now};
#[cfg(test)]
mod fast_preload_tests;
#[cfg(test)]
mod leave_out_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod world_load_tests;
