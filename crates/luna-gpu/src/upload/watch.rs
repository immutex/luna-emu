//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`luna-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! A system call writing into a guarded block fails (none is known to).

use luna_core::LockOrPoison as _;
#[cfg(feature = "diagnostics")]
use luna_core::LockOrPoison as _;
use luna_core::RwLockOrPoison as _;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
mod ahead;
mod ask;
#[cfg(feature = "diagnostics")]
pub(crate) mod calls;
mod guardops;
mod guards;
mod handler;
mod journal;
mod opening;
mod remapping;
mod spans;
mod viewshort;
mod writing;

#[cfg(feature = "diagnostics")]
pub(crate) use ahead::slow_asks;
pub(crate) use ahead::{ask_ahead, ask_ahead_done, ask_once, ask_once_end};
#[cfg(test)]
pub(crate) use ask::asked;
pub(crate) use ask::{asked_any, writes, writes_into, wrote};
pub(crate) use guardops::{read_only_why, views_mapped};
pub(crate) use guards::locks_state;
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use guards::{ALIASES, LOCK_WAITS, MANY_VIEWS};
#[cfg(feature = "diagnostics")]
pub(crate) use handler::observe;
pub(crate) use journal::kept;
pub(crate) use opening::opening;
#[cfg(any(feature = "diagnostics", test))]
pub use remapping::{Reading, Remapping};
pub use remapping::{
    title_memory_reading, title_memory_reading_now, title_memory_remapped, title_memory_remapping,
    title_memory_view_again,
};
pub(crate) use spans::{REMAPS, VIEW_CALLS};
pub(crate) use viewshort::VIEWS_ALIVE;
pub use viewshort::ViewShort;
pub use viewshort::{title_memory_view_call, title_memory_view_cut, title_memory_view_short};
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use writing::Writing;
pub use writing::{kernel_write_begins, kernel_wrote};
pub(crate) use writing::{our_write, writing};
#[cfg(test)]
mod tests;
pub(crate) const PAGE: usize = 64 << 10;
