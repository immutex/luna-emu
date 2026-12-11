//! Diagnostics: the pass recorder. For chosen
//! programs (`LARP_RECORD`), everything an execution reads and writes, on
//! the card: its textures copied before and after it, its tables' constants
//! as the title had them at the bind and at the submission and as the card
//! reads them, and where it stands among the run's submissions. The title's
//! clears are lines among them ([`clear`]).
//!
//! Two ways to keep it:
//! - The ring: the copies go into one buffer on the card, the records of the
//!   last [`RING_FRAMES`] frames are kept, and nothing is read back
//!   until a trigger fires (a flash in the presented picture,
//!   `LARP_RECORD_FLASH=1`). Then the ring is read back and saved as
//!   `record-<frame>-<n>/`.
//! - The toggle (F8): every
//!   frame's copies go straight into read-back buffers of a pool, and a
//!   writer thread saves each once the card has run its list, into
//!   `record-toggle-<first frame>/`.
//!
//! A copy goes into a buffer with the texture's placed footprint (the bytes
//! a texture of the same format holds, row by row), as `PRB1` files hold
//! them. The toggle's copies are not files of their own: a read-back chunk
//! is one file and a frame's constants are one, and `packs.txt` says where
//! each name lies in them ([`write_chunks`]). Nothing here changes a texture's layout for the title: a copy takes its
//! texture from the layout the list's last use of it needs to the copy
//! source layout and back (`crate::barriers::read_first`).

use luna_core::LockOrPoison as _;
#[cfg(not(feature = "diagnostics"))]
use luna_core::RwLockOrPoison as _;
#[path = "passrec/after.rs"]
mod after;
#[path = "passrec/alloc.rs"]
mod alloc;
#[path = "passrec/at.rs"]
mod at;
#[path = "passrec/before.rs"]
mod before;
#[path = "passrec/config.rs"]
mod config;
#[path = "passrec/constants.rs"]
mod constants;
#[path = "passrec/consts.rs"]
mod consts;
#[path = "passrec/counts.rs"]
mod counts;
#[path = "passrec/frames.rs"]
mod frames;
#[path = "passrec/line.rs"]
mod line;
#[path = "passrec/rows.rs"]
mod rows;
#[path = "passrec/saver.rs"]
mod saver;
#[path = "passrec/session.rs"]
mod session;
#[path = "passrec/writer.rs"]
mod writer;

pub(crate) use after::{after, clear};
pub(crate) use before::{Named, Token, before};
pub use config::on;
pub use constants::key;
pub(crate) use constants::{flip, present_begins, presented, submitted};
pub(crate) use line::line;
pub(crate) use rows::{rows, rows_sent};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
