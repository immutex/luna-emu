#![warn(clippy::undocumented_unsafe_blocks)]

//! Shared plumbing for every Luna crate and tool.
//!
//! * [`brand`]: single source of truth for application identity and env prefixes.
//! * [`config`]: typed environment & directory resolution (`LUNA_*` with `LARP_*` fallback).
//! * [`policy`]: refusing to write game-derived data into any source tree.
//! * [`logging`]: one tracing setup for all binaries.

pub mod brand;
pub mod config;
pub mod hash;
pub mod i18n;
pub mod locks;
pub mod logging;
pub mod pad;
pub mod policy;
pub mod retry;
pub mod switch;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod title;

pub use config::Config;
pub use hash::{FastHash, FastHasher, FastMap, FastSet};
pub use locks::{LockOrPoison, RwLockOrPoison};
pub use policy::{PolicyError, ensure_outside_repo};

/// Native ultrawide output selected and verified by the runner before GPU startup.
pub static NATIVE_OUTPUT: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
