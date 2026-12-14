//! Hooks in the title's own code, placed before it runs: the table for
//! the build is `luna_game::hooks`, the detours are the loader's, and
//! what a hook learns goes to the graphics side.

use luna_core::LockOrPoison as _;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// How loudly a detour that could not be placed is said.
#[derive(Clone, Copy)]
pub(super) enum PlaceSev {
    #[cfg(feature = "diagnostics")]
    Debug,
    Warn,
    Error,
}

/// Places one detour through `place`, saying where it went (debug) or,
/// at `sev`, that it was not placed and what that loses (`without`, when
/// there is something to lose). Returns whether it was placed; it never
/// returns from the caller, so aborting, continuing and any `println`/
/// `not_used` surface stay outside, at the site.
pub(super) fn place_one<E: std::fmt::Display>(
    sev: PlaceSev,
    name: &str,
    rva: usize,
    area: &str,
    without: Option<&str>,
    place: impl FnOnce() -> Result<(), E>,
) -> bool {
    match place() {
        Ok(()) => {
            tracing::debug!("hook: {name} at title+{rva:#x} ({area})");
            true
        }
        Err(e) => {
            let message = match without {
                Some(without) => {
                    format!("hook: {name} at title+{rva:#x} not placed: {e}; {without} ({area})")
                }
                None => format!("hook: {name} at title+{rva:#x} not placed: {e} ({area})"),
            };
            match sev {
                #[cfg(feature = "diagnostics")]
                PlaceSev::Debug => tracing::debug!("{message}"),
                PlaceSev::Warn => tracing::warn!("{message}"),
                PlaceSev::Error => tracing::error!("{message}"),
            }
            false
        }
    }
}

mod audio;
mod bvh;
mod caps;
mod crowd;
mod fence;
mod firstperson;
mod globaltables;
mod mips;
mod pager;
mod phases;
mod rangealloc;
mod streamed;
mod titlesettings;
mod uipool;
mod upscaler;
mod video;
mod voicelines;
mod wcheap;

pub use audio::{audio_mix_unlock, spatial_audio_init};
pub use bvh::bvh_memory;
pub use caps::capacities;
pub use crowd::population;
pub use fence::{constant_uploads, fence_wait};
pub use firstperson::{first_person, turn_limit};
pub use globaltables::{descriptor_tables, global_tables};
pub(crate) use luna_loader::title_tls_block;
#[cfg(feature = "diagnostics")]
pub use mips::mip_counts;
pub use pager::stream_pager;
pub use phases::{reflex, render_phases, render_phases_create};
pub use rangealloc::range_allocator;
pub use streamed::streamed_final;
pub use titlesettings::{
    lod_scale, rain_height_range, settings, stream_band_choice, view_pool_free,
};
pub(crate) use uipool::ui_pool_bytes_for_layout;
pub use uipool::{ui_pool_for_resolution, ultrawide_output};
pub use upscaler::{
    camera_source, frame_reset_for_hud, own_upscaler_sizes, upscaler_mode, upscaler_mode_pick_only,
};
pub use video::video_planes;
#[cfg(feature = "diagnostics")]
pub use voicelines::speech;
pub use wcheap::wcheap_final;
pub(crate) use wcheap::{lock_at, resource_at};
#[cfg(test)]
mod lod_scale_tests;
#[cfg(test)]
mod range_allocator_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod ui_pool_tests;
