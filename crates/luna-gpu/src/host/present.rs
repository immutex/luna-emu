//! Swapchain presentation, Win32 window loop, frame pacing (`Meter`/`Plots`), and `DisplaySurface` seam.

#[cfg(feature = "diagnostics")]
use super::report::ON_REPORT;
use super::*;

mod backtrans;
mod borderless;
mod headline;
mod makewindow;
mod meter;
mod plots;
mod presenter;
mod presenting;
mod sizes;
mod swapcfg;
mod winproc;
mod winstate;

#[cfg(test)]
pub(super) use backtrans::present_back_end_transitions;
#[cfg(test)]
pub(super) use borderless::{Borderless, WINDOWED, Windowed, report_key_switch};
pub use borderless::{alt_enter, on_alt_enter, set_borderless};
pub use headline::build_name;
#[cfg(test)]
pub(super) use headline::{HEADLINE_FIGURES, Headline};
pub(crate) use makewindow::is_nvidia_blackwell_description;
#[cfg(test)]
pub(super) use meter::Meter;
pub(super) use plots::Presenter;
pub(crate) use sizes::frames_generated;
pub(crate) use sizes::present_flags;
#[cfg(test)]
pub(super) use sizes::{downscaled, oversized_generation_warning};
pub(crate) use swapcfg::swap_format;
#[cfg(test)]
pub(super) use swapcfg::{
    MAX_FRAME_LATENCY_CAP, parse_max_frame_latency, parse_swapchain_buffers,
    pop_excess_present_flight, resolve_swapchain_buffers,
};
#[cfg(test)]
pub(super) use winproc::handle_presenter_window_proc;
#[cfg(test)]
pub(super) use winproc::window_proc;
pub use winproc::{WindowMessageHandler, dispatch_presenter_message, on_presenter_message};
#[cfg(test)]
pub(super) use winstate::SHOWN_IN;
pub(crate) use winstate::{legal_for, presented, shown_client_size, shown_dpi, use_class};
#[cfg(test)]
mod alt_enter_tests;
#[cfg(test)]
mod borderless_tests;
#[cfg(test)]
mod headline_tests;
#[cfg(test)]
mod meter_tests;
#[cfg(test)]
mod present_back_transitions_tests;
#[cfg(test)]
mod present_pacer_tests;
#[cfg(test)]
mod presenter_window_proc_tests;
