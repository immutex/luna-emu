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

#[cfg(any(feature = "diagnostics", test))]
pub(super) use backtrans::present_back_end_transitions;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use borderless::{
    Borderless, ON_ALT_ENTER, WINDOWED, WM_APP_BORDERLESS, WM_APP_WINDOWED, Windowed,
    report_key_switch, switch_borderless,
};
pub use borderless::{alt_enter, on_alt_enter, set_borderless};
pub use headline::build_name;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use headline::{HEADLINE_FIGURES, Headline};
pub(crate) use makewindow::is_nvidia_blackwell_description;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use makewindow::{make_window, pump};
#[cfg(any(feature = "diagnostics", test))]
pub(super) use meter::Meter;
pub(super) use plots::Presenter;
#[cfg(feature = "diagnostics")]
pub(super) use plots::TAKEN_BY_LINES;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use plots::{PLOTTED, Plots, TAKEN_EACH_SECOND};
pub(crate) use sizes::frames_generated;
pub(crate) use sizes::present_flags;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use sizes::{
    OUTPUT_SIZE, PRESENT_WINDOW, TEARING, client_size, downscaled, exceeds_monitor,
    oversized_generation_warning, swap_chain_exceeds_monitor, swap_chain_flags,
};
pub(crate) use swapcfg::swap_format;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use swapcfg::{
    BUFFERS, MAX_FRAME_LATENCY_CAP, buffers, max_frame_latency, parse_max_frame_latency,
    parse_swapchain_buffers, pop_excess_present_flight, prune_landed_present_flights,
    resolve_swapchain_buffers, swapchain_buffers_override,
};
#[cfg(test)]
pub(super) use winproc::window_proc;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use winproc::{
    ON_PRESENTER_MESSAGE, decode_presenter_message_handler, handle_presenter_window_proc, window,
};
pub use winproc::{WindowMessageHandler, dispatch_presenter_message, on_presenter_message};
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use winstate::TEXTURE_READ;
#[cfg(any(feature = "diagnostics", test))]
pub(super) use winstate::{SHOWN_IN, title_window, window_alive};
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
