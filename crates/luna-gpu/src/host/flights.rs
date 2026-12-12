//! Async GPU flight scheduling, dependency tracking, late landing, relay fetch, and `QueueExecutor` seam.

use super::*;
mod blocked;
mod declared;
mod inflight;
mod lateflags;
mod lateline;
mod latesignal;
mod line;
mod meet;
mod planned;
mod ranges;
mod readsettle;
mod recheck;
mod relay;
mod relaymark;
mod sent;
mod settling;
mod touch;

#[cfg(feature = "diagnostics")]
pub(super) use blocked::blocked_by_steps;
pub(super) use blocked::{
    blocked_by, flying, join_copy_ranges, join_ranges, late_blocked, stale_under_flights, touches,
};
#[cfg(test)]
pub(super) use declared::push_declared_range;
pub(super) use declared::{declared_writes, hand_back, read_backs};
pub(super) use inflight::{flagged_pieces, inflight_tickets_landed};
pub(crate) use lateflags::FILL_LATE;
#[cfg(feature = "diagnostics")]
pub(crate) use lateflags::{CARD_CONSTANTS, CONSTANTS_IN_PLACE};
pub(crate) use lateflags::{air_snapshot, flights_write, flights_write_only};
#[cfg(feature = "diagnostics")]
pub(crate) use lateflags::{copy_late, fill_late, refresh_late};
pub(super) use lateline::late_line;
pub(crate) use latesignal::{late_met, late_signal};
pub(super) use line::{
    LINE, LINE_MOVED, Late, Line, WHY_MOST, WHY_READ, WHY_STALE, WHY_SYNC, line, settle_late_signal,
};
pub(super) use meet::across;
#[cfg(test)]
pub(super) use meet::meet;
#[cfg(feature = "diagnostics")]
pub(super) use planned::RECHECK;
#[cfg(test)]
pub(super) use planned::clone_step_shadow;
pub(crate) use planned::{CARD_COPIES, PLANNED};
pub(super) use planned::{CARD_ORDER, CardCopy, Planned, plan_card_order};
#[cfg(test)]
pub(super) use ranges::merge_release_ranges;
pub(super) use ranges::{Closed, Declared, LATE_MOST, closed_in_line};
#[cfg(feature = "diagnostics")]
pub(crate) use readsettle::ReadSettle;
pub(super) use readsettle::{LATE_STATS, SWEEP_SETTLE_MS, in_air_changed};
pub(super) use recheck::recheck_plan;
#[cfg(feature = "diagnostics")]
pub(crate) use recheck::{say_blocked_copy, say_blocked_refresh};
pub(super) use relay::{RelayFetch, relay_hand_back, relay_wait};
pub(super) use relaymark::{
    FetchMark, INFLIGHT_STATS, LINE_LANDED, QUEUE_ORDER, RELAY_FETCH, RELAY_MOVED, RELAY_STATS,
};
pub(crate) use relaymark::{fallback_fetched_mark, late};
pub(super) use sent::{Flight, Sent, release};
#[cfg(test)]
pub(crate) use settling::set_line_landing;
pub(super) use settling::{LAND_STATS, late_threads};
pub(crate) use settling::{
    reclaim_for_frame_reset, settle_for_fence, settle_for_suspend, settle_now,
};
pub(crate) use touch::PreludeNotes;
pub(super) use touch::{FlightTouch, TexUse, Touch};
#[cfg(test)]
mod late_signal_tests;
#[cfg(test)]
mod nvidia_blackwell_tests;
#[cfg(test)]
mod release_range_tests;
