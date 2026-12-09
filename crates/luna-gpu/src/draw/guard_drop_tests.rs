use super::*;

#[test]
fn guard_drop_logs_once_per_reason_and_tracks_cumulative_counts() {
    let counters: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let drop = |reason, message| record_guard_drop_in(&counters, reason, message);
    assert!(!drop(GuardDrop::IndexLenZero, "index len zero"));
    assert!(!drop(GuardDrop::IndexLenZero, "index len zero"));
    assert!(!drop(GuardDrop::NoZerosBuffer, "no zeros"));
    assert_eq!(guard_drop_totals(&counters), [2, 1]);
}

#[test]
fn guard_drop_report_warns_once_then_debugs_on_subsequent_updates() {
    let logged = AtomicU64::new(0);
    assert_eq!(next_guard_drop_report(&logged, 0), GuardDropReport::None);
    assert_eq!(next_guard_drop_report(&logged, 2), GuardDropReport::Warn);
    assert_eq!(next_guard_drop_report(&logged, 2), GuardDropReport::None);
    assert_eq!(next_guard_drop_report(&logged, 5), GuardDropReport::Debug);
    assert_eq!(next_guard_drop_report(&logged, 5), GuardDropReport::None);
}
