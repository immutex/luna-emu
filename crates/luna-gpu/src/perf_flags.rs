//! Opt-in GPU performance tuning flags.

use std::sync::OnceLock;

/// `LUNA_OPT_RECORD_PRIORITY` (legacy `LARP_OPT_RECORD_PRIORITY`, opt-in):
/// 1 (`1` or `on`) raises title recording threads to `THREAD_PRIORITY_HIGHEST`;
/// 2 (`ab`) toggles per report interval for A/B measurement; 0 (default) leaves
/// thread priority untouched.
pub(crate) fn opt_record_priority() -> u8 {
    *RECORD_PRIORITY.get_or_init(|| {
        let mode = record_priority_mode(luna_core::config::env_var("OPT_RECORD_PRIORITY").as_deref());
        tracing::info!(
            mode,
            "perf: title recording threads at HIGHEST priority (LUNA_OPT_RECORD_PRIORITY)"
        );
        mode
    })
}

static RECORD_PRIORITY: OnceLock<u8> = OnceLock::new();

/// Returns [`opt_record_priority`] if already initialized, else 0 without reading env.
pub(crate) fn record_priority_if_read() -> u8 {
    RECORD_PRIORITY.get().copied().unwrap_or(0)
}

fn record_priority_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") => 1,
        Some(v) if v.eq_ignore_ascii_case("ab") => 2,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::record_priority_mode;

    #[test]
    fn record_priority_is_opt_in() {
        for (v, mode) in [
            (None, 0),
            (Some(""), 0),
            (Some("0"), 0),
            (Some("off"), 0),
            (Some("yes"), 0),
            (Some("1"), 1),
            (Some(" on "), 1),
            (Some("ON"), 1),
            (Some("ab"), 2),
            (Some("AB\r\n"), 2),
        ] {
            assert_eq!(record_priority_mode(v), mode, "{v:?}");
        }
    }
}
