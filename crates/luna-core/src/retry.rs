//! Pacing for retrying a failed make (a host heap, an allocator): a make
//! that cannot succeed must not be retried on every call several times a
//! draw. One process-wide clock and one rest bound, shared by the cells
//! that rest after a failure (`luna-gpu`'s descriptor host heap and texture
//! allocator); time is milliseconds since the first ask.

/// How long a failed make rests before the next attempt.
pub const RETRY_REST_MS: u64 = 1000;

/// Whether a make may be tried at `now_ms`, the last failure at
/// `last_fail_ms` (0: never failed).
pub fn retry_due(last_fail_ms: u64, now_ms: u64) -> bool {
    last_fail_ms == 0 || now_ms.saturating_sub(last_fail_ms) >= RETRY_REST_MS
}

/// Milliseconds since this module's first ask (the retry clock's epoch).
pub fn retry_now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::retry_due;

    #[test]
    fn a_failed_make_rests_before_the_next_try() {
        assert!(retry_due(0, 0));
        assert!(!retry_due(100, 1099));
        assert!(retry_due(100, 1100));
    }
}
