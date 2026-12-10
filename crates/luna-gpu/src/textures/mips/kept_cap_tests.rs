use super::trim::{kept_limit, parse_kept_cap};

#[test]
fn the_mip_ceiling_scales_with_the_target_and_honours_explicit_limits() {
    assert_eq!(kept_limit(Some(0), None), 128 << 20);
    assert_eq!(kept_limit(Some(7680 << 20), None), 320 << 20);
    assert_eq!(kept_limit(Some(u64::MAX), None), 512 << 20);
    assert_eq!(kept_limit(Some(7680 << 20), Some(0)), 0);
    assert_eq!(kept_limit(Some(7680 << 20), Some(1024 << 20)), 1024 << 20);
}

#[test]
fn with_no_card_budget_only_an_explicit_limit_keeps_anything() {
    assert_eq!(kept_limit(None, None), 0);
    // LARP_KEPT_MIPS_MB still takes precedence (#2470 item 7).
    assert_eq!(kept_limit(None, Some(256 << 20)), 256 << 20);
    assert_eq!(kept_limit(None, Some(0)), 0);
}

#[test]
fn the_cap_is_megabytes_and_unset_or_unreadable_is_no_cap() {
    assert_eq!(parse_kept_cap(None), None);
    assert_eq!(parse_kept_cap(Some("")), None);
    assert_eq!(parse_kept_cap(Some("lots")), None);
    assert_eq!(parse_kept_cap(Some("-1")), None);
    assert_eq!(parse_kept_cap(Some(" 512 ")), Some(512 << 20));
    assert_eq!(parse_kept_cap(Some("0")), Some(0));
    // Never overflows.
    assert_eq!(parse_kept_cap(Some("18446744073709551615")), Some(1 << 40));
}
