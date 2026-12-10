use super::leaveout::parse_leave_out;

#[test]
fn parses_prefixed_and_unprefixed_hashes_case_insensitively() {
    let (hashes, invalid) = parse_leave_out(Some(
        " 0xC10E7D95D8266D2A, 0X43FC2AF1F70920F1, c10e7d95d8266d2a, ",
    ));
    assert_eq!(hashes, ["c10e7d95d8266d2a", "43fc2af1f70920f1",]);
    assert!(invalid.is_empty());
}

#[test]
fn reports_non_hash_tokens_and_ignores_empty_entries() {
    let (hashes, invalid) = parse_leave_out(Some(" , all,not-a-hash,0x,1234, "));
    assert!(hashes.is_empty());
    assert_eq!(invalid, ["all", "not-a-hash", "0x", "1234"]);
    assert_eq!(parse_leave_out(None), (Vec::new(), Vec::new()));
    assert_eq!(parse_leave_out(Some(" , ")), (Vec::new(), Vec::new()));
}
