use super::stripped_gone_of;

/// The nine tiled shadow programs this test names: a stripped form of any of them keeps its
/// marks. On a 32-lane host three (`d7db57731ada919b`, `b4b0427232707598`,
/// `abd7a22106898c66`) take lane pairs first (`Rule::LanePairs` in `WHOLE`), so for them a
/// stripped form, and the whole stall guard in it, runs only if lane pairs refuse the
/// program.
const SHADOWS: [u64; 9] = [
    0xd7db57731ada919b,
    0xb4b0427232707598,
    0xabd7a22106898c66,
    0xf133e35efed2a48a,
    0x20b78ee12ecdb57d,
    0xce79e9eba7ae0348,
    0xfa0bd10a35bfef3c,
    0x922e1d0ee1e19a85,
    0xbe6ce5d849d51127,
];

#[test]
fn every_shadow_program_is_stripped_gone() {
    for h in SHADOWS {
        assert!(stripped_gone_of(h), "{h:#018x}");
    }
}

/// An entry of [`LDS_BYTES`] goes with code [`CODE`] replaces on every host (the header's
/// LDS is right for the title's own code), in a header's 512-byte steps and inside the
/// 32 KiB a host group may have. (Fork adaptation: upstream also asserted the digest tag
/// via a tags out-param; the fork's digest is `rules_for`, fed inline above.)
#[test]
fn lds_bytes_go_with_replaced_code() {
    for &(len, fnv, bytes) in super::LDS_BYTES {
        assert!(
            super::CODE
                .iter()
                .any(|r| r.len == len && r.fnv == fnv && r.every_host),
            "{len} bytes, {fnv:#018x}: LDS for code no rule of CODE replaces on every host"
        );
        assert!(
            bytes.is_multiple_of(512) && bytes <= 32 * 1024,
            "{fnv:#018x}: {bytes} bytes of LDS"
        );
        assert_eq!(
            super::LDS_BYTES
                .iter()
                .filter(|e| e.0 == len && e.1 == fnv)
                .count(),
            1
        );
    }
    let header = crate::native::ComputeIo {
        rsrc2: 3 << 15,
        threads: [8, 8, 1],
    };
    assert_eq!(super::lds_bytes(&[0x00, 0x00, 0x81, 0xBF], &header), 1536);
}
