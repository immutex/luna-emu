use super::{Rule, STRIPPED_GONE, WHOLE, rule_of, stripped_gone_of};

/// The seven tiled shadow programs with no `WHOLE` entry: they have code that moves
/// values between lanes (DPP rows, `v_permlanex16_b32`, `v_readlane_b32`), so lane pairs
/// draw dark tile-sized blocks for them and they have no rule (why is still open).
const NO_WHOLE: [u64; 7] = [
    0xf133e35efed2a48a,
    0x20b78ee12ecdb57d,
    0xce79e9eba7ae0348,
    0xfa0bd10a35bfef3c,
    0x922e1d0ee1e19a85,
    0xbe6ce5d849d51127,
    0x191ecaed66eea3b1,
];

/// The eighteen tiled shadow programs of `STRIPPED_GONE`'s contiguous block: the eleven
/// `WHOLE` gives `Rule::LanePairs`, derived from `WHOLE` here, and the seven above with
/// no `WHOLE` entry. A stripped form of any of them keeps its marks; for the lane-pairs
/// eleven a stripped form, and the whole stall guard in it, runs only if lane pairs
/// refuse the program.
#[test]
fn every_shadow_program_is_stripped_gone() {
    let lane_pairs: Vec<u64> = WHOLE
        .iter()
        .filter(|e| e.1 == Rule::LanePairs)
        .map(|e| e.0)
        .collect();
    assert_eq!(
        lane_pairs.len(),
        11,
        "WHOLE LanePairs entries: {lane_pairs:#x?}"
    );
    for &h in &NO_WHOLE {
        assert_eq!(rule_of(h), None, "{h:#018x}: named in WHOLE");
    }
    let mut positions: Vec<usize> = Vec::new();
    for h in lane_pairs.iter().copied().chain(NO_WHOLE) {
        assert!(stripped_gone_of(h), "{h:#018x}");
        positions.push(
            STRIPPED_GONE
                .iter()
                .position(|&x| x == h)
                .unwrap_or_else(|| panic!("{h:#018x} not in STRIPPED_GONE")),
        );
    }
    let hi = *positions.iter().max().unwrap();
    let lo = *positions.iter().min().unwrap();
    assert_eq!(hi - lo, 17, "the eighteen form one contiguous block");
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
