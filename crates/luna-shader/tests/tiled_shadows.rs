//! The rules by hash of the tiled shadow programs, read from their data files as
//! `emit::by_hash` reads them (`include!`).
//!
//! Here, not in `src/emit/by_hash.rs`: that file is among the translator's sources
//! (`luna_shader::sources`), and a test added to it would change the key of every kept
//! translation. The data files are not.

/// The names the entries of `WHOLE` give their rule by (`by_hash::Rule`, which is the
/// crate's own).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    WaveWide,
    LanePairs,
    ConsoleBranches,
    WaveWideMade,
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("../src/emit/by_hash/whole.rs");
const STRIPPED_GONE: &[u64] = include!("../src/emit/by_hash/stripped_gone.rs");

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
/// `WHOLE` gives `Rule::LanePairs` (the variants with no code that moves values between
/// lanes: on a host of 32-lane waves, in lane pairs before any other form; each also
/// stays in `STRIPPED_GONE`, so a stripped form taken when lane pairs refuse a program
/// keeps its marks), derived from `WHOLE` here, and the seven above with no `WHOLE`
/// entry.
#[test]
fn tiled_shadows_without_cross_lane_code_are_lane_pairs() {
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
    for &hash in &NO_WHOLE {
        assert_eq!(
            WHOLE.iter().find(|e| e.0 == hash),
            None,
            "{hash:016x}: named in WHOLE"
        );
    }
    let mut positions: Vec<usize> = Vec::new();
    for hash in lane_pairs.iter().copied().chain(NO_WHOLE) {
        let rule = WHOLE.iter().find(|e| e.0 == hash).map(|e| e.1);
        assert!(
            rule == Some(Rule::LanePairs) || NO_WHOLE.contains(&hash),
            "{hash:016x}"
        );
        assert!(
            STRIPPED_GONE.contains(&hash),
            "{hash:016x}: its stripped form would lose its marks"
        );
        positions.push(
            STRIPPED_GONE
                .iter()
                .position(|&x| x == hash)
                .unwrap_or_else(|| panic!("{hash:016x} not in STRIPPED_GONE")),
        );
    }
    let hi = *positions.iter().max().unwrap();
    let lo = *positions.iter().min().unwrap();
    assert_eq!(hi - lo, 17, "the eighteen form one contiguous block");
}
