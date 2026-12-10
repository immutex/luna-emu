use super::copyback::*;
use super::heapglobals::*;
use super::hookstable::*;
use super::hookstructs::*;
use super::load::*;
use super::mipcounts::*;
use super::pieces::*;
use super::speech::*;
use super::streamed::*;
use super::tables::*;
use super::tailstructs::*;
use super::viewports::*;
use super::*;

/// The early return's `je` is retargeted from the plain epilogue to the
/// unlocking exit, and nothing else about the instruction changes.
#[test]
fn the_audio_mix_early_return_goes_to_the_unlocking_exit() {
    for h in HOOKS {
        let Some(p) = h.audio_mix_unlock else {
            continue;
        };
        let next = p.rva as i64 + 6;
        let old = i32::from_le_bytes(p.bytes[2..].try_into().unwrap()) as i64;
        assert_eq!(p.bytes[..2], [0x0F, 0x84], "a je rel32");
        assert!(
            next + old > p.tail as i64,
            "the plain epilogue follows the unlocking exit"
        );
        let new = p.patched().expect("in reach");
        assert_eq!(new[..2], [0x0F, 0x84]);
        let rel = i32::from_le_bytes(new[2..].try_into().unwrap()) as i64;
        assert_eq!(next + rel, p.tail as i64);
    }
    let p = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.audio_mix_unlock)
        .expect("the build's entry");
    assert_eq!(p.patched(), Some([0x0F, 0x84, 0x32, 0x05, 0x00, 0x00]));
}

#[test]
fn spatial_audio_init_prologue_meets_detour_invariants() {
    for h in HOOKS {
        let Some(s) = h.spatial_audio_init else {
            continue;
        };
        assert!(
            (5..=19).contains(&s.init.entry.len()),
            "detour prologue length must be in 5..=19, got {}",
            s.init.entry.len()
        );
        assert!(
            s.init.rip_relative.is_empty(),
            "spatial_audio_init prologue must have no RIP-relative operands"
        );
        assert_ne!(s.force_stereo_rva, 0, "force_stereo_rva must be non-zero");
    }
    let s = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.spatial_audio_init)
        .expect("1.0.2.1 spatial_audio_init entry");
    assert_eq!(s.init.rva, 0x1E7_F580);
    assert_eq!(
        s.init.entry,
        &[
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53
        ]
    );
    assert_eq!(s.force_stereo_rva, 0x9AE_A534);
}

/// The turn limit is one `ja rel32` made nops of the same length: the way
/// of a slow turn, with nothing else in the function moved.
#[test]
fn the_turn_limit_is_a_ja_made_nops_of_its_length() {
    for h in HOOKS {
        let Some(l) = h.turn_limit else { continue };
        assert_eq!(l.old.len(), l.new.len());
        assert_eq!(l.old[..2], [0x0F, 0x87], "a ja rel32");
        assert!(l.new.iter().all(|&b| b == 0x90));
    }
    let l = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.turn_limit)
        .expect("1.0.2.1 turn_limit entry");
    assert_eq!(l.rva, 0x87_52D4);
    assert_eq!(l.old, [0x0F, 0x87, 0x26, 0x03, 0x00, 0x00]);
}

#[test]
fn retail_render_phases_include_decoded_labels_in_sorted_order() {
    let phases = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.render_phases.as_ref())
        .expect("build 1.0.2.1 render phases");
    assert!(phases.names.contains(&(36, "sky and environment prepass")));
    assert!(phases.names.contains(&(67, "g-buffer, opaque")));
    assert!(
        phases
            .names
            .contains(&(78, "g-buffer, ray-tracing structures"))
    );
    for pair in phases.names.windows(2) {
        assert!(
            pair[0].0 < pair[1].0,
            "phase IDs must stay strictly sorted and unique"
        );
    }
}
