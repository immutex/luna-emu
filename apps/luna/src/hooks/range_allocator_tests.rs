use super::uipool::RETAIL_BUILD;

fn range_allocator() -> luna_game::hooks::RangeAllocator {
    luna_game::hooks::hooks(RETAIL_BUILD)
        .and_then(|h| h.range_allocator)
        .expect("the build's entry")
}

/// The free-node patch changes one byte of the check, `je` to `jbe`: same
/// length, same target, so the free set only ever narrows (issue #395).
#[test]
fn the_free_node_check_rejects_the_negative_index() {
    let p = range_allocator().is_free_node_head;
    assert_eq!(p.old.len(), p.new.len());
    assert_eq!(p.old[7], 0x74, "je short");
    assert_eq!(p.new[7], 0x76, "jbe short");
    assert_eq!(&p.old[..7], &p.new[..7], "the compare is as it was");
    assert_eq!(p.old[8], p.new[8], "the same target");
    assert_eq!(
        p.old
            .iter()
            .zip(p.new)
            .filter(|(old, new)| old != new)
            .count(),
        1
    );
}

/// The slot ensure's prologue is whole instructions that fit a detour's
/// displacement (5 to 19 bytes) and hold no RIP-relative operand, so the
/// detour can move it to its copy (`luna_loader::detour`).
#[test]
fn the_slot_ensure_prologue_fits_a_detour() {
    let f = range_allocator().slot_ensure;
    assert_eq!(f.entry.len(), 15);
    assert!((5..=19).contains(&f.entry.len()));
    assert!(f.rip_relative.is_empty());
}

/// The allocator's globals sit where the init reads and writes them: the
/// capacity's dword, then the watermark and the two heads as u16s. The
/// globals sit two bytes apart (`+0x14`/`+0x16` from the capacity's
/// RVA); their VALUES are `capacity-2`/`capacity-1`, adjacent, which is
/// what `jbe` relies on.
#[test]
fn the_allocator_geometry_is_the_one_the_init_sets() {
    let r = range_allocator();
    assert_eq!(r.watermark, r.capacity + 0x12);
    assert_eq!(r.head_a, r.capacity + 0x14);
    assert_eq!(r.head_b, r.capacity + 0x16);
    assert_eq!(r.head_b - r.head_a, 2);
}
