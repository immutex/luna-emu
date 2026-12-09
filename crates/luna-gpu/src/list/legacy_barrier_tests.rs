use super::{Barrier, LegacyBarrierHost, This, resolve_legacy_barrier};
use std::sync::Arc;

#[test]
fn uav_barrier_on_depth_twin_retains_twin_and_rewrites_pointer() {
    let twin = Arc::new(10u32);
    let title_depth = 0x1000usize as This;
    let host_twin_ptr = 0x2000usize as This;
    let b = Barrier {
        kind: 2,
        flags: 0,
        first: title_depth,
        second: 0,
        last: 0,
    };

    let mut held_twins: Vec<Arc<u32>> = Vec::new();
    let mut held_owned: Vec<Arc<u32>> = Vec::new();
    let out = resolve_legacy_barrier(
        &b,
        |r, prefer_twin| {
            assert_eq!(r, title_depth);
            assert!(prefer_twin);
            Some(LegacyBarrierHost::Twin(host_twin_ptr, Arc::clone(&twin)))
        },
        |t| held_twins.push(t),
        |o| held_owned.push(o),
    )
    .expect("resolved UAV barrier");

    assert_eq!(out.first, host_twin_ptr);
    assert_eq!(held_twins.len(), 1);
    assert!(held_owned.is_empty());

    let weak = Arc::downgrade(&twin);
    drop(twin);
    assert!(
        weak.upgrade().is_some(),
        "twin must remain alive while list holds it"
    );
    held_twins.clear();
    assert!(weak.upgrade().is_none(), "twin must drop once list clears");
}

#[test]
fn uav_and_aliasing_barriers_on_owned_textures_retain_owners() {
    let owned_a = Arc::new(1u32);
    let owned_b = Arc::new(2u32);
    let title_a = 0x1000usize as This;
    let title_b = 0x2000usize as This;
    let host_a = 0xA000usize as This;
    let host_b = 0xB000usize as This;

    let alias = Barrier {
        kind: 1,
        flags: 0,
        first: title_a,
        second: title_b as u64,
        last: 0,
    };
    let mut held_twins: Vec<Arc<u32>> = Vec::new();
    let mut held_owned: Vec<Arc<u32>> = Vec::new();
    let out_alias = resolve_legacy_barrier(
        &alias,
        |r, prefer_twin| {
            assert!(!prefer_twin);
            if r == title_a {
                Some(LegacyBarrierHost::Owned(host_a, Arc::clone(&owned_a)))
            } else {
                Some(LegacyBarrierHost::Owned(host_b, Arc::clone(&owned_b)))
            }
        },
        |t| held_twins.push(t),
        |o| held_owned.push(o),
    )
    .expect("resolved aliasing barrier");

    assert_eq!(out_alias.first, host_a);
    assert_eq!(out_alias.second, host_b as u64);
    assert!(held_twins.is_empty());
    assert_eq!(held_owned.len(), 2);

    let uav = Barrier {
        kind: 2,
        flags: 0,
        first: title_a,
        second: 0,
        last: 0,
    };
    let out_uav = resolve_legacy_barrier(
        &uav,
        |r, prefer_twin| {
            assert_eq!(r, title_a);
            assert!(prefer_twin);
            Some(LegacyBarrierHost::Owned(host_a, Arc::clone(&owned_a)))
        },
        |t| held_twins.push(t),
        |o| held_owned.push(o),
    )
    .expect("resolved owned UAV barrier");

    assert_eq!(out_uav.first, host_a);
    assert_eq!(Arc::strong_count(&owned_a), 3);
    assert_eq!(Arc::strong_count(&owned_b), 2);
}

#[test]
fn aliasing_barrier_rejecting_second_resource_retains_nothing() {
    let owned_a = Arc::new(1u32);
    let title_a = 0x1000usize as This;
    let title_b = 0x2000usize as This;
    let host_a = 0xA000usize as This;
    let alias = Barrier {
        kind: 1,
        flags: 0,
        first: title_a,
        second: title_b as u64,
        last: 0,
    };

    let mut held_twins: Vec<Arc<u32>> = Vec::new();
    let mut held_owned: Vec<Arc<u32>> = Vec::new();
    let out = resolve_legacy_barrier(
        &alias,
        |r, _| {
            if r == title_a {
                Some(LegacyBarrierHost::Owned(host_a, Arc::clone(&owned_a)))
            } else {
                None
            }
        },
        |t| held_twins.push(t),
        |o| held_owned.push(o),
    );

    assert!(out.is_none());
    assert!(held_twins.is_empty());
    assert!(held_owned.is_empty());
    assert_eq!(Arc::strong_count(&owned_a), 1);
}

#[test]
fn null_and_title_managed_barriers_retain_nothing() {
    let null_uav = Barrier {
        kind: 2,
        flags: 0,
        first: std::ptr::null(),
        second: 0,
        last: 0,
    };
    let mut held_twins: Vec<Arc<u32>> = Vec::new();
    let mut held_owned: Vec<Arc<u32>> = Vec::new();
    let out_null = resolve_legacy_barrier(
        &null_uav,
        |_, _| -> Option<LegacyBarrierHost<Arc<u32>, Arc<u32>>> {
            panic!("null barrier should not resolve")
        },
        |t| held_twins.push(t),
        |o| held_owned.push(o),
    )
    .expect("null UAV barrier");
    assert!(out_null.first.is_null());

    let title_uav = Barrier {
        kind: 2,
        flags: 0,
        first: 0x3000usize as This,
        second: 0,
        last: 0,
    };
    let out_title = resolve_legacy_barrier(
        &title_uav,
        |_, _| Some(LegacyBarrierHost::<Arc<u32>, Arc<u32>>::Null),
        |t| held_twins.push(t),
        |o| held_owned.push(o),
    )
    .expect("title-managed UAV barrier");
    assert!(out_title.first.is_null());
    assert!(held_twins.is_empty());
    assert!(held_owned.is_empty());
}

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
        assert_eq!(super::record_priority_mode(v), mode, "{v:?}");
    }
}
