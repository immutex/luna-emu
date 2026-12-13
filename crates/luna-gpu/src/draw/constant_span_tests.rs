use super::{State, constant_span};

#[test]
fn root_changes_and_list_reset_invalidate_cached_words() {
    let mut state = State::default();
    let a = [1, 2, 3, 4];
    let b = [1, 9, 3, 4];
    // Stand in only for the D3D12 call. Use the real signature cache,
    // invalidation operations and range selection on both bind points.
    state.bind_root_if_changed(false, 1, || {});
    state.bind_root_if_changed(true, 1, || {});
    assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
    assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
    assert_eq!(state.sent.update_constants(true, 0, &a), 0..4);
    state.bind_root_if_changed(false, 1, || panic!("same signature rebound"));
    assert_eq!(state.sent.update_constants(false, 0, &b), 1..2);
    assert_eq!(state.sent.update_constants(false, 0, &b), 0..0);

    // An isolated word write invalidates just its parameter.
    state.sent.forget(false, 0);
    assert_eq!(state.sent.update_constants(false, 0, &b), 0..4);
    assert_eq!(state.sent.update_constants(false, 1, &a), 0..0);

    // A graphics signature change leaves the compute arguments intact.
    state.bind_root_if_changed(false, 2, || {});
    assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
    assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
    assert_eq!(state.sent.update_constants(true, 0, &b), 1..2);
    state.host_compute_lost();
    state.bind_root_if_changed(true, 1, || {});
    assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
    assert_eq!(state.sent.update_constants(false, 0, &a), 0..0);

    // Reset and reuse the same list, signatures and values.
    state.reset(std::ptr::null());
    // Clear alone (no root rebind/`Sent::begin`) must invalidate both bind
    // points: kinds are zeroed, so no stale span survives the recycle.
    assert!(state.sent.had.iter().flatten().all(|h| h.kind == 0));
    assert_eq!(state.sent.update_constants(false, 0, &b), 0..4);
    assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
    state.bind_root_if_changed(false, 2, || {});
    state.bind_root_if_changed(true, 1, || {});
    assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
    assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
}

#[test]
fn root_invalidation_and_constant_span() {
    let a = [1, 2, 3, 4, 5, 6];
    let b = [1, 7, 3, 8, 5, 6];
    assert_eq!(constant_span(None, &a), 0..6);
    assert_eq!(constant_span(Some(&a[..3]), &a), 0..6);
    assert_eq!(constant_span(Some(&a), &a), 0..0);
    assert_eq!(constant_span(Some(&a), &b), 1..4);
}
#[test]
fn changing_constants_reconstruct_every_word() {
    let mut seed = 23u64;
    for len in 1..=64 {
        let mut old = vec![0; len];
        for i in 0..500 {
            let mut new = old.clone();
            for _ in 0..i % 9 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                new[(seed >> 32) as usize % len] = seed as u32;
            }
            let r = constant_span((i % 13 != 0).then_some(old.as_slice()), &new);
            if i % 13 == 0 {
                assert_eq!(r, 0..len);
            }
            old[r.clone()].copy_from_slice(&new[r]);
            assert_eq!(old, new);
        }
    }
}
