use super::*;

fn post_frame_back_state(whole: bool, drawn: bool, capture: bool) -> D3D12_RESOURCE_STATES {
    let mut state = D3D12_RESOURCE_STATE_PRESENT;
    if whole {
        state = D3D12_RESOURCE_STATE_COPY_DEST;
    }
    if drawn {
        state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    }
    if capture && drawn {
        state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    }
    state
}

#[test]
fn skips_copy_dest_bounce_when_overlay_is_hidden() {
    for whole in [false, true] {
        for drawn in [false, true] {
            for capture in [false, true] {
                let state = post_frame_back_state(whole, drawn, capture);

                let hidden = present_back_end_transitions(state, false);
                assert_eq!(
                    hidden.0, None,
                    "whole={whole} drawn={drawn} capture={capture}"
                );
                match (whole, drawn, capture) {
                    (_, true, true) => {
                        assert_eq!(
                            hidden.1,
                            Some((
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                                D3D12_RESOURCE_STATE_PRESENT
                            ))
                        );
                    }
                    (_, true, false) => {
                        assert_eq!(
                            hidden.1,
                            Some((
                                D3D12_RESOURCE_STATE_RENDER_TARGET,
                                D3D12_RESOURCE_STATE_PRESENT
                            ))
                        );
                    }
                    (true, false, _) => {
                        assert_eq!(
                            hidden.1,
                            Some((D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT))
                        );
                    }
                    (false, false, _) => {
                        assert_eq!(hidden.1, None);
                    }
                }

                let shown = present_back_end_transitions(state, true);
                match (whole, drawn, capture) {
                    (true, false, _) => assert_eq!(shown.0, None),
                    _ => assert_eq!(shown.0, Some((state, D3D12_RESOURCE_STATE_COPY_DEST))),
                }
                assert_eq!(
                    shown.1,
                    Some((D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT))
                );
            }
        }
    }
}

#[test]
fn present_touch_orders_compute_writes_to_presented_textures() {
    let mut present = Touch {
        from: 4,
        ..Touch::default()
    };
    present.textures.insert(
        0x1000,
        TexUse {
            write: false,
            bracket: true,
        },
    );
    present.textures.insert(
        0x2000,
        TexUse {
            write: false,
            bracket: true,
        },
    );

    let mut compute_writes_shown = Touch::default();
    compute_writes_shown.textures.insert(
        0x1000,
        TexUse {
            write: true,
            bracket: false,
        },
    );
    let shared = meet(&present, &compute_writes_shown);
    assert!(shared.order);
    assert!(shared.textures);

    let mut compute_writes_other = Touch::default();
    compute_writes_other.textures.insert(
        0x3000,
        TexUse {
            write: true,
            bracket: false,
        },
    );
    let disjoint = meet(&present, &compute_writes_other);
    assert!(!disjoint.order);
    assert!(!disjoint.textures);
}
