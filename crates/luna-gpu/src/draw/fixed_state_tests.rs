use super::*;

#[test]
fn f32_array_eq_is_bitwise_exact() {
    assert!(f32_array_eq(&[0.0, 1.0, -0.0, 2.5], &[0.0, 1.0, -0.0, 2.5]));
    assert!(!f32_array_eq(&[0.0, 1.0], &[-0.0, 1.0]));
    assert!(f32_array_eq(&[f32::NAN], &[f32::NAN]));
}

#[test]
fn viewports_eq_checks_length_and_all_fields() {
    let vp = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 3840.0,
        Height: 2160.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    assert!(viewports_eq(&[vp], &[vp]));
    assert!(!viewports_eq(&[vp], &[vp, vp]));
    let mut neg_zero = vp;
    neg_zero.TopLeftX = -0.0;
    assert!(!viewports_eq(&[vp], &[neg_zero]));
    let mut diff_depth = vp;
    diff_depth.MaxDepth = 0.5;
    assert!(!viewports_eq(&[vp], &[diff_depth]));
}

#[test]
fn empty_viewport_and_scissor_updates_are_never_suppressed() {
    let mut state = State::default();
    let vp = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 1920.0,
        Height: 1080.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let rect = RECT {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1080,
    };

    // Empty cache + empty update must always emit (not suppressed).
    assert!(state.cache_viewports(&[]));
    assert!(state.cache_viewports(&[]));
    assert!(state.cache_scissors(&[]));
    assert!(state.cache_scissors(&[]));

    // Non-empty update emits once, then deduplicates.
    assert!(state.cache_viewports(&[vp]));
    assert!(!state.cache_viewports(&[vp]));
    assert!(state.cache_scissors(&[rect]));
    assert!(!state.cache_scissors(&[rect]));

    // Bitwise difference (-0.0 vs +0.0) must emit.
    let mut neg_vp = vp;
    neg_vp.TopLeftX = -0.0;
    assert!(state.cache_viewports(&[neg_vp]));
    assert!(!state.cache_viewports(&[neg_vp]));

    // Explicit empty update after non-empty must emit, clear cache, and let next non-empty emit.
    assert!(state.cache_viewports(&[]));
    assert!(state.cache_viewports(&[]));
    assert!(state.cache_viewports(&[vp]));

    assert!(state.cache_scissors(&[]));
    assert!(state.cache_scissors(&[]));
    assert!(state.cache_scissors(&[rect]));
}

#[test]
fn pipeline_switch_and_clear_preserve_and_reset_cached_fixed_state() {
    let mut state = State::default();
    let vp = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 2560.0,
        Height: 1440.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let rect = RECT {
        left: 0,
        top: 0,
        right: 2560,
        bottom: 1440,
    };
    let blend = [1.0, 0.5, 0.25, 1.0];

    assert!(state.cache_topology(4));
    assert!(state.cache_viewports(&[vp]));
    assert!(state.cache_scissors(&[rect]));
    assert!(state.cache_blend_factor(Some(&blend)));
    assert!(state.cache_stencil_ref(0x7F));
    assert!(state.cache_depth_bounds(0.1, 0.9));

    // Pipeline switch keeps fixed-function cache intact for subsequent deduplication.
    state.set_pipeline(0xDEAD_BEEF as crate::object::This);
    assert!(!state.cache_topology(4));
    assert!(!state.cache_viewports(&[vp]));
    assert!(!state.cache_scissors(&[rect]));
    assert!(!state.cache_blend_factor(Some(&blend)));
    assert!(!state.cache_stencil_ref(0x7F));
    assert!(!state.cache_depth_bounds(0.1, 0.9));

    // State::clear() (on list reset) invalidates every fixed-function cache entry.
    state.clear();
    assert!(state.cache_topology(4));
    assert!(state.cache_viewports(&[vp]));
    assert!(state.cache_scissors(&[rect]));
    assert!(state.cache_blend_factor(Some(&blend)));
    assert!(state.cache_stencil_ref(0x7F));
    assert!(state.cache_depth_bounds(0.1, 0.9));
}
