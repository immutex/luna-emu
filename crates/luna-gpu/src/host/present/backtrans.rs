use super::*;

/// Computes the swap-chain back buffer's end-of-present transitions around
/// `overlay::record`: `(to_overlay, to_present)`, where `to_overlay` moves
/// `back` into `COPY_DEST` only when `overlay_shown` is true, and
/// `to_present` returns `back` to `PRESENT` from `COPY_DEST` (when the
/// overlay ran) or directly from `state` (otherwise).
pub(crate) fn present_back_end_transitions(
    state: D3D12_RESOURCE_STATES,
    overlay_shown: bool,
) -> (
    Option<(D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>,
    Option<(D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>,
) {
    if overlay_shown {
        let to_overlay = (state != D3D12_RESOURCE_STATE_COPY_DEST)
            .then_some((state, D3D12_RESOURCE_STATE_COPY_DEST));
        // `overlay::record` expects `back` in `COPY_DEST` and leaves it there.
        let to_present = Some((D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT));
        (to_overlay, to_present)
    } else {
        let to_present = (state != D3D12_RESOURCE_STATE_PRESENT)
            .then_some((state, D3D12_RESOURCE_STATE_PRESENT));
        (None, to_present)
    }
}
