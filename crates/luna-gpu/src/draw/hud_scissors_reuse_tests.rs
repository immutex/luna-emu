use super::{RECT, map_hud_scissors_into};
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

#[test]
fn reuses_capacity_and_clears_previous_scissors() {
    let source = [RECT {
        left: 10,
        top: 20,
        right: 30,
        bottom: 40,
    }];
    let viewport = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 1920.0,
        Height: 1080.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let mut output = Vec::new();

    map_hud_scissors_into(&mut output, &source, viewport);
    let capacity = output.capacity();
    assert_eq!(output.len(), 1);
    assert_eq!(
        (
            output[0].left,
            output[0].top,
            output[0].right,
            output[0].bottom
        ),
        (5, 10, 15, 20)
    );

    map_hud_scissors_into(&mut output, &source, viewport);
    assert_eq!(output.capacity(), capacity);
    map_hud_scissors_into(&mut output, &[], viewport);
    assert!(output.is_empty());
    assert_eq!(output.capacity(), capacity);
}
