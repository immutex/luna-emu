use super::uipool::{
    SETTINGS_CAVE, settings_cave_bytes, ui_pool_bytes_for, ui_pool_bytes_for_layout,
};

#[test]
fn settings_copy_reads_the_shared_hud_size() {
    let base = 0x1_4000_0000usize;
    let stage = base + 0x0800_0000;
    let cave = settings_cave_bytes(base, (3440, 1440), (5160, 2160), Some(stage)).unwrap();
    let load = cave
        .windows(3)
        .position(|bytes| bytes == [0x48, 0x8b, 0x05])
        .unwrap();
    let displacement = i32::from_le_bytes(cave[load + 3..load + 7].try_into().unwrap());
    let next = base + SETTINGS_CAVE as usize + load + 7;
    assert_eq!(next.checked_add_signed(displacement as isize), Some(stage));
}

#[test]
fn ui_pool_matches_known_console_and_1440p_sizes() {
    assert_eq!(ui_pool_bytes_for(1920, 1080), 0x0520_0000); // 82 MiB (exact Series S stock)
    assert_eq!(ui_pool_bytes_for(2560, 1440), 0x05E0_0000); // 94 MiB (exact Darner 1440p)
    assert_eq!(ui_pool_bytes_for(3840, 2160), 0x0800_0000); // 128 MiB (exact Darner 4K S)
    assert_eq!(ui_pool_bytes_for(1664, 936), 0x04E0_0000); // 78 MiB
    assert_eq!(ui_pool_bytes_for(1280, 720), 0x0480_0000); // 72 MiB
    assert_eq!(
        ui_pool_bytes_for_layout((5160, 2160), (3440, 1440)),
        128 << 20
    );
    assert_eq!(
        ui_pool_bytes_for_layout((3840, 2160), (3440, 1440)),
        106 << 20
    );
    assert_eq!(
        ui_pool_bytes_for_layout((7680, 2160), (5120, 1440)),
        188 << 20
    );
    assert_eq!(
        ui_pool_bytes_for_layout((3840, 2160), (5120, 1440)),
        124 << 20
    );
}
