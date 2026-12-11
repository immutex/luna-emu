use super::*;

#[test]
fn clamp_discard_region_validates_rects_and_subresources() {
    let r = Rect {
        left: 0,
        top: 0,
        right: 4,
        bottom: 4,
    };
    let empty = DiscardRegion {
        num_rects: 1,
        rects: std::ptr::null(),
        first_subresource: 0,
        num_subresources: 1,
    };
    assert!(clamp_discard_region(&empty, 4).is_none());

    let dangling = DiscardRegion {
        num_rects: 0,
        rects: &r,
        first_subresource: 0,
        num_subresources: 1,
    };
    assert!(clamp_discard_region(&dangling, 4).is_none());

    let oob = DiscardRegion {
        num_rects: 0,
        rects: std::ptr::null(),
        first_subresource: 4,
        num_subresources: 1,
    };
    assert!(clamp_discard_region(&oob, 4).is_none());

    let zero_subs = DiscardRegion {
        num_rects: 0,
        rects: std::ptr::null(),
        first_subresource: 0,
        num_subresources: 0,
    };
    assert!(clamp_discard_region(&zero_subs, 4).is_none());

    let valid = DiscardRegion {
        num_rects: 1,
        rects: &r,
        first_subresource: 2,
        num_subresources: 10,
    };
    let (clamped, has_rects) = clamp_discard_region(&valid, 4).unwrap();
    assert!(has_rects);
    assert_eq!(clamped.FirstSubresource, 2);
    assert_eq!(clamped.NumSubresources, 2);
    assert_eq!(
        discard_subresource_ranges(0, 4, 4),
        vec![[u32::MAX, 0, 0, 0, 0, 0]]
    );
    assert_eq!(
        discard_subresource_ranges(1, 2, 4),
        vec![[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]]
    );
}

#[test]
fn discard_multi_plane_depth_stencil_accounts_for_planes_and_clamping() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    };
    // Multi-plane depth/stencil format (e.g. D24S8): 3 mips x 2 slices x 2 planes = 12 subresources.
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 2,
        MipLevels: 3,
        ..Default::default()
    };
    let shape = crate::resource::texture_shape_with_planes(&desc, 2);
    assert_eq!(shape, [3, 2, 2]);
    let total = crate::resource::subresource_total(shape).unwrap();
    assert_eq!(total, 12);

    // Region targeting stencil plane (plane 1 -> subresources 6..12, starting at mip 1 slice 0 plane 1 = 7).
    let stencil_region = DiscardRegion {
        num_rects: 0,
        rects: std::ptr::null(),
        first_subresource: 7,
        num_subresources: 5,
    };
    let (clamped_stencil, has_rects) = clamp_discard_region(&stencil_region, total).unwrap();
    assert!(!has_rects);
    assert_eq!(clamped_stencil.FirstSubresource, 7);
    assert_eq!(clamped_stencil.NumSubresources, 5);

    // Out-of-range clamping across mips/slices/planes boundaries.
    let oob_plane = DiscardRegion {
        num_rects: 0,
        rects: std::ptr::null(),
        first_subresource: 12,
        num_subresources: 1,
    };
    assert!(clamp_discard_region(&oob_plane, total).is_none());

    let clamp_across_planes = DiscardRegion {
        num_rects: 0,
        rects: std::ptr::null(),
        first_subresource: 9,
        num_subresources: 100,
    };
    let (clamped_tail, _) = clamp_discard_region(&clamp_across_planes, total).unwrap();
    assert_eq!(clamped_tail.FirstSubresource, 9);
    assert_eq!(clamped_tail.NumSubresources, 3);

    // Full-resource discard & mixed plane layouts. Without rects a
    // writable-layout resource is discarded by barrier (from UNDEFINED,
    // back to the same layout): no legacy DiscardResource in an
    // enhanced-barrier scope. With rects the Api step still discards.
    let mut layouts = crate::resource::Layouts::new(crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE);
    assert_eq!(
        plan_discard(&layouts, 0, total, total, true, false),
        vec![DiscardStep::Barriers(vec![(
            [u32::MAX, 0, 0, 0, 0, 0],
            crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE
        )])]
    );
    assert_eq!(
        plan_discard(&layouts, 0, total, total, true, true),
        vec![DiscardStep::Api {
            first: 0,
            count: 12,
            whole: true
        }]
    );

    // Plane 1 (stencil, 6..12) moved to common while plane 0 (depth, 0..6) stays DEPTH_STENCIL_WRITE.
    layouts.apply(shape, [0, 3, 0, 2, 1, 1], crate::barriers::LAYOUT_COMMON);
    assert_eq!(
        plan_discard(&layouts, 6, 6, total, false, false),
        vec![DiscardStep::Barriers(
            (6..12)
                .map(|s| ([s, 0, 0, 0, 0, 0], crate::barriers::LAYOUT_COMMON))
                .collect()
        )]
    );
    assert_eq!(
        plan_discard(&layouts, 0, total, total, true, false),
        vec![DiscardStep::Barriers(
            (0..12)
                .map(|s| {
                    (
                        [s, 0, 0, 0, 0, 0],
                        if s < 6 {
                            crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE
                        } else {
                            crate::barriers::LAYOUT_COMMON
                        },
                    )
                })
                .collect()
        )]
    );
}

#[test]
fn clear_uav_resolves_placed_2d_and_3d_texture_uavs_with_tracking() {
    let addr2d = 0x0000_6B00_1000_0000u64;
    let mut res2d = [0u32; 14];
    res2d[0] = 3; // TEXTURE2D
    res2d[4] = 32;
    res2d[6] = 32;
    res2d[7] = (1 << 16) | 1;
    res2d[8] = 28; // R8G8B8A8_UNORM
    res2d[9] = 1;
    let mut desc2d = [0u32; 16];
    desc2d[0] = 28;
    desc2d[1] = 4; // D3D12_UAV_DIMENSION_TEXTURE2D
    desc2d[10] = addr2d as u32;
    desc2d[11] = (addr2d >> 32) as u32;
    let placed2d = crate::descriptor::View::Placed(true, res2d, desc2d);

    // Null pResource resolves via placed_texture and tracks the resolved resource.
    let (resolved2d, track2d) = resolve_clear_uav_from(
        Some(placed2d.clone()),
        std::ptr::null(),
        |_| false,
        crate::descriptor::host::placed_texture,
    )
    .expect("placed 2D texture UAV must resolve");
    assert!(!track2d.is_null());
    assert!(crate::resource::is_resource(track2d));
    assert!(
        matches!(resolved2d, crate::descriptor::View::Unordered(r, 0, Some(_)) if r == track2d as usize)
    );

    // Placed 3D texture UAV with null pResource resolves and tracks the 3D resource.
    let addr3d = 0x0000_6B00_2000_0000u64;
    let mut res3d = [0u32; 14];
    res3d[0] = 4; // TEXTURE3D
    res3d[4] = 16;
    res3d[6] = 16;
    res3d[7] = (2 << 16) | 8;
    res3d[8] = 10; // R16G16B16A16_FLOAT
    res3d[9] = 1;
    let mut desc3d = [0u32; 16];
    desc3d[0] = 10;
    desc3d[1] = 8; // D3D12_UAV_DIMENSION_TEXTURE3D
    desc3d[2] = 0;
    desc3d[3] = 1;
    desc3d[4] = 4;
    desc3d[10] = addr3d as u32;
    desc3d[11] = (addr3d >> 32) as u32;
    let placed3d = crate::descriptor::View::Placed(true, res3d, desc3d);

    let (resolved3d, track3d) = resolve_clear_uav_from(
        Some(placed3d.clone()),
        std::ptr::null(),
        |_| false,
        crate::descriptor::host::placed_texture,
    )
    .expect("placed 3D texture UAV must resolve");
    assert!(!track3d.is_null());
    assert!(crate::resource::is_resource(track3d));
    assert!(
        matches!(resolved3d, crate::descriptor::View::Unordered(r, 0, Some(_)) if r == track3d as usize)
    );

    // Explicit UAV-capable pResource is preferred directly for clear + tracking.
    let explicit = 0xABCD_0000usize as This;
    let (resolved_explicit, track_explicit) = resolve_clear_uav_from(
        Some(placed3d),
        explicit,
        |r| r == explicit,
        |_| panic!("should not allocate placed texture when explicit UAV resource is valid"),
    )
    .expect("explicit UAV resource must resolve directly");
    assert_eq!(track_explicit, explicit);
    assert!(
        matches!(resolved_explicit, crate::descriptor::View::Unordered(r, 0, Some(_)) if r == explicit as usize)
    );

    // Placed buffer UAV keeps View::Placed(true, ..) for buffer_copy tracking.
    let mut buf_res = [0u32; 14];
    buf_res[0] = 1;
    let placed_buf = crate::descriptor::View::Placed(true, buf_res, desc2d);
    let (resolved_buf, track_buf) = resolve_clear_uav_from(
        Some(placed_buf.clone()),
        std::ptr::null(),
        |_| false,
        |_| panic!("buffer UAV must not hit placed_texture"),
    )
    .expect("placed buffer UAV resolves");
    assert!(track_buf.is_null());
    assert_eq!(resolved_buf, placed_buf);
}

#[test]
fn list_vtable_maps_clear_uav_and_discard_below_newer_shift() {
    assert_eq!(newer_slot(53), 53);
    assert_eq!(newer_slot(54), 54);
    assert_eq!(newer_slot(55), 55);
    assert_eq!(newer_slot(59), 61);
    assert_eq!(LIST_FUNCTIONS.0[53], clear_uav_uint as *const ());
    assert_eq!(LIST_FUNCTIONS.0[54], clear_uav_float as *const ());
    assert_eq!(LIST_FUNCTIONS.0[55], discard_resource as *const ());
    assert_eq!(NEWER_LIST_FUNCTIONS.0[53], clear_uav_uint as *const ());
    assert_eq!(NEWER_LIST_FUNCTIONS.0[54], clear_uav_float as *const ());
    assert_eq!(NEWER_LIST_FUNCTIONS.0[55], discard_resource as *const ());
}
