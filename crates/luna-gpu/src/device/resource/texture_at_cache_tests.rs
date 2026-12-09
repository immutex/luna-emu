use super::*;

#[test]
fn texture_at_cache_defaults_off_and_honors_enable_values() {
    assert!(!parse_texture_at_cache(None));
    assert!(!parse_texture_at_cache(Some("")));
    assert!(!parse_texture_at_cache(Some("0")));
    assert!(!parse_texture_at_cache(Some("off")));
    assert!(!parse_texture_at_cache(Some("FALSE")));
    assert!(!parse_texture_at_cache(Some(" no ")));
    assert!(!parse_texture_at_cache(Some("invalid")));

    assert!(parse_texture_at_cache(Some("1")));
    assert!(parse_texture_at_cache(Some("on")));
    assert!(parse_texture_at_cache(Some("TRUE")));
    assert!(parse_texture_at_cache(Some(" yes ")));
}

#[test]
fn texture_at_tls_cache_hits_canonical_key_skips_none_and_bounds_size() {
    let mut cache = TextureAtCache::new(2);
    let mut raw_a = [0u32; 14];
    raw_a[0] = 3;
    raw_a[1] = 0xDEAD_BEEF; // filler word stripped by placed_desc_key
    raw_a[13] = 0xCAFE_BABE; // filler word stripped by placed_desc_key
    let mut raw_a_other_filler = raw_a;
    raw_a_other_filler[1] = 0x1111_2222;
    raw_a_other_filler[13] = 0x3333_4444;
    let key_a = placed_desc_key(&raw_a);
    assert_eq!(key_a, placed_desc_key(&raw_a_other_filler));

    let mut key_b = key_a;
    key_b[2] = 1024;
    let mut key_c = key_a;
    key_c[2] = 2048;

    let mut misses = 0u32;
    assert_eq!(
        cache.get_or_insert_with(0x1000, key_a, |_, _| {
            misses += 1;
            Some(0xA001)
        }),
        Some(0xA001)
    );
    assert_eq!(misses, 1);

    // Same canonical key hits without calling lookup.
    assert_eq!(
        cache.get_or_insert_with(0x1000, placed_desc_key(&raw_a_other_filler), |_, _| {
            misses += 1;
            Some(0xBAD0)
        }),
        Some(0xA001)
    );
    assert_eq!(misses, 1);

    // None is never cached.
    assert_eq!(
        cache.get_or_insert_with(0x2000, key_a, |_, _| {
            misses += 1;
            None
        }),
        None
    );
    assert_eq!(
        cache.get_or_insert_with(0x2000, key_a, |_, _| {
            misses += 1;
            None
        }),
        None
    );
    assert_eq!(misses, 3);

    // Second distinct entry fills up to max=2; third triggers bounded clear.
    assert_eq!(
        cache.get_or_insert_with(0x1000, key_b, |_, _| {
            misses += 1;
            Some(0xB002)
        }),
        Some(0xB002)
    );
    assert_eq!(cache.entries.len(), 2);
    assert_eq!(
        cache.get_or_insert_with(0x1000, key_c, |_, _| {
            misses += 1;
            Some(0xC003)
        }),
        Some(0xC003)
    );
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(misses, 5);
}

#[test]
fn texture_shape_and_subresource_total_include_planes_and_check_overflow() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    };
    let mut d2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 3,
        MipLevels: 4,
        ..Default::default()
    };
    assert_eq!(texture_shape_with_planes(&d2d, 2), [4, 3, 2]);
    assert_eq!(subresource_total([4, 3, 2]), Some(24));

    d2d.MipLevels = 0;
    d2d.DepthOrArraySize = 0;
    assert_eq!(texture_shape_with_planes(&d2d, 0), [1, 1, 1]);

    let d3d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        Width: 16,
        Height: 16,
        DepthOrArraySize: 8,
        MipLevels: 5,
        ..Default::default()
    };
    assert_eq!(texture_shape_with_planes(&d3d, 1), [5, 1, 1]);
    assert_eq!(subresource_total([u32::MAX, 2, 1]), None);
    assert_eq!(subresource_total([1 << 16, 1 << 16, 2]), None);
}

#[test]
fn layouts_track_multi_plane_subresource_ranges_uniform_and_mixed() {
    let shape = [2, 2, 2]; // 8 subresources: plane 0 = 0..4, plane 1 = 4..8
    let mut layouts = Layouts::new(crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE);
    assert_eq!(
        layouts.uniform_in(0, 8),
        Some(crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE)
    );
    assert_eq!(
        layouts.uniform_in(4, 4),
        Some(crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE)
    );

    // Transition plane 1 (stencil) to common layout.
    layouts.apply(shape, [0, 2, 0, 2, 1, 1], crate::barriers::LAYOUT_COMMON);
    assert_eq!(layouts.uniform_in(0, 8), None);
    assert_eq!(
        layouts.uniform_in(0, 4),
        Some(crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE)
    );
    assert_eq!(
        layouts.uniform_in(4, 4),
        Some(crate::barriers::LAYOUT_COMMON)
    );
    assert_eq!(layouts.layout_of(6), Some(crate::barriers::LAYOUT_COMMON));
    assert_eq!(layouts.layout_of(8), None);

    // Transition plane 0 to common as well -> collapses back to uniform.
    layouts.apply(shape, [0, 2, 0, 2, 0, 1], crate::barriers::LAYOUT_COMMON);
    assert_eq!(
        layouts.uniform_in(0, 8),
        Some(crate::barriers::LAYOUT_COMMON)
    );
    assert!(layouts.each.is_empty());
}

#[test]
fn uav_texture_matching_and_placed_fallback_preserve_uav_flag() {
    let base = ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28, // R8G8B8A8_UNORM
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0x4, // ALLOW_UNORDERED_ACCESS
    };
    let mut view_no_flag = base;
    view_no_flag.flags = 0;
    assert!(same_uav_texture(&base, &view_no_flag));

    let mut rt_only = base;
    rt_only.flags = 0x1; // ALLOW_RENDER_TARGET without UAV
    assert!(!same_uav_texture(&rt_only, &view_no_flag));

    let mut mismatched_typed = base;
    mismatched_typed.format = 30; // R8G8B8A8_UINT vs R8G8B8A8_UNORM
    assert!(!same_uav_texture(&base, &mismatched_typed));

    let mut typeless = base;
    typeless.format = 27; // R8G8B8A8_TYPELESS
    assert!(same_uav_texture(&typeless, &mismatched_typed));

    let addr = 0x0000_6C00_1000_0000u64;
    let mut raw = [0u32; 14];
    raw[0] = 3;
    raw[4] = 64;
    raw[6] = 64;
    raw[7] = (1 << 16) | 1;
    raw[8] = 28;
    let tex = uav_texture_at(addr, &raw).expect("placed UAV texture created");
    assert!(made_for_views(tex));
    assert_ne!(resource(tex).desc.flags & 0x4, 0);
    assert_eq!(object_at(addr), None);
}
