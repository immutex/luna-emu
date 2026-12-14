use super::*;

#[test]
fn window_visibility_orders_its_writes_for_later_consumers() {
    let order = Wait::after_compute("a1f6cdf8874960a9").unwrap().global();
    assert!(order.global_takes() && order.orders_indirect());
    assert_eq!(order.sync, [SYNC_COMPUTE_SHADING, SYNC_ALL]);
    assert_eq!(order.access, [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]);
    assert!(Wait::after_compute("577248728544d74b").is_none());
}

#[test]
fn sync_none_is_kept_only_with_no_access() {
    let cases = [
        (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
        (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
        (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
        (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
    ];
    for (layout, access, depth_unordered) in cases {
        let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
        assert_ne!(actual_access, ACCESS_NO_ACCESS);
        assert_eq!(sync, SYNC_ALL);
    }

    assert_eq!(
        side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
        (LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE),
    );
    assert_eq!(
        side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
        (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
    );
}

#[test]
fn sync_all_is_never_combined_with_other_scopes() {
    let (_, _, sync) = side(
        LAYOUT_SHADER_RESOURCE,
        ACCESS_SHADER_RESOURCE,
        SYNC_ALL | SYNC_COPY,
        false,
    );
    assert_eq!(sync, SYNC_ALL);
}

#[test]
fn after_side_widens_sync_none_for_non_undefined_layouts() {
    let cases = [
        (
            LAYOUT_DEPTH_STENCIL_WRITE,
            false,
            LAYOUT_DEPTH_STENCIL_WRITE,
        ),
        (LAYOUT_DEPTH_STENCIL_READ, false, LAYOUT_DEPTH_STENCIL_READ),
        (LAYOUT_COMMON, false, LAYOUT_COMMON),
        (LAYOUT_SHADER_RESOURCE, false, LAYOUT_SHADER_RESOURCE),
        (LAYOUT_UNORDERED_ACCESS, true, LAYOUT_COMMON),
        (LAYOUT_RENDER_TARGET, false, LAYOUT_RENDER_TARGET),
    ];
    for (layout, depth_unordered, expected_layout) in cases {
        assert_eq!(
            after_side(layout, ACCESS_NO_ACCESS, SYNC_NONE, depth_unordered),
            (expected_layout, ACCESS_COMMON, SYNC_ALL),
            "non-UNDEFINED after-side must widen SYNC_NONE to avoid ID 1417",
        );
    }

    assert_eq!(
        after_side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
        (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
    );

    assert_eq!(
        after_side(
            LAYOUT_DEPTH_STENCIL_WRITE,
            ACCESS_DEPTH_STENCIL_WRITE,
            SYNC_DEPTH_STENCIL,
            false,
        ),
        (
            LAYOUT_DEPTH_STENCIL_WRITE,
            ACCESS_DEPTH_STENCIL_WRITE,
            SYNC_DEPTH_STENCIL
        ),
    );
}

#[test]
fn shader_resource_layout_preserves_dcc_and_holds_gates_copy_brackets() {
    const SYNC_PIXEL_SHADING: u32 = 0x10;
    // Preserves LAYOUT_SHADER_RESOURCE with exact ACCESS_SHADER_RESOURCE
    // and original sync (no blanket GENERIC_READ / COPY_SOURCE / SYNC_COPY).
    assert_eq!(
        side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_PIXEL_SHADING,
            false
        ),
        (
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_PIXEL_SHADING
        ),
    );
    assert_eq!(
        side(
            LAYOUT_GENERIC_READ,
            ACCESS_SHADER_RESOURCE,
            SYNC_COMPUTE_SHADING,
            false
        ),
        (
            LAYOUT_GENERIC_READ,
            ACCESS_SHADER_RESOURCE,
            SYNC_COMPUTE_SHADING
        ),
    );
    assert_eq!(
        side(
            LAYOUT_DIRECT_GENERIC_READ,
            ACCESS_SHADER_RESOURCE,
            SYNC_COMPUTE_SHADING,
            false
        ),
        (
            LAYOUT_DIRECT_GENERIC_READ,
            ACCESS_SHADER_RESOURCE,
            SYNC_COMPUTE_SHADING
        ),
    );
    // Depth-unordered twin path still maps UNORDERED_ACCESS -> COMMON + COPY.
    assert_eq!(
        side(
            LAYOUT_UNORDERED_ACCESS,
            ACCESS_UNORDERED_ACCESS,
            SYNC_COMPUTE_SHADING,
            true
        ),
        (
            LAYOUT_COMMON,
            ACCESS_COMMON,
            SYNC_COMPUTE_SHADING | SYNC_COPY
        ),
    );
    // `holds()` requires bracketing SHADER_RESOURCE -> COPY_SOURCE, and skips
    // bracketing when already in GENERIC_READ / DIRECT_GENERIC_READ / COMMON / COPY_SOURCE.
    assert!(!holds(LAYOUT_SHADER_RESOURCE, ACCESS_COPY_SOURCE));
    assert!(holds(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE));
    assert!(holds(LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE));
    assert!(holds(LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE));
    assert!(holds(LAYOUT_COMMON, ACCESS_COPY_SOURCE));
    assert!(holds(LAYOUT_COPY_SOURCE, ACCESS_COPY_SOURCE));

    // `is_read_layout()` accepts read/common layouts and rejects write layouts.
    for l in [
        LAYOUT_COMMON,
        LAYOUT_GENERIC_READ,
        LAYOUT_DEPTH_STENCIL_READ,
        LAYOUT_SHADER_RESOURCE,
        LAYOUT_COPY_SOURCE,
        LAYOUT_DIRECT_GENERIC_READ,
        21,
        22,
    ] {
        assert!(is_read_layout(l), "expected layout {l} to be a read layout");
    }
    for l in [
        LAYOUT_UNDEFINED,
        LAYOUT_RENDER_TARGET,
        LAYOUT_UNORDERED_ACCESS,
        LAYOUT_DEPTH_STENCIL_WRITE,
        LAYOUT_COPY_DEST,
        LAYOUT_RESOLVE_DEST,
        20,
        23,
    ] {
        assert!(
            !is_read_layout(l),
            "expected layout {l} not to be a read layout"
        );
    }
}

#[test]
fn warp_accepts_shader_resource_copy_bracket_round_trip() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
    };

    // SAFETY: plain WARP D3D12 device/list setup for barrier validation.
    let setup = unsafe {
        (|| -> windows::core::Result<(
            ID3D12Device10,
            ID3D12CommandAllocator,
            ID3D12GraphicsCommandList7,
        )> {
            let adapter: IDXGIAdapter =
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                    .EnumWarpAdapter()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
            let device = device.expect("device").cast::<ID3D12Device10>()?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList7 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            Ok((device, alloc, list))
        })()
    };
    let (device, _alloc, list7) = match setup {
        Ok(s) => s,
        Err(e) => {
            assert!(
                std::env::var_os("CI").is_none(),
                "WARP ID3D12Device10/List7 unavailable in CI: {e}"
            );
            eprintln!("WARP ID3D12Device10/List7 unavailable ({e}): skipped");
            return;
        }
    };

    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let tex_desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut tex: Option<ID3D12Resource> = None;
    // SAFETY: valid D3D12 enhanced-barrier texture creation on live WARP device.
    unsafe {
        device
            .CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                None,
                None,
                None,
                &mut tex,
            )
            .expect("create enhanced-barrier shader-resource texture");
    }
    let tex = tex.expect("texture");

    // Bracket SHADER_RESOURCE -> COPY_SOURCE -> SHADER_RESOURCE.
    let [to, back] = around(&tex, WHOLE, LAYOUT_SHADER_RESOURCE, ACCESS_COPY_SOURCE);
    assert_eq!(to.layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE]);
    assert_eq!(to.access, [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE]);
    assert_eq!(to.sync, [SYNC_ALL_SHADING, SYNC_COPY]);
    assert_eq!(back.layout, [LAYOUT_COPY_SOURCE, LAYOUT_SHADER_RESOURCE]);
    assert_eq!(back.access, [ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE]);
    assert_eq!(back.sync, [SYNC_COPY, SYNC_ALL_SHADING]);
    record(&list7, &[], &[to]);
    record(&list7, &[], &[back]);

    // SAFETY: open command list with valid enhanced texture barriers.
    unsafe {
        list7
            .Close()
            .expect("D3D12 list with shader-resource copy bracket closes cleanly");
    }
}

/// A discard to `UNDEFINED` followed by an access in the NEXT
/// `ExecuteCommandLists` scope executes cleanly (the submission split
/// the layer now makes at discards); the fused-scope form is the
/// debug-layer ID 1417 breach (see the ignored spike below).
#[test]
fn warp_executes_split_discard_scopes_cleanly() {
    use windows::Win32::Foundation::WAIT_OBJECT_0;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::Interface;

    // SAFETY: plain WARP D3D12 setup, as in the bracket test above.
    let setup = unsafe {
        (|| -> windows::core::Result<(ID3D12Device10, ID3D12CommandQueue, ID3D12Fence)> {
            let adapter: IDXGIAdapter =
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                    .EnumWarpAdapter()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
            let device = device.expect("device").cast::<ID3D12Device10>()?;
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok((device, queue, fence))
        })()
    };
    let (device, queue, fence) = match setup {
        Ok(s) => s,
        Err(e) => {
            assert!(
                std::env::var_os("CI").is_none(),
                "WARP ID3D12Device10/queue unavailable in CI: {e}"
            );
            eprintln!("WARP ID3D12Device10/queue unavailable ({e}): skipped");
            return;
        }
    };
    let make_tex = |layout: D3D12_BARRIER_LAYOUT| -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid enhanced-barrier texture creation on a live device.
        unsafe {
            device
                .CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    layout,
                    None,
                    None,
                    None,
                    &mut tex,
                )
                .ok()?;
        }
        tex
    };
    let (Some(a), Some(b)) = (
        make_tex(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
        make_tex(D3D12_BARRIER_LAYOUT_COPY_DEST),
    ) else {
        assert!(
            std::env::var_os("CI").is_none(),
            "WARP textures unavailable in CI"
        );
        eprintln!("WARP textures unavailable: skipped");
        return;
    };
    let make_list = |device: &ID3D12Device10| -> windows::core::Result<(
        ID3D12CommandAllocator,
        ID3D12GraphicsCommandList7,
    )> {
        // SAFETY: plain WARP list creation on a live device.
        unsafe {
            let alloc = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList7 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            Ok((alloc, list))
        }
    };
    let Ok((alloc1, list1)) = make_list(&device) else {
        assert!(
            std::env::var_os("CI").is_none(),
            "WARP lists unavailable in CI"
        );
        eprintln!("WARP lists unavailable: skipped");
        return;
    };
    let Ok((alloc2, list2)) = make_list(&device) else {
        assert!(
            std::env::var_os("CI").is_none(),
            "WARP lists unavailable in CI"
        );
        eprintln!("WARP lists unavailable: skipped");
        return;
    };
    let _ = (&alloc1, &alloc2);
    // List 1 discards A to UNDEFINED (the SyncAfter=NONE promise).
    record(
        &list1,
        &[],
        &[Texture {
            sync: [super::SYNC_ALL, super::SYNC_NONE],
            access: [super::ACCESS_SHADER_RESOURCE, super::ACCESS_NO_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            resource: a.as_raw(),
            sub: WHOLE,
            flags: 0,
        }],
    );
    // List 2 re-enters A from UNDEFINED and copies it into B.
    record(
        &list2,
        &[],
        &[Texture {
            sync: [super::SYNC_NONE, super::SYNC_COPY],
            access: [super::ACCESS_NO_ACCESS, super::ACCESS_COPY_SOURCE],
            layout: [LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE],
            resource: a.as_raw(),
            sub: WHOLE,
            flags: 0,
        }],
    );
    // SAFETY: open lists; the copy's textures are live and whole.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&b),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&a),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list2.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    // SAFETY: closed-list execution on our queue with both textures live.
    unsafe {
        list1.Close().expect("discard list closes");
        list2.Close().expect("access list closes");
        queue.ExecuteCommandLists(&[Some(list1.cast().expect("list1 casts"))]);
        queue.Signal(&fence, 1).expect("signal 1");
        queue.ExecuteCommandLists(&[Some(list2.cast().expect("list2 casts"))]);
        queue.Signal(&fence, 2).expect("signal 2");
        let event = CreateEventW(None, false, false, None).expect("event");
        fence
            .SetEventOnCompletion(2, event)
            .expect("event on fence");
        assert_eq!(
            WaitForSingleObject(event, 10_000),
            WAIT_OBJECT_0,
            "split discard scopes execute and signal"
        );
    }
    assert!(
        // SAFETY: a plain query on a live device.
        unsafe { device.GetDeviceRemovedReason() }.is_ok(),
        "device survives split discard scopes"
    );
}

/// Companion to `warp_executes_split_discard_scopes_cleanly` for precise
/// discard splits: discarding Texture A in List 1 and accessing disjoint
/// Texture B -> C in List 2 is legal in a **single** `ExecuteCommandLists`
/// scope (no access to A follows its `SyncAfter = NONE` discard).
#[test]
fn warp_executes_disjoint_discard_and_access_in_one_scope() {
    use windows::Win32::Foundation::WAIT_OBJECT_0;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::Interface;

    let Some((device, queue, fence)) =
        (|| -> Option<(ID3D12Device10, ID3D12CommandQueue, ID3D12Fence)> {
            // SAFETY: plain WARP device/queue/fence creation.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                let mut dev: Option<ID3D12Device10> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev).ok()?;
                let device = dev?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                Some((device, queue, fence))
            }
        })()
    else {
        assert!(
            std::env::var_os("CI").is_none(),
            "WARP ID3D12Device10 unavailable in CI"
        );
        eprintln!("WARP ID3D12Device10 unavailable: skipped");
        return;
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let make_tex = |layout: D3D12_BARRIER_LAYOUT| -> Option<ID3D12Resource> {
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid default-heap texture description on a live WARP device.
        unsafe {
            device
                .CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    layout,
                    None,
                    None,
                    None,
                    &mut tex,
                )
                .ok()?;
        }
        tex
    };
    let (Some(a), Some(b), Some(c)) = (
        make_tex(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
        make_tex(D3D12_BARRIER_LAYOUT_COPY_SOURCE),
        make_tex(D3D12_BARRIER_LAYOUT_COPY_DEST),
    ) else {
        assert!(
            std::env::var_os("CI").is_none(),
            "WARP textures unavailable in CI"
        );
        eprintln!("WARP textures unavailable: skipped");
        return;
    };
    let make_list = |device: &ID3D12Device10| -> windows::core::Result<(
        ID3D12CommandAllocator,
        ID3D12GraphicsCommandList7,
    )> {
        // SAFETY: plain WARP list creation on a live device.
        unsafe {
            let alloc = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList7 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            Ok((alloc, list))
        }
    };
    let (Ok((alloc1, list1)), Ok((alloc2, list2))) = (make_list(&device), make_list(&device))
    else {
        assert!(
            std::env::var_os("CI").is_none(),
            "WARP lists unavailable in CI"
        );
        eprintln!("WARP lists unavailable: skipped");
        return;
    };
    let _ = (&alloc1, &alloc2);
    // List 1 discards Texture A to UNDEFINED (SyncAfter = NONE).
    record(
        &list1,
        &[],
        &[Texture {
            sync: [super::SYNC_ALL, super::SYNC_NONE],
            access: [super::ACCESS_SHADER_RESOURCE, super::ACCESS_NO_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            resource: a.as_raw(),
            sub: WHOLE,
            flags: 0,
        }],
    );
    // List 2 accesses only disjoint Textures B -> C (never touches A).
    // SAFETY: open list; both textures are live and whole.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&c),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&b),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list2.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    // Execute BOTH lists in ONE `ExecuteCommandLists` call.
    // SAFETY: closed lists on our queue with all three textures live.
    unsafe {
        list1.Close().expect("discard list closes");
        list2.Close().expect("disjoint access list closes");
        queue.ExecuteCommandLists(&[
            Some(list1.cast().expect("list1 casts")),
            Some(list2.cast().expect("list2 casts")),
        ]);
        queue.Signal(&fence, 1).expect("signal 1");
        let event = CreateEventW(None, false, false, None).expect("event");
        fence
            .SetEventOnCompletion(1, event)
            .expect("event on fence");
        assert_eq!(
            WaitForSingleObject(event, 10_000),
            WAIT_OBJECT_0,
            "fused disjoint discard + access executes and signals"
        );
    }
    assert!(
        // SAFETY: a plain query on a live device.
        unsafe { device.GetDeviceRemovedReason() }.is_ok(),
        "device survives disjoint discard + access in one scope"
    );
}

/// Spike (run alone: enabling the debug layer poisons other devices in
/// the process): the fused form — discard and access in ONE
/// `ExecuteCommandLists` — must be named by ID 1417 if this host's
/// debug layer reports it. Spiked 2026-12-11 on this machine: the
/// process itself aborts under the debug layer before the assertion
/// (the breach is fatal even on WARP), so this stays a documented
/// spike, not a gate; the split-scope test above is the regression lock.
#[test]
#[ignore = "requires Graphics Tools debug layer; run alone with --exact"]
fn warp_debug_layer_names_fused_discard_scope() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
    };
    use windows::core::Interface;

    // SAFETY: enabling the debug layer before any device exists.
    unsafe {
        let mut debug: Option<ID3D12Debug> = None;
        let layer = D3D12GetDebugInterface(&mut debug);
        let Some(layer) = (layer.is_ok()).then_some(debug).flatten() else {
            assert!(
                std::env::var_os("CI").is_none(),
                "D3D12 debug layer unavailable in CI"
            );
            eprintln!("debug layer unavailable: skipped");
            return;
        };
        layer.EnableDebugLayer();
    }
    // SAFETY: plain WARP setup as in the split-scope test above.
    let setup = unsafe {
        (|| -> windows::core::Result<(
            ID3D12Device10,
            ID3D12CommandQueue,
            ID3D12CommandAllocator,
            ID3D12GraphicsCommandList7,
            ID3D12CommandAllocator,
            ID3D12GraphicsCommandList7,
        )> {
            let adapter: IDXGIAdapter =
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                    .EnumWarpAdapter()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
            let device = device.expect("device").cast::<ID3D12Device10>()?;
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
            let alloc1 = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list1: ID3D12GraphicsCommandList7 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc1, None)?;
            let alloc2 = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list2: ID3D12GraphicsCommandList7 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None)?;
            Ok((device, queue, alloc1, list1, alloc2, list2))
        })()
    };
    let (device, queue, _alloc1, list1, _alloc2, list2) = match setup {
        Ok(s) => s,
        Err(e) => {
            assert!(
                std::env::var_os("CI").is_none(),
                "WARP setup unavailable in CI: {e}"
            );
            eprintln!("WARP setup unavailable ({e}): skipped");
            return;
        }
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut a: Option<ID3D12Resource> = None;
    let mut b: Option<ID3D12Resource> = None;
    // SAFETY: valid enhanced-barrier texture creation on a live device.
    unsafe {
        device
            .CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                None,
                None,
                None,
                &mut a,
            )
            .expect("create A");
        device
            .CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_BARRIER_LAYOUT_COPY_DEST,
                None,
                None,
                None,
                &mut b,
            )
            .expect("create B");
    }
    let (a, b) = (a.expect("A"), b.expect("B"));
    record(
        &list1,
        &[],
        &[Texture {
            sync: [super::SYNC_ALL, super::SYNC_NONE],
            access: [super::ACCESS_SHADER_RESOURCE, super::ACCESS_NO_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            resource: a.as_raw(),
            sub: WHOLE,
            flags: 0,
        }],
    );
    record(
        &list2,
        &[],
        &[Texture {
            sync: [super::SYNC_NONE, super::SYNC_COPY],
            access: [super::ACCESS_NO_ACCESS, super::ACCESS_COPY_SOURCE],
            layout: [LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE],
            resource: a.as_raw(),
            sub: WHOLE,
            flags: 0,
        }],
    );
    // SAFETY: open lists; fused into one scope on purpose (the breach).
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&b),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&a),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list2.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list1.Close().expect("discard list closes");
        list2.Close().expect("access list closes");
        queue.ExecuteCommandLists(&[
            Some(list1.cast().expect("list1 casts")),
            Some(list2.cast().expect("list2 casts")),
        ]);
    }
    let saw_1417 = match device.cast::<ID3D12InfoQueue>() {
        Ok(info) => {
            // SAFETY: the queue's stored messages, drained as in production.
            unsafe {
                let mut found = false;
                for i in 0..info.GetNumStoredMessages() {
                    let mut size = 0;
                    if info.GetMessage(i, None, &mut size).is_err() || size == 0 {
                        continue;
                    }
                    let mut buffer = vec![0u64; size.div_ceil(8)];
                    let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if info.GetMessage(i, Some(message), &mut size).is_ok()
                        && (*message).ID.0 == 1417
                    {
                        found = true;
                    }
                }
                info.ClearStoredMessages();
                found
            }
        }
        Err(_) => false,
    };
    assert!(
        saw_1417,
        "fused discard scope must be named ID 1417 by this host's debug layer (spike: if silent, only the split-scope test guards this)"
    );
}

#[test]
fn twin_side_preserves_valid_enhanced_barrier_sync_and_access_scopes() {
    assert_eq!(
        twin_side(SYNC_NONE, ACCESS_NO_ACCESS),
        (SYNC_ALL, ACCESS_UNORDERED_ACCESS)
    );
    assert_eq!(
        twin_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS),
        (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS),
    );
    assert_eq!(
        twin_side(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS),
        (SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS),
    );
    assert_eq!(
        twin_side(SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE),
        (SYNC_ALL, ACCESS_UNORDERED_ACCESS),
    );
    assert_eq!(
        twin_side(SYNC_COPY, ACCESS_COPY_SOURCE),
        (SYNC_ALL, ACCESS_UNORDERED_ACCESS),
    );
    assert_eq!(
        twin_side(
            SYNC_COMPUTE_SHADING | SYNC_DEPTH_STENCIL,
            ACCESS_UNORDERED_ACCESS
        ),
        (SYNC_ALL, ACCESS_UNORDERED_ACCESS),
    );
    assert_eq!(
        twin_side(SYNC_ALL, ACCESS_COMMON),
        (SYNC_ALL, ACCESS_UNORDERED_ACCESS),
    );
    assert_eq!(
        twin_side(SYNC_ALL | SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS),
        (SYNC_ALL, ACCESS_UNORDERED_ACCESS),
    );
}

#[test]
fn push_twin_barrier_deduplicates_same_resource_and_merges_sync() {
    let mut batch = Read::default();
    let res_a = 0x1000usize as *mut core::ffi::c_void;
    let res_b = 0x2000usize as *mut core::ffi::c_void;

    batch.push_twin_barrier(
        res_a,
        [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
        [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
    );
    batch.push_twin_barrier(
        res_a,
        [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
        [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
    );
    batch.push_twin_barrier(
        res_b,
        [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
        [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
    );
    assert_eq!(batch.twin_barriers.len(), 2);
    assert_eq!(
        batch.twin_barriers[0].sync,
        [
            SYNC_COMPUTE_SHADING | SYNC_PIXEL_SHADING,
            SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING
        ],
    );
    assert_eq!(batch.twin_barriers[0].sub, WHOLE);
    assert_eq!(batch.twin_barriers[1].resource, res_b);

    // Merging a narrow UAV sync with SYNC_ALL collapses cleanly to SYNC_ALL.
    batch.push_twin_barrier(
        res_a,
        [SYNC_ALL, SYNC_COMPUTE_SHADING],
        [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
    );
    assert_eq!(batch.twin_barriers.len(), 2);
    assert_eq!(
        batch.twin_barriers[0].sync,
        [SYNC_ALL, SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING],
    );
}

#[test]
fn warp_accepts_scoped_enhanced_twin_barriers() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
    };

    // SAFETY: plain WARP D3D12 device/list setup for barrier validation.
    let setup = unsafe {
        (|| -> windows::core::Result<(
            ID3D12Device10,
            ID3D12CommandAllocator,
            ID3D12GraphicsCommandList7,
        )> {
            let adapter: IDXGIAdapter =
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                    .EnumWarpAdapter()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
            let device = device.expect("device").cast::<ID3D12Device10>()?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList7 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            Ok((device, alloc, list))
        })()
    };
    let (device, _alloc, list7) = match setup {
        Ok(s) => s,
        Err(e) => {
            assert!(
                std::env::var_os("CI").is_none(),
                "WARP ID3D12Device10/List7 unavailable in CI: {e}"
            );
            eprintln!("WARP ID3D12Device10/List7 unavailable ({e}): skipped");
            return;
        }
    };

    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let twin_desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut twin_tex: Option<ID3D12Resource> = None;
    // SAFETY: valid D3D12 enhanced-barrier UAV texture creation on live WARP device.
    unsafe {
        device
            .CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &twin_desc,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                None,
                None,
                None,
                &mut twin_tex,
            )
            .expect("create enhanced-barrier twin texture");
    }
    let twin_tex = twin_tex.expect("twin texture");

    let [twin_to_dst, twin_from_dst] =
        around(&twin_tex, WHOLE, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_DEST);
    assert_eq!(
        twin_to_dst.access,
        [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST]
    );
    assert_eq!(
        twin_from_dst.access,
        [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]
    );

    let [twin_to_src, twin_from_src] = around(
        &twin_tex,
        WHOLE,
        LAYOUT_UNORDERED_ACCESS,
        ACCESS_COPY_SOURCE,
    );
    assert_eq!(
        twin_to_src.access,
        [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE]
    );
    assert_eq!(
        twin_from_src.access,
        [ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS]
    );

    let [twin_to_srv, twin_from_srv] = around(
        &twin_tex,
        WHOLE,
        LAYOUT_UNORDERED_ACCESS,
        ACCESS_SHADER_RESOURCE,
    );
    assert_eq!(
        twin_to_srv.access,
        [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]
    );
    assert_eq!(
        twin_from_srv.access,
        [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]
    );

    record(&list7, &[], &[twin_to_dst]);
    record(&list7, &[], &[twin_from_dst]);
    record(&list7, &[], &[twin_to_src]);
    record(&list7, &[], &[twin_from_src]);

    let twin_cases = [
        (
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        ),
        (
            [SYNC_PIXEL_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        ),
        (
            [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
            [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS],
        ),
        (
            [SYNC_COMPUTE_SHADING, SYNC_DEPTH_STENCIL],
            [ACCESS_UNORDERED_ACCESS, ACCESS_DEPTH_STENCIL_WRITE],
        ),
        (
            [SYNC_COPY, SYNC_ALL_SHADING],
            [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
        ),
        ([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]),
    ];
    for (sync, access) in twin_cases {
        let (s0, a0) = twin_side(sync[0], access[0]);
        let (s1, a1) = twin_side(sync[1], access[1]);
        let b = Texture {
            sync: [s0, s1],
            access: [a0, a1],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            resource: twin_tex.as_raw(),
            sub: WHOLE,
            flags: 0,
        };
        record(&list7, &[], &[b]);
    }

    // Multiple subresource entries targeting the same twin inside ONE
    // `Barrier()` batch must deduplicate into a single `WHOLE` barrier
    // (D3D12 forbids `BARRIER_DUPLICATE_SUBRESOURCE`), merging sync masks.
    let mut batch = Read::default();
    let (s0a, a0a) = twin_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    let (s1a, a1a) = twin_side(SYNC_PIXEL_SHADING, ACCESS_UNORDERED_ACCESS);
    let (s0b, a0b) = twin_side(SYNC_PIXEL_SHADING, ACCESS_UNORDERED_ACCESS);
    let (s1b, a1b) = twin_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    batch.push_twin_barrier(twin_tex.as_raw(), [s0a, s1a], [a0a, a1a]);
    batch.push_twin_barrier(twin_tex.as_raw(), [s0b, s1b], [a0b, a1b]);
    assert_eq!(batch.twin_barriers.len(), 1);
    record(&list7, &[], &batch.twin_barriers);

    let mut batch_all = Read::default();
    let (s0c, a0c) = twin_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    let (s1c, a1c) = twin_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    let (s0d, a0d) = twin_side(SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE);
    let (s1d, a1d) = twin_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    batch_all.push_twin_barrier(twin_tex.as_raw(), [s0c, s1c], [a0c, a1c]);
    batch_all.push_twin_barrier(twin_tex.as_raw(), [s0d, s1d], [a0d, a1d]);
    assert_eq!(batch_all.twin_barriers.len(), 1);
    assert_eq!(
        batch_all.twin_barriers[0].sync,
        [SYNC_ALL, SYNC_COMPUTE_SHADING]
    );
    record(&list7, &[], &batch_all.twin_barriers);

    record(&list7, &[], &[twin_to_srv]);
    record(&list7, &[], &[twin_from_srv]);

    // SAFETY: open command list with valid enhanced texture barriers.
    unsafe {
        list7
            .Close()
            .expect("D3D12 list with scoped enhanced twin barriers closes cleanly");
    }
}

#[test]
#[ignore = "requires a D3D12 device"]
fn clamp_before_buffer_barrier_closes_cleanly_on_d3d12() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    // SAFETY: plain D3D12 device, buffer, and enhanced-barrier command list smoke test.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("D3D12CreateDevice");
        let device = device.expect("device");
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buf,
            )
            .expect("CreateCommittedResource");
        let buf = buf.expect("buffer");
        let alloc: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("CreateCommandAllocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .expect("CreateCommandList");
        let list7: ID3D12GraphicsCommandList7 = list.cast().expect("ID3D12GraphicsCommandList7");
        let barrier = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(SYNC_ALL as i32),
            SyncAfter: D3D12_BARRIER_SYNC(SYNC_COMPUTE_SHADING as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(ACCESS_COMMON as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(ACCESS_SHADER_RESOURCE as i32),
            pResource: std::mem::transmute_copy(&buf),
            Offset: 0,
            Size: u64::MAX,
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: &barrier,
            },
        };
        list7.Barrier(&[group]);
        list7
            .Close()
            .expect("list7.Close() failed after clamp_before buffer barrier");
    }
}
