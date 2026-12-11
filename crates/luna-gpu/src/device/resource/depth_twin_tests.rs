use super::*;

fn depth_desc(format: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 6,
    }
}

#[test]
fn depth_twin_formats_match_the_original_allocation_rules() {
    for (depth, colour, stencil) in [
        (40, 39, false),
        (55, 53, false),
        (20, 60, true),
        (45, 60, true),
        (118, 60, true),
    ] {
        let format = twin_format(&depth_desc(depth)).expect("depth format allowed as UAV");
        assert_eq!((format.colour, format.stencil), (colour, stencil));
    }
    let depth = depth_desc(40);
    assert!(
        twin_format(&ResourceDesc {
            sample_count: 4,
            ..depth
        })
        .is_none()
    );
    assert!(twin_format(&ResourceDesc { flags: 2, ..depth }).is_none());
    assert!(
        twin_format(&ResourceDesc {
            dimension: BUFFER,
            ..depth
        })
        .is_none()
    );
    assert!(twin_format(&depth_desc(28)).is_none());
}

#[test]
#[ignore = "requires D3D12 hardware with enhanced barriers and ray queries"]
fn depth_twin_exists_before_the_first_uav_descriptor_or_copy() {
    use crate::descriptor::{View, host::HostHeap};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CLEAR_FLAG_DEPTH, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DSV_DIMENSION_TEXTURE2D,
        D3D12_FENCE_FLAG_NONE, D3D12_RANGE, ID3D12Fence, ID3D12InfoQueue,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;
    use windows::core::Interface;

    fn depth(desc: ResourceDesc) -> Box<Resource> {
        let clear = [desc.format, DEPTH.to_bits(), 0, 0, 0];
        new_resource(
            desc,
            HeapProperties {
                kind: 1,
                cpu_pages: 0,
                pool: 0,
                creation_nodes: 1,
                visible_nodes: 1,
            },
            0,
            Backing::Address(std::ptr::null_mut()),
            4, // DEPTH_STENCIL_WRITE
            std::ptr::from_ref(&clear).cast(),
            &[],
        )
    }

    luna_core::logging::init();
    let host = crate::host::host().expect("host device");
    let heap = HostHeap::new(false, 2).expect("view heap");
    let messages = host.device.cast::<ID3D12InfoQueue>().ok();
    if let Some(queue) = &messages {
        // Ignore setup messages, including probing the maximum heap size.
        // SAFETY: the queue belongs to this test's device.
        unsafe { queue.ClearStoredMessages() };
    }
    let depth_stencil = depth(depth_desc(45));
    let this = std::ptr::from_ref(&*depth_stencil).cast();
    let ordinary = host_side(this, false).expect("host depth/stencil texture");
    assert!(ordinary.has_twin());
    assert!(ordinary.twin.is_none());

    let stencil = View::Unordered(this as usize, 0, Some([47, 4, 0, 1, 0, 0, 0, 0, 0, 0]));
    let depth_plane = View::Unordered(this as usize, 0, Some([46, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    let stencil_view = heap
        .make_held(0, &stencil)
        .expect("stencil UAV before any barrier");
    let plane_view = heap
        .make_held(1, &depth_plane)
        .expect("depth UAV before any barrier");
    let made = host_side(this, false)
        .unwrap()
        .twin
        .expect("backing published");
    assert_eq!(stencil_view.as_raw(), made.colour.texture.as_raw());
    assert_eq!(
        plane_view.as_raw(),
        made.plane.as_ref().unwrap().texture.as_raw()
    );
    assert!(made.through.is_some());

    let one_plane = depth(depth_desc(40));
    let this = std::ptr::from_ref(&*one_plane).cast();
    let ordinary = host_side(this, false).expect("single-plane depth texture");
    assert!(ordinary.twin.is_none());

    let list = host.new_list().expect("command list");
    const DEPTH_WRITE: u32 = 0x10;
    const UNORDERED: u32 = 0x8;
    const COPY_SOURCE: u32 = 0x800;
    const DEPTH: f32 = 0.375;
    let depth_texture = &ordinary.copy.texture;
    let dsv = host
        .dsv(
            Some(depth_texture),
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        )
        .0;
    // SAFETY: a live DSV in the initial depth-write state.
    unsafe {
        list.list
            .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, DEPTH, 0, None)
    };
    crate::barriers::title_transition(&list, this as usize, u32::MAX, DEPTH_WRITE, UNORDERED);
    let made = host_side(this, false)
        .unwrap()
        .twin
        .expect("backing published at first transition");
    assert!(made.through.is_none());
    assert_eq!(
        twin_resource(this).unwrap().as_raw(),
        made.colour.texture.as_raw()
    );
    crate::barriers::title_transition(&list, this as usize, u32::MAX, UNORDERED, DEPTH_WRITE);
    crate::barriers::title_transition(&list, this as usize, u32::MAX, DEPTH_WRITE, COPY_SOURCE);
    let (readback, footprint) = crate::capture::read_back(&host.device, &list.list, depth_texture)
        .expect("readback of depth contents after the round trip");
    list.close();
    // SAFETY: this test owns the list and waits for it before its
    // resources go out of scope. A null event blocks on the fence.
    unsafe {
        let fence: ID3D12Fence = host
            .device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("fence");
        host.run_own(&list.list, &fence, 1)
            .expect("submit twin copies");
        fence
            .SetEventOnCompletion(1, HANDLE::default())
            .expect("wait for copies");
        host.device
            .GetDeviceRemovedReason()
            .expect("device remains valid");
        let mut ptr = std::ptr::null_mut();
        readback
            .Map(0, None, Some(&mut ptr))
            .expect("map completed readback");
        let row_pitch = footprint.Footprint.RowPitch as usize;
        for row in 0..footprint.Footprint.Height as usize {
            let row = ptr
                .cast::<u8>()
                .add(footprint.Offset as usize + row * row_pitch);
            let pixels =
                std::slice::from_raw_parts(row.cast::<u32>(), footprint.Footprint.Width as usize);
            assert!(pixels.iter().all(|&bits| bits == DEPTH.to_bits()));
        }
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
    }

    let error = host.log_messages();
    assert!(error.is_none(), "D3D12 validation error: {error:?}");

    // Force the same allocations the old path made for unused
    // resources, and measure their actual D3D12 allocation sizes.
    let unused: Vec<_> = (0..4)
        .map(|_| {
            depth(ResourceDesc {
                width: 3840,
                height: 2160,
                ..depth_desc(45)
            })
        })
        .collect();
    for texture in &unused {
        let this = std::ptr::from_ref(&**texture).cast();
        assert!(host_side(this, false).unwrap().twin.is_none());
    }
    let local_before = host.video_memory().map(|v| v[1]);
    let mut bytes = 0;
    let started = std::time::Instant::now();
    for texture in &unused {
        let this = std::ptr::from_ref(&**texture).cast();
        let twin = host_side(this, true)
            .unwrap()
            .twin
            .expect("forced eager backing");
        // SAFETY: a plain query on a live buffer.
        let through = unsafe { twin.through.as_ref().unwrap().GetDesc() };
        bytes += twin.colour.bytes + twin.plane.as_ref().unwrap().bytes + host_bytes(through);
    }
    let elapsed = started.elapsed();
    let local_after = host.video_memory().map(|v| v[1]);
    assert!(bytes >= 4 * 3840 * 2160 * 6);
    eprintln!(
        "four unused 4K D24S8 twins: deferred 0 bytes, forced eager {bytes} bytes in {elapsed:?}; local DXGI usage {local_before:?} -> {local_after:?}"
    );
}
