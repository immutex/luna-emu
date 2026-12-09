use core::mem::{align_of, offset_of, size_of};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_MIP_REGION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
    DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE, DXGI_SAMPLE_DESC,
};

use super::*;

fn plain(d: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
    }
}

#[test]
fn resource_desc1_matches_d3d12_abi_layout_and_allocation_info2_stride() {
    assert_eq!(size_of::<ResourceDesc>(), size_of::<D3D12_RESOURCE_DESC>());
    assert_eq!(size_of::<D3D12_RESOURCE_DESC>(), 56);
    assert_eq!(size_of::<D3D12_RESOURCE_DESC1>(), 64);
    assert_eq!(
        size_of::<ResourceDesc1>(),
        size_of::<D3D12_RESOURCE_DESC1>()
    );
    assert_eq!(
        align_of::<ResourceDesc1>(),
        align_of::<D3D12_RESOURCE_DESC1>()
    );
    assert_eq!(
        offset_of!(D3D12_RESOURCE_DESC1, Flags) + size_of::<u32>(),
        offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion),
        "SamplerFeedbackMipRegion follows Flags in D3D12_RESOURCE_DESC's 4-byte tail padding"
    );

    let descs = [
        D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: Default::default(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                Width: 1,
                Height: 2,
                Depth: 3,
            },
        },
        D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 512,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                Width: 4,
                Height: 4,
                Depth: 1,
            },
        },
        D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 192 * 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: Default::default(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                Width: 8,
                Height: 8,
                Depth: 1,
            },
        },
    ];
    assert_eq!(size_of_val(&descs), 3 * 64);

    let plain_descs = descs.each_ref().map(plain);
    let mut expected_total = AllocationInfo {
        size: 0,
        alignment: 0,
    };
    allocation_info(
        &mut expected_total,
        std::ptr::null(),
        0,
        plain_descs.len() as u32,
        plain_descs.as_ptr().cast::<ResourceDesc>(),
    );

    let mut total = AllocationInfo {
        size: 0,
        alignment: 0,
    };
    let mut each = [
        AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        },
        AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        },
        AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        },
    ];
    allocation_info2(
        &mut total,
        std::ptr::null(),
        0,
        descs.len() as u32,
        descs.as_ptr().cast::<ResourceDesc1>(),
        each.as_mut_ptr(),
    );
    assert_eq!(each[0].offset, 0);
    assert_eq!(each[0].size, KIB_64);
    assert_eq!(each[0].alignment, KIB_64);
    assert!(each[1].size >= 512 * 256 * 4);
    assert_eq!(each[1].offset, KIB_64.next_multiple_of(each[1].alignment));
    assert_eq!(
        each[2].offset,
        (each[1].offset + each[1].size).next_multiple_of(KIB_64)
    );
    assert_eq!(each[2].size, 192 * 1024);
    assert_eq!(each[2].alignment, KIB_64);
    assert_eq!(total.size, expected_total.size);
    assert_eq!(total.alignment, expected_total.alignment);
    assert_eq!(total.size, each[2].offset + each[2].size);

    // Also verify `allocation_info2` handles a 4-byte-aligned (not 8-byte-aligned) pointer.
    #[repr(align(8))]
    struct MisalignedBuf([u8; 4 + 3 * 64]);
    let mut unaligned = MisalignedBuf([0u8; 4 + 3 * 64]);
    // SAFETY: `descs` is 192 initialized bytes copied into `unaligned.0[4..196]`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            descs.as_ptr().cast::<u8>(),
            unaligned.0.as_mut_ptr().add(4),
            size_of_val(&descs),
        );
    }
    let unaligned_ptr = unsafe { unaligned.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
    assert_eq!(unaligned_ptr as usize % 8, 4);

    let mut unaligned_total = AllocationInfo {
        size: 0,
        alignment: 0,
    };
    let mut unaligned_each = [
        AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        },
        AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        },
        AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        },
    ];
    allocation_info2(
        &mut unaligned_total,
        std::ptr::null(),
        0,
        descs.len() as u32,
        unaligned_ptr,
        unaligned_each.as_mut_ptr(),
    );
    assert_eq!(unaligned_total.size, total.size);
    assert_eq!(unaligned_total.alignment, total.alignment);
    for i in 0..3 {
        assert_eq!(unaligned_each[i].offset, each[i].offset);
        assert_eq!(unaligned_each[i].alignment, each[i].alignment);
        assert_eq!(unaligned_each[i].size, each[i].size);
    }
}

#[test]
fn create_committed3_and_create_at_address_accept_desc1_without_reading_padding_or_requiring_align8()
 {
    use std::mem::MaybeUninit;

    // Build a raw 16-word `D3D12_RESOURCE_DESC1` image where word 1 (alignment
    // padding) stays `MaybeUninit::uninit()` and words 13..16 hold non-zero
    // `SamplerFeedbackMipRegion` values.
    let mut raw = [MaybeUninit::<u32>::uninit(); 16];
    raw[0].write(3); // TEXTURE2D
    // raw[1] intentionally stays uninitialized padding!
    raw[2].write(0x1_0000);
    raw[3].write(0);
    raw[4].write(512);
    raw[5].write(0);
    raw[6].write(256);
    raw[7].write(1 | (4 << 16)); // depth_or_array_size = 1, mip_levels = 4
    raw[8].write(28); // DXGI_FORMAT_R8G8B8A8_UNORM
    raw[9].write(1);
    raw[10].write(0);
    raw[11].write(0);
    raw[12].write(0x4); // ALLOW_UNORDERED_ACCESS
    raw[13].write(0xCAFE_BABE); // SamplerFeedbackMipRegion.Width
    raw[14].write(0xBAAD_F00D); // SamplerFeedbackMipRegion.Height
    raw[15].write(0x1234_5678); // SamplerFeedbackMipRegion.Depth

    // SAFETY: `raw` is a 64-byte `ResourceDesc1` with all non-padding fields initialized.
    let words = unsafe { desc1_words(raw.as_ptr().cast::<ResourceDesc1>()) };
    assert_eq!(words[0], 3);
    assert_eq!(
        words[1], 0,
        "struct alignment padding word 1 must be zeroed"
    );
    assert_eq!(words[2], 0x1_0000);
    assert_eq!(words[4], 512);
    assert_eq!(words[6], 256);
    assert_eq!(words[7], 1 | (4 << 16));
    assert_eq!(words[8], 28);
    assert_eq!(words[9], 1);
    assert_eq!(words[12], 0x4);
    assert_eq!(
        words[13], 0,
        "SamplerFeedbackMipRegion.Width at word 13 must not leak into 14-word desc"
    );
    assert_eq!(placed_desc_key(&words), words);

    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: Default::default(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: Default::default(),
        SamplerFeedbackMipRegion: D3D12_MIP_REGION {
            Width: 4,
            Height: 8,
            Depth: 1,
        },
    };
    // Place `desc1` at a 4-byte-aligned (not 8-byte-aligned) address to exercise
    // unaligned reads in both `create_committed3` and `create_at_address`.
    #[repr(align(8))]
    struct MisalignedDesc1([u8; 4 + 64]);
    let mut unaligned_desc1 = MisalignedDesc1([0u8; 4 + 64]);
    // SAFETY: `desc1` is 64 initialized bytes copied into `unaligned_desc1.0[4..68]`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&raw const desc1).cast::<u8>(),
            unaligned_desc1.0.as_mut_ptr().add(4),
            size_of::<D3D12_RESOURCE_DESC1>(),
        );
    }
    let desc1_ptr = unsafe { unaligned_desc1.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
    assert_eq!(desc1_ptr as usize % 8, 4);

    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let casts = [28u32, 29u32];

    let mut out = std::ptr::null();
    assert_eq!(
        create_committed3(
            std::ptr::null(),
            &heap,
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut out,
        ),
        E_INVALIDARG
    );
    assert_eq!(
        create_committed3(
            std::ptr::null(),
            &heap,
            0,
            desc1_ptr,
            0,
            std::ptr::null(),
            std::ptr::null(),
            casts.len() as u32,
            casts.as_ptr(),
            &RESOURCE_IIDS[0],
            &mut out,
        ),
        S_OK
    );
    assert!(!out.is_null());
    assert_eq!(resource(out).desc.dimension, BUFFER);
    assert_eq!(resource(out).desc.width, 4096);
    assert_eq!(&*resource(out).host.casts, &casts);
    assert_eq!(resource_release(out), 0);

    let backing = [0u8; 4096];
    let addr = backing.as_ptr() as u64;
    let mut placed_out = std::ptr::null();
    assert_eq!(
        create_at_address(
            std::ptr::null(),
            addr,
            std::ptr::null(),
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut placed_out,
        ),
        E_INVALIDARG
    );
    assert_eq!(
        create_at_address(
            std::ptr::null(),
            0,
            desc1_ptr,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut placed_out,
        ),
        E_INVALIDARG
    );
    assert_eq!(
        create_at_address(
            std::ptr::null(),
            addr,
            desc1_ptr,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut placed_out,
        ),
        S_OK
    );
    assert!(!placed_out.is_null());
    assert_eq!(resource(placed_out).desc.dimension, BUFFER);
    assert_eq!(resource(placed_out).desc.width, 4096);
    assert_eq!(gpu_address(placed_out), addr);
    assert_eq!(resource_release(placed_out), 0);
}

#[test]
fn desc1_entry_points_reject_sampler_feedback_formats() {
    let valid_buf = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: Default::default(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: Default::default(),
        SamplerFeedbackMipRegion: Default::default(),
    };
    let valid_tex = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 512,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: Default::default(),
        SamplerFeedbackMipRegion: Default::default(),
    };
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let backing = [0u8; 4096];
    let addr = backing.as_ptr() as u64;
    let sentinel: This = (&raw const heap).cast::<Object>();

    for format in [
        DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
        DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE,
    ] {
        let feedback_tex = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 512,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                Width: 4,
                Height: 4,
                Depth: 1,
            },
        };
        let descs = [valid_buf, feedback_tex, valid_tex];

        #[repr(align(8))]
        struct MisalignedBuf([u8; 4 + 3 * 64]);
        let mut unaligned = MisalignedBuf([0u8; 4 + 3 * 64]);
        // SAFETY: `descs` is 192 initialized bytes copied into `unaligned.0[4..196]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                descs.as_ptr().cast::<u8>(),
                unaligned.0.as_mut_ptr().add(4),
                size_of_val(&descs),
            );
        }
        let unaligned_array_ptr = unsafe { unaligned.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
        let unaligned_feedback_ptr = unsafe { unaligned_array_ptr.add(1) };
        assert_eq!(unaligned_array_ptr as usize % 8, 4);
        assert_eq!(unaligned_feedback_ptr as usize % 8, 4);
        assert!(!unsafe { unaligned_array_ptr.read_unaligned() }.is_sampler_feedback());
        assert!(unsafe { unaligned_feedback_ptr.read_unaligned() }.is_sampler_feedback());

        let mut single_total = AllocationInfo {
            size: 123,
            alignment: 456,
        };
        let mut single_each = AllocationInfo1 {
            offset: 1,
            alignment: 2,
            size: 3,
        };
        allocation_info2(
            &mut single_total,
            std::ptr::null(),
            0,
            1,
            unaligned_feedback_ptr,
            &mut single_each,
        );
        assert_eq!(
            single_total,
            AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            }
        );
        assert_eq!(
            single_each,
            AllocationInfo1 {
                offset: u64::MAX,
                alignment: 0,
                size: u64::MAX,
            }
        );

        let mut multi_total = AllocationInfo {
            size: 123,
            alignment: 456,
        };
        let mut multi_each = [AllocationInfo1 {
            offset: 11,
            alignment: 22,
            size: 33,
        }; 3];
        allocation_info2(
            &mut multi_total,
            std::ptr::null(),
            0,
            descs.len() as u32,
            unaligned_array_ptr,
            multi_each.as_mut_ptr(),
        );
        assert_eq!(
            multi_total,
            AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            }
        );
        assert_eq!(
            multi_each[0],
            AllocationInfo1 {
                offset: 0,
                alignment: KIB_64,
                size: KIB_64,
            }
        );
        assert_eq!(
            multi_each[1],
            AllocationInfo1 {
                offset: u64::MAX,
                alignment: 0,
                size: u64::MAX,
            }
        );

        let casts = [28u32];
        let mut committed_out: This = sentinel;
        assert_eq!(
            create_committed3(
                std::ptr::null(),
                &heap,
                0,
                unaligned_feedback_ptr,
                0,
                std::ptr::null(),
                std::ptr::null(),
                casts.len() as u32,
                casts.as_ptr(),
                &RESOURCE_IIDS[0],
                &mut committed_out,
            ),
            E_NOTIMPL
        );
        assert!(committed_out.is_null());

        let mut placed_out: This = sentinel;
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                addr,
                unaligned_feedback_ptr,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed_out,
            ),
            E_NOTIMPL
        );
        assert!(placed_out.is_null());
    }
}
