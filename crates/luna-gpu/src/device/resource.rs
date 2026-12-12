//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::LockOrPoison as _;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use luna_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK,
    Table, This, guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[path = "resource/census.rs"]
mod census;
#[path = "resource/committed.rs"]
mod committed;
#[path = "resource/desc.rs"]
mod desc;
#[path = "resource/hosted.rs"]
mod hosted;
#[path = "resource/memory.rs"]
mod memory;
#[path = "resource/placed.rs"]
mod placed;
#[path = "resource/placed2.rs"]
mod placed2;
#[path = "resource/twins.rs"]
mod twins;

#[cfg(feature = "diagnostics")]
pub(crate) use census::COPIES_MADE;
#[cfg(feature = "diagnostics")]
pub(crate) use census::{Census, KINDS, SIZES, census, host_made};
pub(crate) use census::{
    Left, alias_of, cast_at, follow_locks, host_copy_stated, host_waits, lock_excluded,
    made_for_views, shape, title_fills,
};
#[cfg(feature = "diagnostics")]
pub(crate) use committed::describe_at;
#[cfg(test)]
use committed::new_resource;
#[cfg(test)]
use committed::resource;
pub(crate) use committed::{AtAddress, ObjectAt, object_at, textures_at};
pub(crate) use committed::{create_at_address, create_committed, create_committed3};
#[cfg(test)]
use desc::BUFFER;
#[cfg(test)]
use desc::KIB_64;
#[cfg(any(
    all(test, not(feature = "diagnostics")),
    all(not(test), feature = "diagnostics"),
    all(test, feature = "diagnostics")
))]
pub(crate) use desc::ResourceDesc;
#[cfg(test)]
pub(crate) use desc::{AllocationInfo, HeapProperties};
pub(crate) use desc::{element, pc_format, target_format, texture_layout};
#[cfg(feature = "diagnostics")]
pub(crate) use hosted::HOST_TEXTURES;
#[cfg(test)]
use hosted::host_bytes;
#[cfg(feature = "diagnostics")]
pub(crate) use hosted::host_copy_fed;
#[cfg(test)]
pub(crate) use hosted::texture_shape_with_planes;
pub(crate) use hosted::{
    buffer_bytes, host_copy, host_copy_made, host_resource, host_side, host_wrote, is_resource,
    note_host_written, placed_textures, subresource_total, texture_memory,
};
pub use memory::{AllocRoutine, FreeRoutine, use_allocator};
#[cfg(test)]
use memory::{Backing, Resource};
pub(crate) use memory::{
    Creation, HostTexture, Layouts, Made, Memory, addressed, create_heap, creation, evented,
};
use memory::{heap_desc, heap_query, heap_release};
pub(crate) use placed::PlacedFootprint;
#[cfg(test)]
use placed::desc1_words;
#[cfg(test)]
pub(crate) use placed::{AllocationInfo1, ResourceDesc1};
pub(crate) use placed::{allocation_info, allocation_info2, copyable_footprints};
#[cfg(test)]
use placed2::parse_texture_at_cache;
#[cfg(feature = "diagnostics")]
pub(crate) use placed2::placed_filler_twins;
#[cfg(test)]
use placed2::{TextureAtCache, same_uav_texture};
pub(crate) use placed2::{create_placed, custom_heap_properties};
pub(crate) use placed2::{
    first_mip, placed_bytes, placed_bytes_from, placed_desc_from, placed_desc_key,
    placed_host_desc, placed_host_texture, placed_layout, texture_at, uav_texture_at,
};
use placed2::{
    gpu_address, heap_properties, map, resource_desc, resource_query, resource_release, unmap,
};
#[cfg(test)]
use twins::twin_format;
pub(crate) use twins::{
    DEPTH_FORMATS, DEPTH_UNORDERED, PLANES, SRGB, TWINS, Twin, depth_and_unordered, family,
    is_typeless, stands_in, twin_plane_resource, twin_resource, view_format,
};

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
#[cfg(test)]
#[path = "resource/depth_twin_tests.rs"]
mod depth_twin_tests;

#[cfg(test)]
#[cfg(test)]
#[path = "resource/texture_at_cache_tests.rs"]
mod texture_at_cache_tests;

#[cfg(test)]
#[cfg(test)]
#[path = "resource/resource_desc1_tests.rs"]
mod resource_desc1_tests;
