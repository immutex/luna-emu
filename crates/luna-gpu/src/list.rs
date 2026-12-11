//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::LockOrPoison as _;
use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

mod access;
mod barriers;
mod copies;
mod counts;
mod create;
mod detach;
mod rects;
mod state;
mod tables;
mod vtable;

#[cfg(any(test, feature = "diagnostics"))]
pub(crate) use access::host_list;
#[cfg(feature = "diagnostics")]
pub(crate) use access::host_parts;
#[cfg(test)]
use access::{List, OpenEvents};
pub(crate) use access::{host_lists_of, tables_done, with_recording, with_state, with_state_now};
#[cfg(test)]
use barriers::Barrier;
#[cfg(test)]
use barriers::{LegacyBarrierHost, resolve_legacy_barrier};
pub(crate) use copies::{copy_into_block, uses};
pub(crate) use counts::{ValueWait, take_counts, take_indirect};
#[cfg(test)]
use counts::{
    apply_pix_marker_if, barrier_groups, begin_event, defer_write, end_event, execute_indirect,
    insert_gpu_marker, insert_timing_marker, set_marker,
};
use counts::{count_dispatch, count_draw};
#[cfg(test)]
use create::{close, new_list, record_priority_mode};
pub(crate) use create::{create_list_x, record_priority_line};
pub(crate) use detach::{Detached, cut_list, detach, detach_parts, recycle};
pub(crate) use detach::{create_allocator, create_list};
#[cfg(test)]
use detach::{cut_with, end_at_write_with};
#[cfg(test)]
use rects::{
    DiscardRegion, DiscardStep, Rect, clamp_discard_region, discard_subresource_ranges,
    plan_discard, resolve_clear_uav_from,
};
#[cfg(test)]
use rects::{clear_uav_float, clear_uav_uint, copy_memory, discard_resource};
#[cfg(feature = "diagnostics")]
pub(crate) use rects::{dispatch_x_line, note_dispatch_x};
#[cfg(test)]
use tables::allocate_upload;
#[cfg(test)]
use vtable::{LIST_FUNCTIONS, NEWER_LIST_FUNCTIONS, list_table, newer_slot};
#[cfg(test)]
mod discard_and_uav_tests;
#[cfg(test)]
mod legacy_barrier_tests;
#[cfg(test)]
mod pix_table_tests;

#[cfg(test)]
mod wait_tests;
