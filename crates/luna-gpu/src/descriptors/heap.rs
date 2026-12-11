//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};
use luna_core::LockOrPoison as _;
use luna_core::RwLockOrPoison as _;
use luna_core::retry::{retry_due, retry_now_ms};

#[path = "host.rs"]
pub(crate) mod host;
#[cfg(test)]
#[path = "read_tests.rs"]
mod read_tests;
#[path = "stage.rs"]
pub(crate) mod stage;

/// Offline translation as on a host whose view heap ends in the null slot
/// `null_slot`: the translator gets the two clamps the game sets from its
/// heap (`host::probe_view_limit`), the heap's null slot and the end of the
/// title's slots.
mod dropheap;
mod ended;
mod heapimpl;
mod hostcell;
mod named;
mod placedrec;
mod record;
mod records;
mod rtv;
mod shaderheaps;
mod stripes;
mod tagged;
mod viewimpl2;
mod viewsimpl;
mod viewsmeta;
mod viewtypes;
mod waiting;
mod wordsfor;

pub(crate) use dropheap::increment_size;
#[cfg(any(feature = "diagnostics", test))]
use ended::{ENDED_LOG, ended_from, log_ended};
pub(crate) use ended::{ended_count, ended_in, entry_at, forget, sweep_stale_kept};
pub(crate) use heapimpl::{Heap, heap, live_host_heap, live_kind};
#[cfg(any(feature = "diagnostics", test))]
use hostcell::{HostCell, make_or_retry};
use named::view_at;
#[cfg(feature = "diagnostics")]
pub(crate) use named::{Named, named};
pub(crate) use named::{placed_address, view};
pub(crate) use placedrec::{
    copy, copy_simple, create_placed_uav, create_sampler, create_sampler_x, write_mip_view,
};
pub(crate) use record::{RawSlot, Record, staged_record};
pub(crate) use record::{create_cbv, create_placed_srv, create_srv, create_uav};
#[cfg(feature = "diagnostics")]
pub(crate) use records::{
    EVENT_WRITES, EVENT_WRITES_WAITED, LINGER_REFUSED, READS_RETRIED, RECORDS, REMADE, REMADE_KEPT,
    records_line,
};
pub(crate) use rtv::RtvRecord;
pub(crate) use rtv::{create_dsv, create_rtv};
pub use shaderheaps::view_slot_freed;
pub use shaderheaps::view_slot_freeing;
#[cfg(any(feature = "diagnostics", test))]
use shaderheaps::{SAMPLERS, SHADER_VISIBLE};
pub(crate) use shaderheaps::{
    mirror_now, release_dynamic, remake, shader_slot, structure_address, structure_view_at,
    unmake_shown, view_slot_returning,
};
#[cfg(test)]
pub(crate) use shaderheaps::{test_mirrored_view_heap, test_view_heap};
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use stripes::Writing;
#[cfg(any(feature = "diagnostics", test))]
use stripes::{READ_SPINS, read_words};
pub(crate) use stripes::{read_record, writing};
#[cfg(any(feature = "diagnostics", test))]
use tagged::FUNCTIONS;
pub(crate) use tagged::create_heap;
pub(crate) use tagged::{dsv_record, rtv_record};
use viewsmeta::GENERATIONS;
pub(crate) use viewsmeta::fill_line;
#[cfg(feature = "diagnostics")]
pub(crate) use viewsmeta::shapes_line;
use viewsmeta::{KIND_SHIFT, MIP, PLACED, VIEW_TAG, Views};
#[cfg(any(feature = "diagnostics", test))]
use viewsmeta::{SHAPES, due, fill_text, normalize_placed_desc, shape_of};
pub(crate) use viewtypes::View;
#[cfg(feature = "diagnostics")]
pub(crate) use waiting::makings_line;
use waiting::wait_for;
#[cfg(any(feature = "diagnostics", test))]
use waiting::write_record;
#[cfg(feature = "diagnostics")]
pub(crate) use waiting::{
    COPY_AT_STATEMENT, COPY_AT_WRITE, COPY_LEFT_BY_DRAIN, MAKINGS, PLACED_AT_WRITE,
    PLACED_AT_WRITE_NULL,
};
pub(crate) use waiting::{make_waiting, stated_late, texture_made, waits};
#[cfg(feature = "diagnostics")]
pub(crate) use wordsfor::views_kept;
#[cfg(test)]
mod tests;
pub fn translate_as_host(null_slot: u32) {
    luna_shader::emit::set_view_heap_limit(null_slot);
    luna_shader::emit::set_view_title_limit(host::title_end(null_slot.saturating_add(1)));
}

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}
