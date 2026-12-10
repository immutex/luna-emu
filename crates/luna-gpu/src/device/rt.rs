//! Host ray-tracing structures, the only ones the title's structures are made as.
//!
//! The title builds its structures through `XboxBvhBuilder.dll` ([`crate::bvh`] hooks the
//! calls). The DLL's prebuild, build, rehydrate and copy are not called: the prebuild is
//! answered with the host device's, and each other call is recorded on the host list of the
//! title's list as host D3D12 work in its place:
//!
//! - **prebuild** ([`prebuild`]): the host's sizes of the same inputs, translated as the build
//!   translates them ([`header`], [`describe`]: levels, counts, formats, flags, which buffers
//!   are present; no buffer is read, as D3D12's prebuild reads none). Every size the title has
//!   for a structure and its scratch comes from this call, so its arena, budget and caps count
//!   the host's bytes. Inputs the layer does not build by their description (procedural, a
//!   format or layout it does not take) are answered 0, the title's own word for no
//!   structure: it allocates and builds nothing for them;
//! - **build**: a bottom level from the call's geometry descriptions (vertex and index
//!   buffers from their host copies, each geometry's 3x4 transform as the title's bytes at the
//!   call ([`Job::transforms`]); the console's packed index format 53, as 16-bit indices, and
//!   its quantised vertex format 16 decoded by passes of ours first), a top level from its
//!   instance descriptions with every prebuilt bottom level's title address replaced by its
//!   host structure's (a pass of ours; an instance naming no host structure gets mask 0 and no
//!   structure, and is counted). An update needs the structure it updates; without one it is
//!   a full build, counted. Its scratch is the range of the title's scratch buffer the call
//!   names ([`title_scratch`]);
//! - **rehydrate**: a full build from the call's geometry descriptions (the build does not
//!   read the dehydrated bytes; diagnostics builds count their leaves' opaque bits), with
//!   scratch of the layer's own (the title gives a rehydrate none);
//! - **copy**: a clone of the source's host structure, or a compaction of it (below).
//!
//! **The title's structure memory is the layer's buffers.** Every block of it the title asks
//! for (`xmem_alloc_wc_256_or_break`: its arena's block, each top level's, the cube's and the
//! quad's) is a host buffer in the structures' state (reserved, below), and the title is
//! given its card address ([`block`]); the title's own allocator hands out ranges of the
//! arena's block as offsets from that address. So a structure the title allocates is named
//! by its card address: a build's or a copy's destination is used as it is, inside the block
//! it lies in, and an update is in place. A build or copy is refused, and counted, when the host's size is
//! larger than the range the title gave it (the arena's size entry for a range it handed out,
//! the block's size for a block) or when the address is in no such range ([`range_at`]). The
//! title's free (`xmem_free_bvh`, [`freed`]) of an arena range ends the layer's record of the
//! structure there and lets the arena have it back; of a block, releases the buffer once the
//! submissions in flight have run, and every record in it ends. The title's order (the fills
//! it waits before a free, its barriers) keeps a range from being written while a list that
//! reads what was there may run, as on the console.
//!
//! **Prebuilt structures** (a rehydrate's: the console builder's output inside a drawable's
//! streamed resource) are the one kind named by a title address, an address of streamed
//! memory. Each lies in a range on 256 bytes of a buffer of the layer's that several share
//! ([`Slab`], [`Lease`]); a rehydrate at a mapped address builds into the same range when it
//! is large enough, else into a new one. One ends when the streamed memory its address lies
//! in is taken back ([`released`]), as on the console, where it is bytes of that memory; its
//! range is free again once no top level built while it was alive can name it ([`Lease`]).
//! No buffer of the layer's that holds structures has a card range that meets streamed
//! memory's address range ([`structure_buffer`]), so a name is one kind or the other.
//!
//! The layer's record of a structure ([`Structure`], [`MAP`], by its name) says what it built
//! there: its level and flags (an update and a compaction need them), where the card writes
//! its compacted size, its copy of positions, and the buffer it lies in (held by the lists that
//! use it). Lifetime: a buffer is released only when the title frees it (a block) or its last
//! range goes (a slab), and no top level built from it and no list that used it (until that
//! list is reset) holds it. A top level holds the buffers its bottom levels lie in ([`Holds`]):
//! the arena's block and the slabs.
//!
//! Translated programs that query a structure view (`luna_shader::emit::sites`) are bound
//! the host top level of the view's address ([`structure`]), or an empty top level of ours
//! when none was built there.
//!
//! The title's compacted-size asks are answered from the host structure's own post-build
//! information (emitted into a layer buffer at the build, copied into the title's destination
//! on the same list, which the layer puts back into title memory after the submission), and a
//! compaction copy compacts the host structure to the size in that layer buffer. Without host
//! ray tracing ([`ready`]: no hooks, or a device below tier 1.1) the calls make nothing, the
//! prebuild is the console library's own and the title's memory functions run as they were
//! ([`crate::bvh`]).
//!
//! Each host bottom level also has a copy of its triangles' positions in one pool buffer
//! ([`Range`]), written by a pass of ours ([`TRIANGLES`]) from the inputs its build reads, and
//! each host top level an array of one dword an instance: the pool offset of the copy of the
//! bottom level the instance names, or [`NONE`]. A replacement shader that declares them
//! (`shader_replace`, `positions` in its `.views`) reads both through root UAVs
//! ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
//!
//! **Memory where it is used.** The blocks of the title's structure memory and the positions'
//! pool are named by addresses that must not change, and are used in a small part of their
//! size: each is a reserved buffer whose memory is mapped chunk by chunk where it is used
//! (`crate::sparse`), made whole where that cannot be. What names bytes of one holds the span
//! of those bytes for as long as it does, so a chunk is not unmapped under it: a structure's
//! record ([`Structure`]), the top levels built over it ([`Holds`]), every list that builds into
//! it, copies from or into it, or binds a top level (the list's holds, until its reset), and a
//! view-heap slot that shows a top level ([`Shown`]); a range of the pool, which its holders
//! hold ([`Range`]). A list recorded before a fill's builds and run behind them traces
//! structures it holds no span of ([`structure`] binds the record of the build before): such a
//! list is of the frame of that fill, and the title gives a structure's memory back two fills
//! after its last request at the earliest,
//! so by then it has been submitted, and an unmapping goes behind everything
//! submitted. A chunk mapped again holds anything: every taker writes its bytes before anything
//! reads them (a build, a structure copy, the passes that write a copy of positions or an
//! instance array).

use luna_core::{LockOrPoison as _, RwLockOrPoison as _};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

use crate::askwhy::{Ask, Who};
use crate::host::{HostList, host, transition};
use crate::sparse::{Class, Span, Sparse};

#[path = "rt/build.rs"]
mod build;
#[path = "rt/counters.rs"]
mod counters;
#[path = "rt/passes.rs"]
mod passes;
#[path = "rt/pool.rs"]
mod pool;
#[path = "rt/record.rs"]
mod record;
#[path = "rt/registry.rs"]
mod registry;
#[path = "rt/shown.rs"]
mod shown;
#[path = "rt/slabs.rs"]
mod slabs;

pub(crate) use build::{built, copied, prebuild, rehydrated};
#[cfg(feature = "diagnostics")]
pub(crate) use passes::report;
#[cfg(test)]
use passes::{COPY, DECODE, INSTANCES, POSITIONS, TRIANGLES};
#[cfg(test)]
use pool::{OwnedRange, Range};
pub(crate) use pool::{SLOT_INSTANCES, SLOT_POOL, instances_view, is_positions_slot};
#[cfg(test)]
use registry::live_parts;
pub(crate) use registry::{released, size_copied, structure};
pub(crate) use shown::{counters, heap_structures, pool, show, walks_bound, walks_unbuilt};
pub(crate) use slabs::{block, freed, window_opened};

#[cfg(test)]
mod live_parts_tests {
    use super::live_parts;

    #[test]
    fn live_parts_keeps_entry_arrays_aligned_and_filters_optional_holds() {
        let buffers = [1u8, 2, 3, 4];
        let leases = [10u8];
        let spans = [20u8];
        let ranges = [30u8, 40];
        let items = [
            (
                true,
                0x01,
                0x101,
                99,
                &buffers[0],
                Some(&leases[0]),
                Some(&spans[0]),
                Some(&ranges[0]),
            ),
            (false, 0x10, 0x110, 1, &buffers[1], None, None, None),
            (
                false,
                0x20,
                0x220,
                2,
                &buffers[2],
                Some(&leases[0]),
                None,
                Some(&ranges[0]),
            ),
            (
                false,
                0x30,
                0x330,
                3,
                &buffers[3],
                None,
                Some(&spans[0]),
                Some(&ranges[1]),
            ),
        ];
        let (table, offsets, buffers, leases, spans, ranges) = live_parts(items, 3);
        assert_eq!(table, [0x10, 0x110, 0x20, 0x220, 0x30, 0x330]);
        assert_eq!(offsets, [1, 2, 3]);
        assert_eq!(buffers, [2, 3, 4]);
        assert_eq!(leases, [10]);
        assert_eq!(spans, [20]);
        assert_eq!(ranges, [30, 40]);
    }

    #[test]
    fn triangles_shader_hoists_transform_loads_and_compiles() {
        use super::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile, ID3DBlob, PCSTR, TRIANGLES, s};

        let loop_pos = TRIANGLES
            .find("for (uint t = id.x;")
            .expect("triangle loop present");
        let (before_loop, in_loop) = TRIANGLES.split_at(loop_pos);
        assert!(before_loop.contains("if (transform != 0u && id.x < triangles)"));
        assert_eq!(before_loop.matches("tf.Load4(").count(), 3);
        assert_eq!(in_loop.matches("tf.Load4(").count(), 0);

        // Compile the built-in cs_5_1 shader via D3DCompile to verify syntax and
        // register bindings without needing a GPU device.
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: static source string and entry/target literals live for the call.
        let res = unsafe {
            D3DCompile(
                TRIANGLES.as_ptr().cast(),
                TRIANGLES.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        assert!(res.is_ok(), "TRIANGLES shader failed to compile: {res:?}");
        let blob = code.expect("compiled DXBC blob");
        // SAFETY: valid COM blob returned by D3DCompile.
        assert!(unsafe { blob.GetBufferSize() } > 0);
    }

    #[test]
    fn copy_shader_uses_structured_uav_and_compiles() {
        use super::{COPY, D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile, ID3DBlob, PCSTR, s};

        assert!(COPY.contains("RWStructuredBuffer<uint>"));
        assert!(!COPY.contains("RWByteAddressBuffer"));
        assert!(!COPY.contains(".Load4("));

        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: static source string and entry/target literals live for the call.
        let res = unsafe {
            D3DCompile(
                COPY.as_ptr().cast(),
                COPY.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        assert!(res.is_ok(), "COPY shader failed to compile: {res:?}");
        let blob = code.expect("compiled DXBC blob");
        // SAFETY: valid COM blob returned by D3DCompile.
        assert!(unsafe { blob.GetBufferSize() } > 0);
    }

    #[test]
    fn all_internal_rt_shaders_compile_at_optimization_level3() {
        use super::{
            COPY, D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile, DECODE, ID3DBlob, INSTANCES, PCSTR,
            POSITIONS, TRIANGLES, s,
        };

        for (name, src) in [
            ("DECODE", DECODE),
            ("POSITIONS", POSITIONS),
            ("INSTANCES", INSTANCES),
            ("TRIANGLES", TRIANGLES),
            ("COPY", COPY),
        ] {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: static source strings and entry/target literals live for the call.
            let res = unsafe {
                D3DCompile(
                    src.as_ptr().cast(),
                    src.len(),
                    PCSTR::null(),
                    None,
                    None,
                    s!("main"),
                    s!("cs_5_1"),
                    D3DCOMPILE_OPTIMIZATION_LEVEL3,
                    0,
                    &mut code,
                    Some(&mut errors),
                )
            };
            assert!(res.is_ok(), "{name} failed to compile at O3: {res:?}");
            let blob = code.expect("compiled DXBC blob");
            // SAFETY: valid COM blob returned by D3DCompile.
            assert!(
                unsafe { blob.GetBufferSize() } > 0,
                "{name} produced empty DXBC"
            );
        }
    }

    #[test]
    fn owned_range_tracks_blas_owners_independently_of_arc_refs() {
        use super::{OwnedRange, Range};
        use std::sync::Arc;
        use std::sync::atomic::AtomicU32;

        let r = Arc::new(Range {
            at: 0,
            len: 256,
            triangles: 4,
            array: false,
            span: None,
            blas_owners: AtomicU32::new(0),
        });
        let owner_a = OwnedRange::new_exclusive(r.clone());
        assert!(owner_a.is_exclusive());

        // Extra Arc<Range> refs held by LIVE.ranges, TLAS Structure::ranges, or
        // in-flight HostList holds must NOT prevent exclusive in-place BLAS reuse.
        let _live_ref = r.clone();
        let _tlas_ref = r.clone();
        let _list_ref = r.clone();
        assert_eq!(Arc::strong_count(&r), 5);
        assert!(owner_a.is_exclusive());

        // Sharing with a compacted/cloned sibling BLAS marks both non-exclusive (CoW).
        let owner_b = owner_a.share();
        assert!(!owner_a.is_exclusive());
        assert!(!owner_b.is_exclusive());

        // Once the source BLAS is retired/freed, the compacted BLAS regains exclusivity.
        drop(owner_a);
        assert!(owner_b.is_exclusive());
        drop(owner_b);
        assert_eq!(r.blas_owners.load(std::sync::atomic::Ordering::Acquire), 0);
    }
}
