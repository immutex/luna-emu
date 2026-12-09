use super::build::*;
use super::passes::*;
use super::pool::*;
use super::record::*;
use super::registry::*;
use super::shown::*;
use super::slabs::*;
use super::*;

/// Positions' counts ([`POS`]): copies written (and of them in their own range again), their
/// triangles, copies refused (no room), copies of a copy, instance arrays written, arrays
/// refused (no room: the top level gets no host structure), and (diagnostics builds, counted
/// on the CPU from the instance descriptions the call read) instances whose bottom level has a
/// copy and instances whose bottom level has a host structure without one.
pub(super) const X_WRITTEN: usize = 0;
pub(super) const X_IN_PLACE: usize = 1;
pub(super) const X_TRIANGLES: usize = 2;
pub(super) const X_REFUSED: usize = 3;
pub(super) const X_COPIED: usize = 4;
pub(super) const X_ARRAYS: usize = 5;
pub(super) const X_ARRAYS_REFUSED: usize = 6;
#[cfg(feature = "diagnostics")]
pub(super) const X_WITH: usize = 7;
#[cfg(feature = "diagnostics")]
pub(super) const X_WITHOUT: usize = 8;
/// Instance arrays made anew at another place for a top level that had one ([`instance_array`]).
pub(super) const X_ARRAYS_MOVED: usize = 9;
pub(super) static POS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The empty top level, built on a list of ours and run now.
pub(super) fn make_empty(
    host: &'static crate::host::Host,
    device: &ID3D12Device5,
) -> Option<ID3D12Resource> {
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs, no descriptions.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let structure = buffer(
        info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "ray tracing structure",
    )?;
    let scratch = buffer(
        info.ScratchDataSizeInBytes.max(256),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "ray tracing scratch",
    )?;
    crate::host::name(&structure, || {
        "host ray tracing: the empty top level".into()
    });
    let list = host.new_list().ok()?;
    let l4 = list.list.cast::<ID3D12GraphicsCommandList4>().ok()?;
    // SAFETY: an open list of ours and live buffers.
    unsafe {
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: structure.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        l4.BuildRaytracingAccelerationStructure(&desc, None);
    }
    list.keep(&scratch);
    list.close();
    host.execute(&[&list]);
    Some(structure)
}

/// A device-local buffer that shaders may write, starting in `state`; `what` it is for, as
/// `crate::host::note_buffer` logs it. Counted as ray tracing's (`crate::hostmem`): every
/// caller is.
#[track_caller]
pub(super) fn buffer(
    size: u64,
    state: D3D12_RESOURCE_STATES,
    what: &'static str,
) -> Option<ID3D12Resource> {
    let host = host()?;
    // A piece of a heap of ours (`crate::heaps`): a build writes its
    // structure and uses its scratch as it likes, and the decoded inputs and
    // instance arrays are written before the build reads them.
    if let Some(made) = crate::heaps::buffer(
        &host.device,
        crate::heaps::Kind::Card,
        crate::hostmem::Pool::RayTracing,
        size.max(256).next_multiple_of(256),
        state,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        crate::host::note_buffer(what, &made, size);
        return Some(made);
    }
    crate::made::at(what, size);
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256).next_multiple_of(256),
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
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    let r = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )
    };
    match r {
        Ok(()) => made.inspect(|b| {
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, b);
            crate::host::note_buffer(what, b, size);
        }),
        Err(e) => {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, size, "host ray tracing: no buffer");
            None
        }
    }
}

// ---- counts ----

pub(super) static TIER: AtomicU64 = AtomicU64::new(0);

pub(super) const C_BUILDS: usize = 0;
pub(super) const C_UPDATES: usize = 1;
pub(super) const C_REHYDRATES: usize = 2;
pub(super) const C_COPIES: usize = 3;
pub(super) const C_UPDATE_WITHOUT: usize = 4;
pub(super) const C_TOPS: usize = 5;
pub(super) const C_FREED: usize = 6;
pub(super) const C_FREED_OTHER: usize = 7;
pub(super) const C_COPY_WITHOUT: usize = 8;
pub(super) const C_NO_MEMORY: usize = 9;
pub(super) const C_NO_LIST: usize = 10;
pub(super) const C_IN_PLACE: usize = 11;
pub(super) const C_DECODED: usize = 12;
/// Geometries of vertex format 16 decoded, and their vertices.
pub(super) const C_POSITIONS: usize = 13;
pub(super) const C_POSITION_VERTICES: usize = 14;
/// The title's build, rehydrate and copy calls.
pub(super) const C_CALL_BUILDS: usize = 15;
pub(super) const C_CALL_REHYDRATES: usize = 16;
pub(super) const C_CALL_COPIES: usize = 17;
/// Copies in the compacting mode made as host compactions, and their bytes before
/// and after; such copies made as clones because the source was built without
/// ALLOW_COMPACTION, or because its compacted size was not read back yet; copies of a mode
/// other than clone and compact (made as clones).
pub(super) const C_COMPACTED: usize = 18;
pub(super) const C_COMPACTED_FROM: usize = 19;
pub(super) const C_COMPACTED_TO: usize = 20;
pub(super) const C_COMPACT_UNFLAGGED: usize = 21;
pub(super) const C_COMPACT_UNREAD: usize = 22;
pub(super) const C_COPY_OTHER_MODE: usize = 23;
/// The title's post-build asks for a compacted size, the ones given (copied into
/// its destination), the ones of a structure built without ALLOW_COMPACTION, the ones whose
/// destination has no copy the title reads back (none, the GPU's own memory, a buffer
/// object's upload); asks of another info type.
pub(super) const C_POST_ASKED: usize = 24;
pub(super) const C_POST_GIVEN: usize = 25;
pub(super) const C_POST_UNFLAGGED: usize = 26;
pub(super) const C_POST_NO_COPY: usize = 27;
pub(super) const C_POST_OTHER_TYPE: usize = 28;
/// Compacted-size asks of a structure built with ALLOW_COMPACTION whose call's
/// post-build buffer could not be made.
pub(super) const C_POST_NO_BUFFER: usize = 29;
/// Geometry transforms put in lists' upload memory at the title's call ([`place_transforms`]).
pub(super) const C_TRANSFORMS: usize = 30;
/// The title's prebuilds answered with the host's sizes, of a bottom level and of a top level;
/// answered by the console library (no host ray tracing); given a stream description.
pub(super) const C_PREBUILD_BOTTOM: usize = 31;
pub(super) const C_PREBUILD_TOP: usize = 32;
pub(super) const C_PREBUILD_CONSOLE: usize = 33;
pub(super) const C_PREBUILD_STREAM: usize = 34;
/// Structures ended with the streamed memory their title address lies in ([`released`]), and
/// of them those that lay in no [`Slab`] (made by no rehydrate: none is expected there);
/// rehydrates at an address where a structure stands ([`rehydrated`]); instances of a top-level
/// build naming a structure ended with its memory (diagnostics builds, [`count_instances`]);
/// [`Slab`]s made and released.
pub(super) const C_ENDED_WITH_MEMORY: usize = 35;
pub(super) const C_ENDED_UNLEASED: usize = 36;
pub(super) const C_REHYDRATE_OVER: usize = 37;
#[cfg(feature = "diagnostics")]
pub(super) const C_NAMED_ENDED: usize = 38;
pub(super) const C_SLABS_MADE: usize = 39;
pub(super) const C_SLABS_RELEASED: usize = 40;
/// The title's structure memory ([`block`], [`freed`]): blocks made as host buffers,
/// released at the title's free, made by the title's own function (no buffer could be made);
/// builds and copies refused because the host's size is larger than the range the title gave
/// them, and because their address is in no range the title handed out of a block of ours;
/// frees of an address that is neither a range the arena handed out nor a block; buffers kept
/// aside for meeting streamed memory's range.
pub(super) const C_BLOCKS_MADE: usize = 41;
pub(super) const C_BLOCKS_RELEASED: usize = 42;
pub(super) const C_BLOCKS_TITLE: usize = 43;
pub(super) const C_LARGER: usize = 44;
pub(super) const C_UNPLACED: usize = 45;
pub(super) const C_FREED_NEITHER: usize = 46;
pub(super) const C_ASIDE: usize = 47;
/// Builds refused for their scratch ([`title_scratch`]): the description names none, the
/// address is in no memory the card owns, the range is smaller than the host's need, the host
/// address is not on 256 bytes.
pub(super) const C_SCRATCH_NONE: usize = 48;
pub(super) const C_SCRATCH_NOT_OWNED: usize = 49;
pub(super) const C_SCRATCH_SHORT: usize = 50;
pub(super) const C_SCRATCH_UNALIGNED: usize = 51;
/// Updates of a structure whose update before left another compacted size than its full
/// build's ([`Structure::resized`]).
pub(super) const C_UPDATE_RESIZED: usize = 52;
/// Refusals of a build by [`Refusal`], from here; then prebuilds answered 0, by [`Refusal`],
/// from [`C_PREBUILD_ZERO`].
pub(super) const C_REFUSED: usize = 53;
/// Structure buffers made before streamed memory's range was reserved that meet it
/// ([`window_opened`]; a total, not a count since the last report).
pub(super) static MET_AT_OPEN: AtomicU64 = AtomicU64::new(0);
pub(super) const C_PREBUILD_ZERO: usize = C_REFUSED + Refusal::ALL.len();
pub(super) static C: [AtomicU64; C_PREBUILD_ZERO + Refusal::ALL.len()] =
    [const { AtomicU64::new(0) }; C_PREBUILD_ZERO + Refusal::ALL.len()];

/// Per program of the site table (`luna_shader::emit::sites::program`): its structure
/// views bound to a host top level, to the empty one, its dispatches dropped before the host
/// side was ready, and its dispatches bound with its walks.
pub(super) const P_BOUND_HOST: usize = 0;
pub(super) const P_BOUND_EMPTY: usize = 1;
pub(super) const P_DROPPED: usize = 2;
pub(super) const P_WALKS_BOUND: usize = 3;
pub(super) static P: [[AtomicU64; 4]; luna_shader::emit::sites::PROGRAMS] =
    [const { [const { AtomicU64::new(0) }; 4] }; luna_shader::emit::sites::PROGRAMS];

/// The same counts (the first three) for each program outside the table whose structure
/// views its replacement declares (`shader_replace`, `<hash>.<stage>.views`), by hash, since
/// the last report.
#[cfg(feature = "diagnostics")]
pub(super) static DECLARED: Mutex<Vec<(String, [u64; 3])>> = Mutex::new(Vec::new());

/// Counts `what` for the program with this hash (as logs name it): in [`P`] if it is in the
/// table, else (diagnostics builds) in [`DECLARED`]: a structure slot outside the table is
/// one a replacement declares.
pub(super) fn count(hash: &str, what: usize) {
    if let Some(k) = u64::from_str_radix(hash, 16)
        .ok()
        .and_then(luna_shader::emit::sites::program)
    {
        P[k][what].fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    if what < 3 {
        let mut d = DECLARED.lock_or_poison();
        match d.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1[what] += 1,
            None => {
                let mut n = [0; 3];
                n[what] = 1;
                d.push((hash.to_owned(), n));
            }
        }
    }
}
/// Bytes of the layer's own scratch (a rehydrate call's builds) of one call, the most.
pub(super) static SCRATCH_MOST: AtomicU64 = AtomicU64::new(0);

/// Why a structure gets no host structure. Those [`header`] and [`describe`] find (a format, a
/// stride, procedural, the layout, a description that cannot be read) are of the description
/// alone, and the prebuild answers 0 for them; the others only a build's buffers show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Refusal {
    VertexFormat,
    IndexFormat,
    /// A stride that is not a multiple of the vertex format's component (the description), or
    /// a buffer's host address that is not on its element's size (the build).
    Alignment,
    /// A vertex, index or instance buffer with no host copy.
    NoCopy,
    Procedural,
    /// Descriptions through an array of pointers.
    Layout,
    /// A description that cannot be read.
    Unreadable,
    /// Vertex format 16 whose header (the 32 bytes before the vertex buffer) is not readable
    /// title memory.
    Header,
}

impl Refusal {
    const ALL: [Refusal; 8] = [
        Refusal::VertexFormat,
        Refusal::IndexFormat,
        Refusal::Alignment,
        Refusal::NoCopy,
        Refusal::Procedural,
        Refusal::Layout,
        Refusal::Unreadable,
        Refusal::Header,
    ];

    #[cfg(feature = "diagnostics")]
    pub(super) fn name(self) -> &'static str {
        match self {
            Refusal::VertexFormat => "vertex format",
            Refusal::IndexFormat => "index format",
            Refusal::Alignment => "alignment",
            Refusal::NoCopy => "no host copy",
            Refusal::Procedural => "procedural",
            Refusal::Layout => "array of pointers",
            Refusal::Unreadable => "unreadable",
            Refusal::Header => "format 16 header",
        }
    }

    pub(super) fn index(self) -> usize {
        Refusal::ALL.iter().position(|r| *r == self).unwrap_or(0)
    }

    /// A build refused.
    pub(super) fn count(self) {
        C[C_REFUSED + self.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// A prebuild answered 0.
    pub(super) fn zero(self) {
        C[C_PREBUILD_ZERO + self.index()].fetch_add(1, Ordering::Relaxed);
    }
}

// ---- the map ----
