//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(feature = "aftermath")]
#[path = "diag/aftermath.rs"]
mod aftermath;
#[path = "memory/allocators.rs"]
mod allocators;
#[path = "diag/askwhy.rs"]
mod askwhy;
#[path = "device/barriers.rs"]
mod barriers;
#[path = "device/byteviews.rs"]
mod byteviews;
#[path = "memory/cardmem.rs"]
pub mod cardmem;
#[path = "sync/framewaits.rs"]
pub mod framewaits;
#[path = "memory/heaps.rs"]
mod heaps;
#[path = "memory/hostmem.rs"]
mod hostmem;
#[path = "device/made.rs"]
mod made;
mod pix;
#[path = "memory/poolheap.rs"]
mod poolheap;
#[path = "memory/sparse.rs"]
mod sparse;
#[path = "sync/submitzones.rs"]
mod submitzones;
pub mod upload;
pub use upload::{heapfeed, pieces};
pub(crate) use upload::{ownedslab, staging, watch};
mod bufobj;
#[path = "device/bvh.rs"]
pub mod bvh;
#[path = "diag/capture.rs"]
pub mod capture;
#[path = "device/console.rs"]
pub mod console;
#[cfg(feature = "diagnostics")]
#[path = "diag/constcheck.rs"]
mod constcheck;
pub mod copyback;
#[cfg(feature = "diagnostics")]
#[path = "diag/copystat.rs"]
mod copystat;
mod cullfirst;
/// Set once a reported second averaged 3,000+ draws a frame: the heavy scene
/// began (read by cpu report and dstorage's prefetch list).
pub static HEAVY_SCENE_SEEN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
#[path = "upscalers/dlss.rs"]
pub mod dlss;
#[path = "upscalers/dlssfg.rs"]
pub mod dlssfg;
#[path = "upscalers/ffx.rs"]
pub mod ffx;
#[path = "upscalers/fsr.rs"]
pub mod fsr;
#[path = "upscalers/fsrfg.rs"]
mod fsrfg;
#[path = "upscalers/mfg.rs"]
pub mod mfg;
#[path = "upscalers/mip_bias.rs"]
mod mip_bias;
#[path = "upscalers/mvfg.rs"]
mod mvfg;
#[path = "memory/pager.rs"]
pub mod pager;
/// What ends the host's render passes, counted.
#[cfg(feature = "diagnostics")]
#[path = "device/passes.rs"]
mod passes;
#[cfg(feature = "diagnostics")]
#[path = "diag/passrec.rs"]
pub mod passrec;
/// Diagnostics: what each host descriptor shows, and those that show a destroyed object.
#[path = "diag/shows.rs"]
mod shows;
#[path = "upscalers/slfg.rs"]
pub mod slfg;
/// Diagnostics: the slots a material's texture-index table names, by what each names.
#[cfg(feature = "diagnostics")]
#[path = "device/tableslots.rs"]
pub mod tableslots;
/// The diagnostics build's counting allocator, for the binary to wrap its
/// own in.
#[cfg(feature = "diagnostics")]
pub use copystat::Counting;
pub mod descriptors;
pub use descriptors as descriptor;
pub use descriptors::{slotfree, tablefill};
#[path = "diag/cardzones.rs"]
pub mod cardzones;
#[path = "device/device.rs"]
pub mod device;
mod draw;
#[path = "device/dxgi.rs"]
pub mod dxgi;
#[path = "sync/fence.rs"]
pub mod fence;
#[path = "device/fillclose.rs"]
mod fillclose;
#[path = "memory/finals.rs"]
mod finals;
#[path = "device/formatviews.rs"]
mod formatviews;
#[path = "sync/frame.rs"]
pub mod frame;
#[path = "device/halves.rs"]
mod halves;
#[path = "device/hdr.rs"]
pub mod hdr;
mod host;
#[path = "device/hudless.rs"]
pub(crate) mod hudless;
#[path = "device/indirect.rs"]
mod indirect;
pub mod list;
#[cfg(feature = "diagnostics")]
#[path = "diag/loopreport.rs"]
mod loopreport;
#[path = "memory/memory.rs"]
mod memory;
#[cfg(feature = "diagnostics")]
#[path = "device/nullviews.rs"]
mod nullviews;
#[path = "device/nvapi.rs"]
pub mod nvapi;
#[path = "device/object.rs"]
pub mod object;
#[path = "upscalers/output_mode.rs"]
mod output_mode;
pub mod overlay;
pub mod pipeline;
#[path = "device/primitive.rs"]
mod primitive;
#[path = "device/query.rs"]
pub mod query;
#[path = "sync/queue.rs"]
pub mod queue;
#[path = "sync/queues.rs"]
mod queues;
#[path = "upscalers/reflex.rs"]
pub mod reflex;
#[path = "memory/regions.rs"]
pub mod regions;
#[path = "memory/residency.rs"]
mod residency;
#[path = "device/resource.rs"]
pub mod resource;
#[path = "device/root.rs"]
pub mod root;
#[path = "diag/rootsize.rs"]
pub mod rootsize;
#[path = "device/rt.rs"]
mod rt;
#[path = "device/safecopy.rs"]
mod safecopy;
#[path = "device/sampler.rs"]
mod sampler;
mod sessionwatch;
#[path = "shader/shader_cache.rs"]
pub mod shader_cache;
#[path = "shader/shader_replace.rs"]
pub mod shader_replace;
mod shadow;
#[path = "upscalers/sharpen.rs"]
pub mod sharpen;
#[path = "device/signature.rs"]
pub mod signature;
#[cfg(feature = "diagnostics")]
#[path = "diag/skinstat.rs"]
mod skinstat;
pub mod textures;
pub(crate) use textures::heap as texheap;
pub use textures::{events as texevents, mips, streamed};
mod detile_gpu;
#[cfg(feature = "diagnostics")]
#[path = "diag/pickwatch.rs"]
mod pickwatch;
#[path = "device/planes.rs"]
pub mod planes;
#[path = "sync/stall.rs"]
mod stall;
#[path = "device/tdr.rs"]
mod tdr;
#[cfg(feature = "diagnostics")]
#[path = "device/texlevels.rs"]
mod texlevels;
#[path = "device/texture.rs"]
mod texture;
#[path = "device/titleviews.rs"]
mod titleviews;
#[path = "device/vmcalls.rs"]
mod vmcalls;
#[path = "memory/wcdemand.rs"]
pub mod wcdemand;
#[path = "device/wcheap.rs"]
pub mod wcheap;
#[cfg(feature = "diagnostics")]
#[path = "device/writers.rs"]
mod writers;

pub use fence::opt_fence_wait;
pub use host::{
    WindowMessageHandler, alt_enter, dispatch_presenter_message, on_alt_enter, on_every_report,
    on_failure, on_frame_thread, on_presenter_message, on_report, set_borderless,
};
pub use hostmem::title_wc_heap;
pub use output_mode::{set_default_present_cap, set_present_size};
pub use titleviews::title_memory_view;
/// For the runtime's changes of mapping (`luna-hle` xmem): `f`, a call
/// that maps (`unmap` false) or takes away (true) a view of title memory,
/// timed with our own memory-map calls in diagnostics builds.
pub fn mapping_call<T>(unmap: bool, f: impl FnOnce() -> T) -> T {
    let _zone = if unmap {
        luna_tracy::zone!("title memory: unmap a view")
    } else {
        luna_tracy::zone!("title memory: map a view")
    };
    vmcalls::timed(f, |_| {
        if unmap {
            vmcalls::Vm::Unmap
        } else {
            vmcalls::Vm::Map
        }
    })
}
/// The runtime's memory-map calls other than mapping a view into a
/// placeholder and taking one away ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MappingCall {
    /// Splitting a placeholder around a range before mapping a view there,
    /// or joining the placeholders a range lies over.
    Split,
}
/// For the runtime's other memory-map calls: `f`, a call of kind `kind`,
/// timed with our own memory-map calls in diagnostics builds; `ok` says
/// whether it did what it was asked (a split that failed is counted apart).
pub fn mapping_call_of<T>(
    kind: MappingCall,
    f: impl FnOnce() -> T,
    ok: impl FnOnce(&T) -> bool,
) -> T {
    let _zone = match kind {
        MappingCall::Split => luna_tracy::zone!("title memory: split a placeholder"),
    };
    vmcalls::timed(f, |r| match kind {
        MappingCall::Split if ok(r) => vmcalls::Vm::Split,
        MappingCall::Split => vmcalls::Vm::SplitFailed,
    })
}
/// Diagnostics, for the runtime's changes of mapping: counts `n` under
/// `what` (0 scattered mappings, 1 their pages, 2 their runs of addresses
/// that follow one another, 3 pages mapped where they are shown already,
/// 4 placeholder splits not made as the range was known to be one
/// placeholder, 5 of those mappings failing all the same).
pub fn mapping_note(what: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(what, n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}
/// Where a change of title memory's mapping comes from ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingOrigin {
    /// `XMemMapPhysicalPages` called by `XMemMapPhysicalPagesScatter`, page
    /// by page.
    Scatter,
    /// `XMemMapPhysicalPages` called by the title, returning to `at`; the
    /// title's image is at `image` (0 unknown).
    Title { at: usize, image: usize },
}
/// Diagnostics: one change of title memory's mapping from `origin`, mapping
/// (`map`) or clearing `pages` pages.
pub fn mapping_change(origin: MappingOrigin, map: bool, pages: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(origin, map, pages);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (origin, map, pages);
}
pub use watch::{
    ViewShort, kernel_write_begins, kernel_wrote, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_view_again, title_memory_view_call, title_memory_view_cut,
    title_memory_view_short,
};

#[path = "device/hud_layout.rs"]
pub mod hud_layout;
