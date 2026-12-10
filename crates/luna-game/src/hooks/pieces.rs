use super::load::*;
use super::*;

/// Streamed buffers on the card as pieces of the layer's buffers
/// (`luna_gpu` `pieces`, `apps/larp` `pieces.rs`): the title functions
/// that give a buffer object its GPU address or read one, replaced whole
/// (each with its first instructions, compared before the replacement's
/// jump is written over them), the loads of +0x18 as a GPU address
/// rewritten to read +0x38, and the title functions, globals and offsets the
/// replacements use.
#[derive(Debug, Clone, Copy)]
pub struct Pieces {
    /// `gbuf_create_resource(buf, init) -> byte`: the buffer's memory (its
    /// own allocation when `init` is null or its +0x10 is 0, with `init`'s
    /// +0 source of +8 bytes copied in), a resource object at its GPU
    /// address for a buffer that wants one, +0x18 the memory, +0x38 the GPU
    /// address or, for bind & 4, a constant-view record made from it.
    pub create: Function,
    /// `tex_lock(lock) -> byte`: points the lock at a texture's or a
    /// buffer's memory (`rage_tex_lock`: +0 the pointer, +8 and +0xC the
    /// pitches, +0x10 the resource to unmap, +0x18 the size, +0x30 the
    /// resource, +0x38 the subresource).
    pub lock: Function,
    /// `gctx_set_root_srv(context, address, size) -> size` and
    /// `cctx_set_root_srv`: store a root shader resource view's address and
    /// size in the recording context.
    pub graphics_root_view: Function,
    pub compute_root_view: Function,
    /// `xmem_bvh_title_geometry_from_drawable_q(out, geometry, opaque,
    /// own_format)`: a 48-byte ray-tracing geometry from a drawable's.
    pub bvh_geometry: Function,
    /// `gbuf_uav_alias_slot_create_q(slot, key, source) -> byte`: an
    /// unordered-access buffer over the compute graph's constants.
    pub uav_alias: Function,
    /// The thirteen `mov rdx, [reg+18h]` that load a buffer's memory as the
    /// address given to a root view setter.
    pub loads: &'static [Load],
    pub calls: PiecesCalls,
    pub globals: PiecesGlobals,
    /// In the graphics context: the root view's address and size, the
    /// dirty byte (bit 0x10), the transient page whose reference the setter
    /// lets go. In the compute context: the address, the size, the dirty
    /// byte.
    pub graphics_address_at: usize,
    pub graphics_size_at: usize,
    pub graphics_dirty_at: usize,
    pub graphics_page_at: usize,
    pub compute_address_at: usize,
    pub compute_size_at: usize,
    pub compute_dirty_at: usize,
}
