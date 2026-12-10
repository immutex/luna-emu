use super::at::*;
use super::entries::*;
use super::layout::*;
use super::loaded::*;
use super::*;

/// The plain images given to the views, kept for the process's life (as
/// the title keeps the address it put in a view; a fill after the title's
/// teardown cleared a view adds one).
pub(super) static VIEW_IMAGES: Mutex<Vec<Box<[u8]>>> = Mutex::new(Vec::new());

/// The fill of view `index` (`luna_game::mips::Mips::fills`), the
/// title's lines: once (the view's address 0 until then), the texture
/// found as the fill finds it, then the layout (+24), the size (+16) and the
/// texels' address (+8, last). A texture whose address is a loaded handle
/// gets a plain image of the level the title's layout names and a layout
/// object of the layer's for it; another (the title's fallback textures)
/// the title's layout and its memory's address.
pub(super) fn fill(index: usize) {
    use luna_game::mips::{ViewLayout, ViewTexture};
    let t = at();
    let f = &t.m.fills[index];
    let view = t.g(f.view);
    let function = 0x1_4000_0000 + f.function.rva as u64;
    // SAFETY: the title's view, globals, getters and texture.
    unsafe {
        if get::<u64>(view + 8) != 0 {
            return;
        }
        let (texture, swizzle_of) = match f.texture {
            ViewTexture::Global(at) => {
                let texture = get::<usize>(t.g(at));
                if texture == 0 {
                    return;
                }
                (texture, texture)
            }
            ViewTexture::Getter { call, thrice: true } => {
                if t.call0(call) == 0 {
                    return;
                }
                let texture = t.call0(call) as usize;
                let other = t.call0(call) as usize;
                if texture == 0 {
                    return;
                }
                (texture, other)
            }
            ViewTexture::Getter {
                call,
                thrice: false,
            } => {
                let texture = t.call0(call) as usize;
                if texture == 0 {
                    return;
                }
                (texture, texture)
            }
        };
        // The layout's entry: 10 more for swizzle mode 9 (+0x40).
        let swizzled = usize::from(get::<u8>(swizzle_of + 0x40) == 9);
        let (width, height) = (get::<u16>(texture + 0x38), get::<u16>(texture + 0x3A));
        let (entry, high) = match f.layout {
            ViewLayout::Fixed(entry) => (entry, height),
            ViewLayout::ByHeight {
                height: h,
                at,
                otherwise,
            } => {
                if height == h {
                    (at, h)
                } else {
                    (otherwise, height)
                }
            }
        };
        let title_layout =
            get::<usize>(t.g(t.m.globals.view_layouts) + 8 * (entry + 10 * swizzled));
        let size = u64::from(high) << 32 | u64::from(width);
        let (layout, texels) = match loaded_handle(texture) {
            Some(handle) => loaded_view(texture, handle, title_layout, function),
            None => (
                title_layout,
                t.call2(
                    t.m.calls.cpu_address_of,
                    get(texture + 0x18),
                    get(texture + 0x20),
                ),
            ),
        };
        put::<usize>(view + 24, layout);
        put::<u64>(view + 16, size);
        put::<u64>(view + 8, texels);
    }
}

/// A view's layout object and texels for a loaded texture: the level the
/// title's layout names (+20; the title makes them all for level 0), the
/// layer's layout of the texture's own description at that level, and the
/// level's plain image laid out by it.
///
/// # Safety
/// The title's texture and its layout object (or 0).
pub(super) unsafe fn loaded_view(
    texture: usize,
    handle: u64,
    title_layout: usize,
    function: u64,
) -> (usize, u64) {
    // SAFETY: by the caller.
    unsafe {
        let level = if title_layout != 0 {
            get::<u32>(title_layout + 20)
        } else {
            warn(Warn::ViewLayout, || {
                format!(
                    "the view filled at {function:#x} has no layout of the title's: level 0 is read"
                )
            });
            0
        };
        // The description block as `xmem_readback_item_alloc_dest_q` makes
        // one: 14 bytes of the description, the CPU kind, level, slice 0,
        // the bind.
        let mut block = Block::<32>::new();
        block.0[..14].copy_from_slice(&get::<[u8; 14]>(texture + 0x38));
        block.0[14] = (get::<u16>(texture + 0x10) & 3) as u8;
        block.u32(16, level);
        block.u32(24, u32::from(get::<u16>(texture + 0xE)));
        let layout = plain_layout(block.at());
        let l = &*(layout as *const PlainLayout);
        let (title_row, title_rows) = if title_layout != 0 {
            (get::<u32>(title_layout + 32), get::<u32>(title_layout + 40))
        } else {
            (l.row, l.rows)
        };
        if (title_row, title_rows) != (l.row, l.rows) {
            let (row, rows) = (l.row, l.rows);
            warn(Warn::ViewLayout, || {
                format!(
                    "the view filled at {function:#x}: the title's layout is for rows of {title_row} bytes, {title_rows} \
                     rows; its texture's level {level} has {row}, {rows}"
                )
            });
        }
        let Some(image) = layer::level_image(handle, level) else {
            unreached(
                function,
                "a CPU sampler view's texture has no plain image (the layer's premise line says why)",
            );
        };
        let mut plain = vec![0u8; l.size as usize].into_boxed_slice();
        lay_out(
            &image,
            l.measures(),
            plain.as_mut_ptr(),
            plain.len(),
            "a CPU sampler view",
        );
        let texels = plain.as_ptr() as u64;
        VIEW_IMAGES.lock_or_poison().push(plain);
        (layout, texels)
    }
}
