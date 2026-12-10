use super::at::*;
use super::entries::*;
use super::loaded::*;
use super::ramp::*;
use super::*;

/// The fills in the table's order, and the title's names for them.
pub(super) const FILLS: [(&str, extern "system" fn() -> u64); 8] = [
    ("tex_cpu_view_fill_rgba8_256x128_q", fill0),
    ("tex_cpu_view_fill_heightmap_bc7_q", fill1),
    ("tex_cpu_view_fill_watersystemheightmap_q", fill2),
    ("tex_cpu_view_fill_efc05bbf_q", fill3),
    ("tex_cpu_view_fill_9eaefcc6_q", fill4),
    ("tex_cpu_view_fill_98d5b7cd_q", fill5),
    ("tex_cpu_view_fill_f8abfe2d_q", fill6),
    ("tex_cpu_view_fill_230beef4_q", fill7),
];

/// `gctx_texture_readback_sync_level_q(texture, level, copy out) -> item`:
/// the item made, the card's work submitted and waited for.
pub(super) fn readback_item(t: &At, texture: u64, level: u32, copy_out: bool) -> usize {
    // SAFETY: the title's function of these arguments.
    unsafe {
        t.call3(
            t.m.calls.readback_sync_level,
            texture,
            u64::from(level),
            u64::from(copy_out),
        ) as usize
    }
}

/// What the title's copy out (`tex_readback_item_copy_out_q` 0x1456E1930,
/// `tex_readback_item_copy_to_q` 0x140979D80) leaves in `item`, with the
/// layer's plain image of the item's level (+0x40) of loaded `handle` in
/// place of the title's detile of the texture's memory: the image in the
/// title's allocation laid out by the item's layout object (its row and
/// slice pitches, as `tex_cpu_detile_copy_q` writes them), +0x18 the image,
/// +0x24 its size, +0x4A (plain image) and +0x49 (copied out: the item
/// frees the image with itself) set. `site` names the reader.
///
/// # Safety
/// `item` is a readback item the title made for the texture of `handle`.
pub(super) unsafe fn give_image(t: &At, item: usize, handle: u64, site: u64) {
    let c = &t.m.calls;
    // SAFETY: by the caller; the title's layout object and functions.
    unsafe {
        if get::<u64>(item + 0x50) != 0 {
            warn(Warn::LoadedCopy, || {
                format!(
                    "readback item {item:#x} of loaded handle {handle:#x} has a GPU copy destination"
                )
            });
        }
        let layout = get::<usize>(item + 0x38);
        if layout == 0 || get::<usize>(layout) != t.g(t.m.globals.layout_vtable) {
            unreached(
                site,
                "a loaded texture's readback item has no layout object of the title's",
            );
        }
        // 0x1456E1941: the plain image's size, layout vt+56.
        let plain_size: extern "system" fn(usize) -> u32 =
            std::mem::transmute(get::<usize>(get::<usize>(layout) + 56));
        let size = plain_size(layout);
        put::<u32>(item + 0x24, size);
        // 0x1456E195A
        let to = t.call1(c.new16, u64::from(size)) as usize;
        if to == 0 {
            unreached(
                site,
                "xmem_new16 gave no memory for a readback item's image",
            );
        }
        // 0x140979D80: in place of the layout's detile (vt+40), the layer's
        // image of the level.
        let level = get::<u32>(item + 0x40);
        let Some(image) = layer::level_image(handle, level) else {
            unreached(
                site,
                "a wind readback's texture has no plain image (the layer's premise line says why)",
            );
        };
        let measures = Measures {
            row: get::<u32>(layout + 32),
            slice: get::<u32>(layout + 36),
            rows: get::<u32>(layout + 40),
            depth: get::<u32>(layout + 44),
        };
        lay_out(
            &image,
            measures,
            to as *mut u8,
            size as usize,
            "a wind readback item",
        );
        // 0x140979DB7
        t.call1(c.item_free_source, item as u64);
        put::<u64>(item + 0x18, to as u64);
        let mut bytes = get::<u32>(item + 0x24);
        if bytes == 0 {
            // 0x140979DE0
            bytes = t.call1(c.plain_size, (item + 8) as u64) as u32;
        }
        put::<u32>(item + 0x24, bytes);
        put::<u8>(item + 0x4A, 1);
        // 0x1456E1966
        put::<u8>(item + 0x49, 1);
    }
}

/// In place of `tex_bc_readback_sync_level0_q(texture) -> cache`
/// 0x1456E1990: the wind's block cache over level 0 of a block-format
/// texture. A loaded texture's item is made with no copy out and given the
/// layer's image of level 0 ([`give_image`]); another's as the title makes
/// it, copied out.
pub(super) extern "system" fn bc_level0(texture: u64) -> u64 {
    let t = at();
    let tex = texture as usize;
    // SAFETY: the title's texture and its allocation of the cache.
    unsafe {
        // 0x1456E199E
        let cache = t.call1(t.m.calls.new16, 0x4508) as usize;
        let handle = loaded_handle(tex);
        // 0x1456E19AE
        let item = readback_item(t, texture, 0, handle.is_none());
        if let Some(handle) = handle
            && item != 0
        {
            give_image(t, item, handle, 0x1_456E_19AE);
        }
        put::<u64>(cache, item as u64);
        // 0x1456E19B6
        if !block_format(get::<u8>(tex + 0x3F)) {
            unreached(
                0x1_456E_1A3C,
                "the wind's level 0 readback of a texture of no block format",
            );
        }
        // 0x1456E19DE: the tags, then the locks.
        std::ptr::write_bytes((cache + 0x4008) as *mut u8, 0xFF, 0x400);
        std::ptr::write_bytes((cache + 0x4408) as *mut u8, 0, 0x100);
        cache as u64
    }
}

/// In place of `tex_wind_entry_level_readbacks_create_q(entry)`
/// 0x1409782F0: an entry's level caches (every level for entry +0xB9 == 1,
/// else level 0), each with its readback item. A loaded texture's items are
/// made with no copy out and given the layer's image of their level
/// ([`give_image`]), where the title's read the texture's memory in place;
/// another's as the title makes them.
pub(super) extern "system" fn wind_levels(entry: u64) -> u64 {
    let t = at();
    let c = &t.m.calls;
    let e = entry as usize;
    // SAFETY: the title's entry, its array {+0xD8 capacity, +0xDC count,
    // +0xE0 items} and texture.
    unsafe {
        let texture = get::<u64>(e + 0xD0);
        if texture == 0 || get::<u32>(e + 0xDC) != 0 {
            return texture;
        }
        // 0x14097831C
        let mut levels = 1u32;
        if get::<u8>(e + 0xB9) == 1 {
            // 0x1409783FB
            levels = u32::from(get::<u8>(texture as usize + 0x42));
            if levels == 0 {
                put::<u32>(e + 0xDC, 0);
                return texture;
            }
        }
        // 0x140978331
        let count = if get::<u32>(e + 0xD8) >= levels {
            0
        } else {
            // 0x140978342
            t.call2(c.array_reserve, (e + 0xD8) as u64, u64::from(levels));
            get::<u32>(e + 0xDC)
        };
        if count != levels {
            // 0x140978371
            let items = get::<usize>(e + 0xE0);
            std::ptr::write_bytes(
                (items + 8 * count as usize) as *mut u8,
                0,
                8 * levels.wrapping_sub(count) as usize,
            );
        }
        put::<u32>(e + 0xDC, levels);
        let handle = loaded_handle(texture as usize);
        for level in 0..levels {
            // 0x140978391
            let cache = t.call1(c.new16, 0x1010) as usize;
            if cache != 0 {
                // 0x1409783AA
                let item = readback_item(t, get::<u64>(e + 0xD0), level, false);
                if let Some(handle) = handle
                    && item != 0
                {
                    give_image(t, item, handle, 0x1_4097_83AA);
                }
                // 0x1409783B1: 256 tags {-1, 0xDEADBEEFDEADBEEF, 0}.
                for i in (0..0x1000).step_by(16) {
                    put::<u32>(cache + i, u32::MAX);
                    put::<u16>(cache + i + 12, 0);
                    put::<u64>(cache + i + 4, 0xDEAD_BEEF_DEAD_BEEF);
                }
                put::<u64>(cache + 0x1008, item as u64);
                put::<u32>(cache + 0x1000, 0x100);
            }
            // 0x1409783E9
            put::<usize>(get::<usize>(e + 0xE0) + 8 * level as usize, cache);
        }
        get::<u64>(e + 0xE0)
    }
}
