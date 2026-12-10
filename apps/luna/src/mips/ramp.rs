use super::at::*;
use super::entries::*;
use super::fill::*;
use super::layout::*;
use super::loaded::*;
use super::*;

/// The colour ramp's plain images, by handle, from the first sample of a
/// texture to its release ([`release`]).
pub(super) static RAMP_IMAGES: LazyLock<std::sync::RwLock<HashMap<u64, Box<[u8]>>>> =
    LazyLock::new(Default::default);

/// The format the colour ramp reads (it leaves any other alone,
/// 0x14077A770): four bytes a texel.
pub(super) const RAMP_FORMAT: u64 = 0x1C;

/// At the call of `tex_cpu_address_of_q(memory, resource)` in
/// `tex_colour_ramp_sample_cpu_q` (0x14077A75D), every sample: the address
/// the ramp adds its layout's offsets to. For a loaded handle, level 0's
/// plain image at the title's row pitch for the format the ramp reads, kept
/// until the texture's release; 0 (the ramp skips the sample, 0x14077A76A)
/// when the layer has none. The ramp's layout objects are all
/// [`ramp_layout`]'s, kept by the texture's size, so a texture with no
/// handle, read at its memory through one of them, is said.
pub(super) extern "system" fn ramp_address(memory: u64, resource: u64) -> u64 {
    let t = at();
    let handle = if resource != 0 {
        // SAFETY: the title's resource object; its address method (vt+0x58).
        unsafe {
            let address: extern "system" fn(u64) -> u64 =
                std::mem::transmute(get::<usize>(get::<usize>(resource as usize) + 0x58));
            address(resource)
        }
    } else {
        memory
    };
    if !layer::is_loaded(handle) {
        warn(Warn::RampTexture, || {
            format!(
                "the colour ramp's texture (memory {memory:#x}, resource {resource:#x}) has no loaded handle: read at its memory through a plain layout"
            )
        });
        // SAFETY: `tex_cpu_address_of_q(memory, resource)`.
        return unsafe { t.call2(t.m.calls.cpu_address_of, memory, resource) };
    }
    if let Some(image) = RAMP_IMAGES.read_or_poison().get(&handle) {
        return image.as_ptr() as u64;
    }
    let Some(image) = layer::level_image(handle, 0) else {
        warn(Warn::RampTexture, || {
            format!(
                "the colour ramp's texture at handle {handle:#x} has no plain image: not sampled"
            )
        });
        return 0;
    };
    // SAFETY: `tex_level_row_pitch_q(width, format, level)`.
    let row =
        unsafe { t.call3(t.m.calls.row_pitch, u64::from(image.width), RAMP_FORMAT, 0) as u32 };
    let m = Measures {
        row,
        slice: row.wrapping_mul(image.rows),
        rows: image.rows,
        depth: 1,
    };
    let mut plain = vec![0u8; m.slice as usize].into_boxed_slice();
    // SAFETY: `plain`'s bytes.
    unsafe {
        lay_out(
            &image,
            m,
            plain.as_mut_ptr(),
            plain.len(),
            "the colour ramp",
        )
    };
    let mut images = RAMP_IMAGES.write_or_poison();
    images.entry(handle).or_insert(plain).as_ptr() as u64
}

/// At the call of `tex_xg_layout_create_q(description block)` in
/// `tex_colour_ramp_sample_cpu_q` (0x14077A876), once per texture size: a
/// layout object for a plain image.
pub(super) extern "system" fn ramp_layout(block: u64) -> u64 {
    // SAFETY: the ramp's description block (0x14077A7FE to 0x14077A873).
    unsafe { plain_layout(block as usize) as u64 }
}

/// The start of a loaded texture's memory as the title placed it
/// (`layer::memory_start`), by handle, for [`rows_from_memory`]: from the
/// first object that reads the texture to the texture's release
/// ([`release`]). Shared, so a release leaves a reader its bytes.
pub(super) static ROWS_MEMORY: LazyLock<std::sync::RwLock<HashMap<u64, std::sync::Arc<[u8]>>>> =
    LazyLock::new(Default::default);

/// The value that ends a row before its length (0x14404D959).
pub(super) const ROW_END: u32 = 0xFFFF_BBFF;

/// The number of rows and words per row encoded in the title's width.
pub(super) fn row_dimensions(width: u16) -> (u32, u32) {
    let shift = 8 - (width & 7);
    (u32::from(width) >> shift, 1 << shift)
}

/// In place of `tex_rows_u32_read_from_memory_q(object)` 0x14404D770: the
/// rows of dwords an archetype extension object keeps ({+0x20 capacity,
/// +0x24 count, +0x28 rows of {count, count, values}}), read once per
/// object from the first texture of its archetype's drawable that has
/// memory and a view of its own. The title reads them at the address in
/// the texture's memory field (+0x18), linearly, with no layout object:
/// `width >> (8 - (width & 7))` rows of `0x100 >> (width & 7)` dwords, each
/// up to the first [`ROW_END`]. A loaded texture's field holds a handle,
/// whose placed bytes are supplied by [`rows_memory`]; any other texture is
/// read where its memory is, as the title does. (A tracked texture's field
/// is 0 on the console too, and the title passes over it.)
pub(super) extern "system" fn rows_from_memory(object: u64) {
    let t = at();
    let c = &t.m.calls;
    let o = object as usize;
    // SAFETY: the title's object, drawable, texture list and textures, as
    // its function reads them; its allocator's memory.
    unsafe {
        // 0x14404D78E
        let archetype = get::<u64>(o + 8);
        if archetype == 0 {
            return;
        }
        let drawable = t.call1(c.archetype_drawable, archetype) as usize;
        if drawable == 0 {
            return;
        }
        // 0x14404D7B1: the drawable's textures, a list ended by 0.
        let mut list = (get::<u64>(get::<usize>(drawable + 0x10) + 0x30) & !7) as usize;
        // 0x14404D7BD: the rows the object has go.
        let had = get::<u32>(o + 0x24) as usize;
        let rows_at = get::<usize>(o + 0x28);
        for e in (0..had).map(|i| rows_at + 16 * i) {
            put::<u32>(e + 4, 0);
            let values = get::<u64>(e + 8);
            if values != 0 {
                t.call1(c.free, values);
            }
            put::<u32>(e, 0);
            put::<u64>(e + 8, 0);
        }
        put::<u32>(o + 0x24, 0);
        if list == 0 {
            return;
        }
        // 0x14404D81C: the first texture with a view other than the default
        // texture's, memory, and a width that gives a row.
        let default = get::<u64>(t.g(t.m.globals.default_view));
        let (tex, rows, row_len) = loop {
            let tex = get::<usize>(list);
            if tex == 0 {
                return;
            }
            list += 8;
            if get::<u64>(tex + 0x28) != default && get::<u64>(tex + 0x18) != 0 {
                let (rows, words) = row_dimensions(get::<u16>(tex + 0x38));
                if rows != 0 {
                    break (tex, rows, words);
                }
            }
        };
        // 0x14404D87B
        if get::<u32>(o + 0x20) < rows {
            // 0x14404D89A: room for the rows.
            let room = t.call2(c.alloc_aligned, 8, u64::from(rows << 4));
            if get::<u32>(o + 0x24) != 0 {
                unreached(0x1_4404_DA28, "the object has rows after they were cleared");
            }
            let old = get::<u64>(o + 0x28);
            if old != 0 {
                t.call1(c.free, old);
            }
            put::<u64>(o + 0x28, room);
            put::<u32>(o + 0x20, rows);
        }
        // 0x14404D8ED
        let rows_at = get::<usize>(o + 0x28);
        if rows_at == 0 {
            unreached(0x1_4404_D8FF, "no memory for the object's rows");
        }
        std::ptr::write_bytes(rows_at as *mut u8, 0, 16 * rows as usize);
        put::<u32>(o + 0x24, rows);
        // The bytes the rows are read from: a loaded texture's from the
        // layer, by its handle.
        let memory = get::<u64>(tex + 0x18);
        let placed = if layer::is_loaded(memory) {
            Some(rows_memory(memory, 4 * rows as usize * row_len as usize))
        } else if layer::is_handle(memory) {
            unreached(
                0x1_4404_D956,
                "the rows' texture is a mip texture, whose memory is a handle",
            )
        } else {
            None
        };
        let mut values = Vec::with_capacity(row_len as usize);
        for row in 0..rows {
            // 0x14404D934: the row's place, by the texture's fields again.
            let at = (u64::from((0x100u32 >> (get::<u8>(tex + 0x38) & 7)).wrapping_mul(row)) << 2)
                as usize;
            values.clear();
            for i in 0..row_len as usize {
                let value = match &placed {
                    Some(bytes) => match bytes.get(at + 4 * i..at + 4 * i + 4) {
                        Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        None => unreached(
                            0x1_4404_D956,
                            "a row read past the end of its loaded texture's memory",
                        ),
                    },
                    None => get::<u32>(get::<usize>(tex + 0x18) + at + 4 * i),
                };
                if value == ROW_END {
                    break;
                }
                values.push(value);
            }
            // 0x14404D975
            let count = values.len() as u32;
            let kept = if count == 0 {
                0
            } else {
                // 0x14404D97D
                let kept = t.call2(c.alloc_aligned, 4, u64::from(count) << 2);
                if kept == 0 {
                    unreached(0x1_4404_DA0A, "no memory for a row's values");
                }
                std::ptr::copy_nonoverlapping(values.as_ptr(), kept as *mut u32, count as usize);
                kept
            };
            // 0x14404D9B4
            let e = get::<usize>(o + 0x28) + 16 * row as usize;
            put::<u32>(e + 4, 0);
            let old = get::<u64>(e + 8);
            if old != 0 {
                t.call1(c.free, old);
            }
            put::<u32>(e, count);
            put::<u32>(e + 4, count);
            put::<u64>(e + 8, kept);
        }
    }
}

/// Use the original row bytes while the texture has never exposed a resource
/// object. Otherwise use the existing reconstruction and its readback cache.
pub(super) fn rows_memory(handle: u64, len: usize) -> std::sync::Arc<[u8]> {
    if let Some(bytes) = layer::placed_row_prefix(handle, len) {
        return bytes;
    }
    if let Some(bytes) = ROWS_MEMORY.read_or_poison().get(&handle)
        && bytes.len() >= len
    {
        return bytes.clone();
    }
    let Some(bytes) = layer::memory_start(handle, len) else {
        unreached(
            0x1_4404_D956,
            "the rows' loaded texture has no memory the layer can rebuild",
        )
    };
    let bytes: std::sync::Arc<[u8]> = bytes.into();
    ROWS_MEMORY.write_or_poison().insert(handle, bytes.clone());
    bytes
}

pub(super) extern "system" fn fill0() -> u64 {
    fill(0);
    0
}
pub(super) extern "system" fn fill1() -> u64 {
    fill(1);
    0
}
pub(super) extern "system" fn fill2() -> u64 {
    fill(2);
    0
}
pub(super) extern "system" fn fill3() -> u64 {
    fill(3);
    0
}
pub(super) extern "system" fn fill4() -> u64 {
    fill(4);
    0
}
pub(super) extern "system" fn fill5() -> u64 {
    fill(5);
    0
}
pub(super) extern "system" fn fill6() -> u64 {
    fill(6);
    0
}
pub(super) extern "system" fn fill7() -> u64 {
    fill(7);
    0
}
