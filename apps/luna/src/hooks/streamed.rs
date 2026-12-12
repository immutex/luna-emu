use super::wcheap::*;
use super::*;

/// The title's functions as they were, for the detours below, and where
/// its globals for the pager's windows are.
pub(super) static RELEASE: AtomicUsize = AtomicUsize::new(0);
pub(super) static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
pub(super) static VERTEX_FILLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
pub(super) static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// The pager's windows as the title's globals hold them now.
pub(super) fn pager_windows() -> luna_hle::streamed::Windows {
    // SAFETY: the title's globals, eight bytes each, in its mapped image
    // (their addresses were stored before any detour could run).
    let read = |i: usize| unsafe {
        (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile()
    };
    luna_hle::streamed::Windows {
        cpu: read(0),
        size: read(1),
        gpu: read(2),
    }
}

/// The physical chunks of a resource map as the title lays it out: counts
/// of virtual and physical chunks at +0 and +1, chunks of 24 bytes
/// `{source, destination, size}` from +16, the physical ones after the
/// virtual ones; (destination, size) of each.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions, alive
/// for the call.
unsafe fn for_each_physical_chunk(map: *const u8, mut f: impl FnMut(usize, usize)) {
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        for i in virtuals..virtuals + physicals {
            let chunk = map.add(16 + 24 * i).cast::<u64>();
            f(
                chunk.add(1).read_unaligned() as usize,
                chunk.add(2).read_unaligned() as usize,
            );
        }
    }
}

/// In place of `xmem_pager_writeback_ranges_if_unaliased_q(map)`, with the
/// layer's allocator in the pager's place (`luna_gpu::pager`): the map's
/// physical chunks are final. The title's function does nothing else on a
/// console with a GPU, and with the pager's windows one it writes the
/// chunks' cache lines back, which is the console's concern and not the
/// host's. It has no result (what it leaves in the register is the window's
/// address or its loop's counter).
extern "system" fn chunks_placed(map: *const u8) {
    // SAFETY: the map the title passed, alive for this call.
    let mut chunks = Vec::new();
    unsafe {
        for_each_physical_chunk(map, |address, size| chunks.push((address, size)));
    }
    luna_hle::streamed::placed(pager_windows(), chunks);
}

/// In place of `xmem_stream_free_single_chunk_q(address, size,
/// is_physical)`: a physical chunk stops being final, then the function
/// gives it back (from then on it can be handed out again).
extern "system" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: as above, three arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0 {
        luna_hle::streamed::released(
            pager_windows(),
            address as usize,
            size as usize,
            luna_hle::streamed::Release::Chunk,
        );
    }
    original(address, size, is_physical)
}

/// In place of `xmem_resource_map_release_q(manager, map)`: the map's
/// physical chunks that go back other than through
/// `xmem_stream_free_single_chunk_q` (under 0x801 bytes, to the tiny slab;
/// all of a map with a page count at +2) stop being final, then the
/// function releases the map.
extern "system" fn map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_MAP.load(Ordering::Acquire)) };
    // SAFETY: the map the title passed, alive for this call.
    let whole = unsafe { map.add(2).cast::<u16>().read_unaligned() != 0 };
    let windows = pager_windows();
    // SAFETY: as above.
    unsafe {
        for_each_physical_chunk(map, |address, size| {
            if address != 0 && (whole || size < 0x801) {
                luna_hle::streamed::released(
                    windows,
                    address,
                    size,
                    luna_hle::streamed::Release::InMap,
                );
            }
        });
    }
    original(manager, map)
}

/// In place of one of the three functions that write the vertices of a
/// vertex-buffer editor copy (`fn(owner, ...)`): the function itself, then
/// the bytes of the vertex buffer of the copy the owner now shows are final
/// (`luna_gpu::streamed::filled`). The buffer has no resource of the API
/// (bind 9: `gbuf_wants_d3d_resource` is false), so its range is read from
/// the title's buffer object.
pub(super) fn vertex_copy_filled<const N: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; it takes at most four integer
    // arguments and its `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VERTEX_FILLS[N].load(Ordering::Acquire)) };
    let result = original(owner, b, c, d);
    // SAFETY: the owner the title passed, alive for this call: its current
    // copy at +32 (null if none was made), the copy's vertex buffer object
    // at +32 (null if its creation failed), which the copy keeps alive.
    let (memory, len) = unsafe {
        let copy = (owner as *const u8)
            .add(32)
            .cast::<usize>()
            .read_unaligned();
        let buffer = if copy == 0 {
            0
        } else {
            (copy as *const u8).add(32).cast::<usize>().read_unaligned()
        };
        if buffer == 0 {
            (0, 0)
        } else {
            let buffer = resource_at(buffer as *const u8);
            (buffer.memory, buffer.len)
        }
    };
    luna_hle::streamed::filled(pager_windows(), memory, len);
    result
}

extern "system" fn vertex_copy_filled_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<0>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<1>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<2>(owner, b, c, d)
}

/// Detours the streaming pager's placement and releases of chunks in the
/// image at `base`, if it is a build we have them for: what they say makes
/// physical chunks final for the host copies (`luna_gpu::streamed`).
/// Call before the title runs.
pub fn streamed_final(blake3_hex: &str, base: usize) {
    let Some(chunks) = luna_game::hooks::hooks(blake3_hex).and_then(|h| h.streamed) else {
        tracing::warn!("hook: none for this build (streamed chunks): no streamed chunk is final");
        return;
    };
    for (slot, rva) in
        WINDOW_GLOBALS
            .iter()
            .zip([chunks.window_a, chunks.window_size, chunks.window_b])
    {
        slot.store(base + rva, Ordering::Relaxed);
    }
    // The vertex copies' fills: without them a vertex copy's piece keeps
    // the bytes it had when it was made (`luna_gpu::pieces::filled`).
    let fills = [
        (
            "gbuf_vertex_copy_fill_q",
            vertex_copy_filled_0 as *const () as usize,
        ),
        (
            "gbuf_vertex_copy_fill_from_editor_q",
            vertex_copy_filled_1 as *const () as usize,
        ),
        (
            "gbuf_vertex_copy_fill_b_q",
            vertex_copy_filled_2 as *const () as usize,
        ),
    ];
    for (((name, hook), f), original) in fills
        .into_iter()
        .zip(&chunks.vertex_copy_fills)
        .zip(&VERTEX_FILLS)
    {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { luna_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) }
        {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (streamed chunks)", f.rva),
            Err(e) => tracing::warn!(
                "hook: {name} at title+{:#x} not placed: {e}; vertex copies it fills keep the bytes \
                 they were made with (streamed chunks)",
                f.rva
            ),
        }
    }
    // The releases first: a placement detoured without them would leave
    // ranges final after their release.
    let detours = [
        (
            "xmem_stream_free_single_chunk_q",
            &chunks.release,
            chunk_released as *const () as usize,
            &RELEASE,
        ),
        (
            "xmem_resource_map_release_q",
            &chunks.release_map,
            map_released as *const () as usize,
            &RELEASE_MAP,
        ),
    ];
    for (name, f, hook, original) in detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { luna_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) }
        {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (streamed chunks)", f.rva),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; no streamed chunk is final \
                     (streamed chunks)",
                    f.rva
                );
                return;
            }
        }
    }
    let f = &chunks.place;
    // SAFETY: as above; the function is replaced for good (its entry is
    // compared first).
    match unsafe {
        luna_loader::replace(base + f.rva, f.entry, chunks_placed as *const () as usize)
    } {
        Ok(()) => tracing::debug!(
            "hook: xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} replaced (streamed chunks)",
            f.rva
        ),
        Err(e) => {
            tracing::warn!(
                "hook: xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} not replaced: {e}; no \
                 streamed chunk is final (streamed chunks)",
                f.rva
            );
        }
    }
}
