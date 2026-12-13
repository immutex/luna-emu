use super::streamed::*;
use super::*;

/// `tex_bink_writeback_frame_planes` as it was, and where its player's
/// fields are (`luna_game::hooks::VideoPlanes`).
pub(super) static WRITEBACK: AtomicUsize = AtomicUsize::new(0);
pub(super) static VIDEO_FIELDS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];

/// In place of `tex_bink_writeback_frame_planes(player)`: the function
/// itself (it only writes cache lines back), then, as it decides, the
/// present planes of the set just decoded are told to the texture events
/// (`luna_gpu::texevents::video_written`) with their window-A pointers,
/// or why it did nothing. Wrapped: one argument in rcx, nothing read above
/// its return address; the other argument registers are passed on as they
/// come and `rax` is passed back.
extern "system" fn planes_written_back(player: u64, b: u64, c: u64, d: u64) -> u64 {
    use luna_hle::texevents::VideoSkip;
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { luna_loader::original(&WRITEBACK) };
    let result = original(player, b, c, d);
    let field = |i: usize| VIDEO_FIELDS[i].load(Ordering::Relaxed);
    let [
        no_textures_at,
        state_at,
        playing,
        set_at,
        sets_at,
        set_stride,
        plane_stride,
        sets,
        planes,
    ] = std::array::from_fn(field);
    let p = player as *const u8;
    if p.is_null() {
        return result;
    }
    // SAFETY: the player the title passed, alive through its own call; the
    // offsets are the build's (`VideoPlanes`).
    let (no_textures, state) = unsafe { (p.add(no_textures_at).read(), p.add(state_at).read()) };
    if no_textures != 0 {
        luna_hle::texevents::video_skipped(VideoSkip::NoTextures);
        return result;
    }
    if usize::from(state) != playing {
        luna_hle::texevents::video_skipped(VideoSkip::NotPlaying);
        return result;
    }
    // SAFETY: as above.
    let set = unsafe { p.add(set_at).cast::<u32>().read_unaligned() };
    if set as usize >= sets {
        luna_hle::texevents::video_skipped(VideoSkip::SetIndex);
        return result;
    }
    // The planes a set actually has are few (the build's tables say how
    // many): keep them on the stack up to that many, heap past it.
    const MAX_STACK_PLANES: usize = 8;
    let mut stack = [(0u32, 0usize); MAX_STACK_PLANES];
    let mut heap: Vec<(u32, usize)> = Vec::new();
    let mut present_count = 0usize;
    for plane in 0..planes {
        // SAFETY: as above: the set's planes, 16 bytes each.
        let (buffer, allocate) = unsafe {
            let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
            (
                at.cast::<u64>().read_unaligned(),
                at.add(8).cast::<u32>().read_unaligned(),
            )
        };
        if allocate != 0 && buffer != 0 {
            let entry = (plane as u32, buffer as usize);
            if present_count < MAX_STACK_PLANES {
                stack[present_count] = entry;
            } else {
                if heap.is_empty() {
                    heap.extend_from_slice(&stack);
                }
                heap.push(entry);
            }
            present_count += 1;
        }
    }
    let present: &[(u32, usize)] = if present_count <= MAX_STACK_PLANES {
        &stack[..present_count]
    } else {
        &heap
    };
    luna_hle::texevents::video_written(pager_windows(), player as usize, set, present);
    result
}

/// Detours the video player's write-back of a decoded frame's planes in
/// the image at `base`, if it is a build we have it for and the pager's
/// windows are known (`streamed_final` placed its detours: the plane
/// pointers are window-A addresses): each plane of the set just decoded
/// goes up whole into the host textures at its window-B address
/// (`luna_gpu::texevents`). Call after `streamed_final`, before the
/// title runs.
pub fn video_planes(blake3_hex: &str, base: usize) {
    let Some(v) = luna_game::hooks::hooks(blake3_hex).and_then(|h| h.video_planes) else {
        tracing::warn!(
            "hook: none for this build (video planes): video planes get no statement of their write-back (texture events)"
        );
        return;
    };
    if WINDOW_GLOBALS[0].load(Ordering::Relaxed) == 0 {
        tracing::warn!(
            "hook: tex_bink_writeback_frame_planes not placed: the pager's windows are not known; video \
             planes get no statement of their write-back (texture events)"
        );
        return;
    }
    let fields = [
        v.no_textures_at,
        v.state_at,
        usize::from(v.playing),
        v.set_at,
        v.sets_at,
        v.set_stride,
        v.plane_stride,
        v.sets as usize,
        v.planes as usize,
    ];
    for (slot, value) in VIDEO_FIELDS.iter().zip(fields) {
        slot.store(value, Ordering::Relaxed);
    }
    let f = &v.writeback;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe {
        luna_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            planes_written_back as *const () as usize,
            &WRITEBACK,
        )
    } {
        Ok(()) => tracing::debug!(
            "hook: tex_bink_writeback_frame_planes at title+{:#x} (texture events)",
            f.rva
        ),
        Err(e) => tracing::warn!(
            "hook: tex_bink_writeback_frame_planes at title+{:#x} not placed: {e}; video planes get no \
             statement of their write-back (texture events)",
            f.rva
        ),
    }
}
