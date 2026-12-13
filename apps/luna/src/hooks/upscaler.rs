use super::phases::*;
use super::*;

/// The title's upscaler pick as it was, and where its caps are.
pub(super) static PICK_MODE: AtomicUsize = AtomicUsize::new(0);
pub(super) static UPSCALER_CAPS: AtomicUsize = AtomicUsize::new(0);

/// Maps the title's native upscaler mode pick using its capability byte and whether
/// a PC upscaler (DLSS/FSR) is answering in this run.
pub(super) fn map_upscaler_mode(picked: u32, caps: u8, pc_upscaler_answers: bool) -> u32 {
    if pc_upscaler_answers {
        if picked == 6 && caps & 0x40 != 0 {
            7
        } else {
            picked
        }
    } else if picked == 7 {
        6
    } else {
        picked
    }
}

/// In place of `frame_upscaler_pick_mode() -> u32`: the function itself,
/// then where it picked the title's own upscaler (6) on a device that is
/// not a Series S, FidelityFX (7) under the same condition on the caps as
/// its Series S branch (0x40), read after the call (it fills them on first
/// use), while the settings have DLSS or FSR as the title last took them
/// (`luna_gpu::dlss` `answers`). FidelityFX is then answered by that.
/// When no PC upscaler answers (or the settings chose the title's own),
/// a native Series S FidelityFX pick (7) falls back to the title's own
/// TAA2 (6) so the console's un-translatable FSR4 shaders are not invoked.
extern "system" fn upscaler_mode_picked() -> u32 {
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns the mode in eax.
    let original: extern "system" fn() -> u32 = unsafe { luna_loader::original(&PICK_MODE) };
    let picked = original();
    // SAFETY: the title's global, a byte in its mapped image.
    let caps = unsafe { (UPSCALER_CAPS.load(Ordering::Relaxed) as *const u8).read_volatile() };
    let answered = map_upscaler_mode(picked, caps, luna_hle::dlss::answers());
    luna_hle::dlss::mode_picked(picked, answered);
    answered
}

/// The title's viewport records, as addresses ([`camera_source`]).
pub(super) static VIEWPORTS: std::sync::OnceLock<(luna_game::hooks::Viewports, usize, u32)> =
    std::sync::OnceLock::new();

/// The camera of the frame the calling thread draws, from the title's
/// viewport record: the one `pass_postfx_chain_q` takes its upscaler's
/// planes and field of view from, picked as it picks it (by the thread's
/// flags). For frame generation (`luna_gpu::dlssfg`), which checks it
/// against the dispatch.
pub(super) fn camera() -> Option<luna_hle::dlssfg::Camera> {
    let (v, base, tls_index) = VIEWPORTS.get()?;
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
    };
    if array == 0 {
        return None;
    }
    // SAFETY: the thread's TLS array and, if the thread has one, the
    // title's static block in it (the dispatch is recorded by a thread of
    // the title's); the title's globals in its mapped image, the index
    // bounded so that the record read is inside it.
    unsafe {
        let block = ((array + 8 * *tls_index as usize) as *const usize).read();
        if block == 0 {
            return None;
        }
        let flags = ((block + v.thread_flags) as *const u32).read_unaligned();
        let index = ((base + v.index[usize::from(flags & v.thread_mask != 0)]) as *const i32)
            .read_volatile();
        if !(0..16).contains(&index) {
            return None;
        }
        let record = base + v.table + index as usize * v.record;
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [near, far, fov_degrees, aspect] =
            ((record + v.perspective) as *const [f32; 4]).read_volatile();
        Some(luna_hle::dlssfg::Camera {
            matrix,
            near,
            far,
            fov_degrees,
            aspect,
        })
    }
}

/// Gives frame generation the title's camera, if this build's viewport
/// records are known; false if not. Call before the title runs.
pub fn camera_source(blake3_hex: &str, base: usize) -> bool {
    let Some(viewports) = luna_game::hooks::hooks(blake3_hex).and_then(|h| h.viewports) else {
        return false;
    };
    let Some(tls_index) = luna_loader::title_tls_index() else {
        return false;
    };
    let _ = VIEWPORTS.set((viewports, base, tls_index));
    luna_hle::dlssfg::set_camera_source(camera);
    true
}

/// The FidelityFX object's render size as it was.
pub(super) static FSR_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);

/// The frame reset's callback that sets the sizes, as it was.
pub(super) static RESET_SIZES: AtomicUsize = AtomicUsize::new(0);

/// The virtual HUD needs the frame boundary even when no external upscaler
/// is available. Reuse an upscaler-installed hook if one already exists.
pub fn frame_reset_for_hud(base: usize, mode: &luna_game::hooks::UpscalerMode) -> bool {
    if POST_FRAME_TOKEN.load(Ordering::Acquire) == 0 {
        tracing::warn!("HUD frame reset unavailable: render frame hook was not installed");
        return false;
    }
    if RESET_SIZES.load(Ordering::Acquire) != 0 {
        return true;
    }
    let f = &mode.reset_sizes;
    // SAFETY: this verified build's function is patched before title threads start.
    match unsafe {
        luna_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            reset_sizes as *const () as usize,
            &RESET_SIZES,
        )
    } {
        Ok(()) => {
            luna_hle::dlss::reset_hooked(base + mode.reset_request);
            true
        }
        Err(e) => {
            tracing::warn!("HUD frame reset hook at title+{:#x} not placed: {e}", f.rva);
            false
        }
    }
}

/// In place of `frame_reset_cb_output_render_size()`: what the settings ask
/// of the upscaler is taken (`luna_gpu::dlss` `resetting`), then the function
/// itself, which asks the upscaler's pick and render size, as does every
/// callback of the reset after it.
extern "system" fn reset_sizes() {
    luna_hle::dlss::resetting();
    crate::hud_virtual::resetting();
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns nothing.
    let original: extern "system" fn() = unsafe { luna_loader::original(&RESET_SIZES) };
    original()
}

/// In place of `frame_upscaler_fsr_render_size`: the function itself, then
/// a render size of ours over its results. On a device that is not a
/// Series S the function gives the output size, which no state of the
/// title renders at (its own upscaler renders at 0.6667 of the output on
/// both consoles, its Series S branch here too) and whose render targets
/// the title's write-combined heap has no room for.
/// The render size on the path DLSS or FSR answers is the part of the output size
/// the settings ask for, on the title's grid (`luna_gpu::dlss`
/// `render_size`); the title's own on its consoles is 0.6667, DLSS Quality.
extern "system" fn fsr_render_size(
    fsr: usize,
    width: *mut i32,
    height: *mut i32,
    out_width: i32,
    out_height: i32,
) -> i32 {
    type Original = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32;
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was.
    let original: Original = unsafe { luna_loader::original(&FSR_RENDER_SIZE) };
    let result = original(fsr, width, height, out_width, out_height);
    let (w, h) = luna_hle::dlss::render_size(out_width, out_height);
    // SAFETY: the out-pointers the title's function just wrote through.
    unsafe {
        if !width.is_null() {
            width.write(w);
        }
        if !height.is_null() {
            height.write(h);
        }
    }
    result
}

/// The title's own upscaler's render size and resolve size as they were.
static OWN_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);
static OWN_RESOLVE_SIZE: AtomicUsize = AtomicUsize::new(0);
/// Whether both detours are placed: until then (or if one could not be)
/// each passes the title's sizes through, so the render size is never
/// changed without the resolve size.
static OWN_BOTH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The render size last said (width in the high half), so that a line is
/// written only when it changes.
static OWN_SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

type OwnSize = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32;

/// In place of the title's own upscaler's (TAA2) render size: the function
/// itself, which gives two thirds of the output whatever the render scale
/// says, then, where the settings set the render scale, that part of the
/// output size (`luna_gpu::dlss` `own_sizes`).
extern "system" fn own_render_size(
    this: usize,
    width: *mut i32,
    height: *mut i32,
    out_width: i32,
    out_height: i32,
) -> i32 {
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was.
    let original: OwnSize = unsafe { luna_loader::original(&OWN_RENDER_SIZE) };
    let result = original(this, width, height, out_width, out_height);
    if width.is_null() || height.is_null() {
        return result;
    }
    // SAFETY: the two results the title's function has just written, not null.
    let title = unsafe { (width.read(), height.read()) };
    let taken = own_sizes_if_both(out_width, out_height).map(|(render, _)| render);
    if let Some((w, h)) = taken {
        // SAFETY: as above.
        unsafe {
            width.write(w);
            height.write(h);
        }
    }
    let (w, h) = taken.unwrap_or(title);
    let said = (u64::from(w as u32) << 32) | u64::from(h as u32);
    if OWN_SAID.swap(said, Ordering::Relaxed) != said {
        tracing::info!(
            "upscaler: the title's own renders at {w}x{h} of a {out_width}x{out_height} output ({})",
            if taken.is_some() {
                format!(
                    "the render scale set; the title's own would be {}x{}",
                    title.0, title.1
                )
            } else {
                "the title's own scale; set the render scale to change it".to_owned()
            }
        );
    }
    result
}

/// In place of the title's own upscaler's resolve size: the function
/// itself (two thirds of the output on a Series X), then the whole output
/// where the settings set the render scale, as FidelityFX resolves.
extern "system" fn own_resolve_size(
    this: usize,
    width: *mut i32,
    height: *mut i32,
    out_width: i32,
    out_height: i32,
) -> i32 {
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was.
    let original: OwnSize = unsafe { luna_loader::original(&OWN_RESOLVE_SIZE) };
    let result = original(this, width, height, out_width, out_height);
    if width.is_null() || height.is_null() {
        return result;
    }
    if let Some((_, (w, h))) = own_sizes_if_both(out_width, out_height) {
        // SAFETY: the two results the title's function has just written, not null.
        unsafe {
            width.write(w);
            height.write(h);
        }
    }
    result
}

/// The sizes the settings set (`luna_gpu::dlss` `own_sizes`), but only
/// once both detours are placed.
fn own_sizes_if_both(out_width: i32, out_height: i32) -> Option<((i32, i32), (i32, i32))> {
    if !OWN_BOTH.load(Ordering::Acquire) {
        return None;
    }
    luna_hle::dlss::own_sizes(out_width, out_height)
}

/// The first of `fs` whose code in the image at `base` is not the code its
/// detour was written for, if any.
fn first_other_code<'a>(
    base: usize,
    fs: &[&'a luna_game::hooks::Function],
) -> Option<&'a luna_game::hooks::Function> {
    fs.iter().copied().find(|f| {
        // SAFETY: the caller's image is mapped at `base`, and each entry
        // lies in its code.
        unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) != f.entry }
    })
}

/// The first of the FidelityFX path's two entries (its render size and
/// its pick) whose code in the image at `base` is not the code its detour
/// was written for, if any: both are checked before either is placed (or
/// the caps global stored), so a foreign build is refused whole.
fn upscaler_preflight<'a>(
    base: usize,
    mode: &'a luna_game::hooks::UpscalerMode,
) -> Option<&'a luna_game::hooks::Function> {
    first_other_code(base, &[&mode.render_size, &mode.pick])
}

/// Detours the title's own upscaler's render and resolve sizes in the
/// image at `base`, so that a render scale set in the settings counts on
/// that path. Both or neither: both entries are checked before either is
/// placed, and the sizes change only once both are. False if they do not,
/// which leaves the title's sizes. Call before the title runs.
pub fn own_upscaler_sizes(base: usize, mode: &luna_game::hooks::UpscalerMode) -> bool {
    if let Some(f) = first_other_code(base, &[&mode.own_render_size, &mode.own_resolve_size]) {
        tracing::warn!(
            "upscaler: the title's own upscaler's sizes not placed: the code at title+{:#x} is not the code the \
             hook was written for; it renders at two thirds of the output whatever the render scale",
            f.rva
        );
        return false;
    }
    for (f, entry, slot, name) in [
        (
            &mode.own_render_size,
            own_render_size as *const () as usize,
            &OWN_RENDER_SIZE,
            "render size",
        ),
        (
            &mode.own_resolve_size,
            own_resolve_size as *const () as usize,
            &OWN_RESOLVE_SIZE,
            "resolve size",
        ),
    ] {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { luna_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, slot) } {
            Ok(()) => tracing::debug!(
                "hook: the title's own upscaler's {name} at title+{:#x}: the render scale set",
                f.rva
            ),
            Err(e) => {
                // A detour placed before this one passes the sizes through:
                // `OWN_BOTH` stays false.
                tracing::warn!(
                    "upscaler: the title's own upscaler's {name} at title+{:#x} not placed: {e}; it renders at two \
                     thirds of the output whatever the render scale",
                    f.rva
                );
                return false;
            }
        }
    }
    OWN_BOTH.store(true, Ordering::Release);
    true
}

/// Detours only `frame_upscaler_pick_mode` in the image at `base` so that
/// Series S falls back from FidelityFX (7) to the title's own TAA2 (6)
/// when no PC upscaler is active (`LARP_UPSCALER=off` or none ready).
pub fn upscaler_mode_pick_only(base: usize, mode: &luna_game::hooks::UpscalerMode) -> bool {
    if PICK_MODE.load(Ordering::Acquire) != 0 {
        return true;
    }
    if let Some(f) = first_other_code(base, &[&mode.pick]) {
        tracing::warn!(
            "upscaler: frame_upscaler_pick_mode at title+{:#x} not placed: the code there is not the code \
             the hook was written for",
            f.rva
        );
        return false;
    }
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    let f = &mode.pick;
    let entry = upscaler_mode_picked as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { luna_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &PICK_MODE) } {
        Ok(()) => {
            tracing::debug!(
                "hook: frame_upscaler_pick_mode at title+{:#x}: fallback to the title's own upscaler when PC upscalers are off",
                f.rva
            );
            true
        }
        Err(e) => {
            tracing::warn!(
                "upscaler: frame_upscaler_pick_mode at title+{:#x} not placed: {e}",
                f.rva
            );
            false
        }
    }
}

/// Detours the title's upscaler pick in the image at `base` so that the
/// FidelityFX path is taken (`LARP_UPSCALER`), and that path's render size;
/// false if not placed, which leaves the pick as it was. Call before the
/// title runs.
pub fn upscaler_mode(base: usize, mode: &luna_game::hooks::UpscalerMode) -> bool {
    // Both entries preflighted before either is placed or the caps stored:
    // a foreign build is refused whole, never half-detoured.
    if let Some(f) = upscaler_preflight(base, mode) {
        tracing::warn!(
            "upscaler: the code at title+{:#x} is not the code the upscaler hooks were written for; \\
             the FidelityFX path is not taken",
            f.rva
        );
        println!(
            "dlss           not used: the code at title+{:#x} is not the code the upscaler hooks were \\
             written for",
            f.rva
        );
        luna_hle::dlss::not_used("a hook of the title's upscaler was not placed");
        return false;
    }
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    // The render size first: the path is not taken without it.
    let f = &mode.render_size;
    let entry = fsr_render_size as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe {
        luna_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            entry,
            &FSR_RENDER_SIZE,
        )
    } {
        Ok(()) => tracing::debug!(
            "hook: frame_upscaler_fsr_render_size at title+{:#x} (LARP_UPSCALER): the settings' part of the output size",
            f.rva
        ),
        Err(e) => {
            println!(
                "dlss           not used: frame_upscaler_fsr_render_size at title+{:#x} not placed: {e}",
                f.rva
            );
            luna_hle::dlss::not_used("a hook of the title's upscaler was not placed");
            return false;
        }
    }
    let f = &mode.pick;
    let entry = upscaler_mode_picked as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { luna_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &PICK_MODE) } {
        Ok(()) => {
            tracing::debug!(
                "hook: frame_upscaler_pick_mode at title+{:#x} (LARP_UPSCALER): the FidelityFX path, answered by DLSS or FSR",
                f.rva
            );
            // The frame reset last: a change of the settings while the
            // title runs needs it, the start does not.
            let f = &mode.reset_sizes;
            let entry = reset_sizes as *const () as usize;
            // SAFETY: as above.
            match unsafe {
                luna_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &RESET_SIZES)
            } {
                Ok(()) => {
                    luna_hle::dlss::reset_hooked(base + mode.reset_request);
                    tracing::debug!(
                        "hook: frame_reset_cb_output_render_size at title+{:#x} (LARP_UPSCALER): the settings' \
                         upscaler and render size taken at the title's frame reset",
                        f.rva
                    );
                }
                Err(e) => tracing::warn!(
                    "upscaler: frame_reset_cb_output_render_size at title+{:#x} not placed: {e}; a change of upscaler \
                     or its render size waits for the next start",
                    f.rva
                ),
            }
            true
        }
        Err(e) => {
            println!(
                "dlss           not used: frame_upscaler_pick_mode at title+{:#x} not placed: {e}",
                f.rva
            );
            luna_hle::dlss::not_used("a hook of the title's upscaler was not placed");
            false
        }
    }
}

#[cfg(test)]
mod own_size_tests {
    use super::{first_other_code, upscaler_preflight};
    use luna_game::hooks::{Function, UpscalerMode};

    #[test]
    fn own_upscaler_sizes_are_refused_both_when_either_entry_is_other_code() {
        let render = Function {
            rva: 0,
            entry: &[0xC5, 0xFA, 0x10, 0x81, 0x90, 0, 0, 0],
            rip_relative: &[],
        };
        let resolve = Function {
            rva: 8,
            entry: &[0xC5, 0xFA, 0x10, 0x89, 0x94, 0, 0, 0],
            rip_relative: &[],
        };
        let mut image = [0u8; 16];
        image[..8].copy_from_slice(render.entry);
        image[8..].copy_from_slice(resolve.entry);
        let base = image.as_ptr() as usize;
        assert!(first_other_code(base, &[&render, &resolve]).is_none());
        // Only the second differs: the first is not placed either.
        image[8] = 0xCC;
        let base = image.as_ptr() as usize;
        assert_eq!(
            first_other_code(base, &[&render, &resolve]).map(|f| f.rva),
            Some(8)
        );
        image[8] = 0xC5;
        image[0] = 0xCC;
        let base = image.as_ptr() as usize;
        assert_eq!(
            first_other_code(base, &[&render, &resolve]).map(|f| f.rva),
            Some(0)
        );
    }

    /// The full upscaler entry's preflight, in the same style: both the
    /// render size and the pick must carry their expected code, and
    /// either one foreign refuses the pair before anything is placed.
    #[test]
    fn upscaler_preflight_refuses_both_when_either_entry_is_other_code() {
        let entry = |rva| Function {
            rva,
            entry: &[0xC5, 0xFA, 0x10, 0x81, 0x90, 0, 0, 0],
            rip_relative: &[],
        };
        let mode = UpscalerMode {
            pick: entry(16),
            caps: 32,
            render_size: entry(0),
            reset_sizes: entry(24),
            own_render_size: entry(32),
            own_resolve_size: entry(40),
            reset_request: 48,
        };
        let mut image = [0u8; 48];
        for f in [
            &mode.render_size,
            &mode.pick,
            &mode.reset_sizes,
            &mode.own_render_size,
            &mode.own_resolve_size,
        ] {
            image[f.rva..f.rva + f.entry.len()].copy_from_slice(f.entry);
        }
        let base = image.as_ptr() as usize;
        assert!(upscaler_preflight(base, &mode).is_none());
        // Only the pick differs: the pair is refused whole (the render
        // size is not placed either, by the caller's early return).
        image[16] = 0xCC;
        let base = image.as_ptr() as usize;
        assert_eq!(upscaler_preflight(base, &mode).map(|f| f.rva), Some(16));
        image[16] = 0xC5;
        image[0] = 0xCC;
        let base = image.as_ptr() as usize;
        assert_eq!(upscaler_preflight(base, &mode).map(|f| f.rva), Some(0));
    }
}
