use super::*;

pub(super) static FENCE_WAIT_ORIG: AtomicUsize = AtomicUsize::new(0);
pub(super) static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);
pub(super) static FALLBACKS: AtomicU64 = AtomicU64::new(0);
pub(super) static FAST_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static WAKE_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static TIMEOUT_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// Safety-net `WaitOnAddress` timeout in `fence_wait_detour`. `fence::set()`
/// wakes waiters immediately via `WakeByAddressAll`, so this ceiling only
/// bounds recovery from an unexpected missed wake; 25 ms avoids 1 ms OS timer
/// wakeups on every 16-35 ms GPU-bound frame.
const FENCE_WAIT_TIMEOUT_MS: u32 = 25;

/// Installs the native fence wait on the supported retail build unless disabled via LARP_OPT_FENCE_WAIT=0.
pub fn fence_wait(blake3_hex: &str, base: usize) {
    if !luna_hle::opt_fence_wait() {
        return;
    }
    let Some(hook) = luna_game::hooks::hooks(blake3_hex).and_then(|h| h.fence_wait) else {
        tracing::debug!("hook: fence wait is unavailable for this build");
        return;
    };
    DEFAULT_COMPARE.store(base + hook.default_compare, Ordering::Relaxed);
    let f = hook.wait;
    // SAFETY: this build's entry and signature are known, and the title
    // has not started yet.
    match unsafe {
        luna_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            fence_wait_detour as *const () as usize,
            &FENCE_WAIT_ORIG,
        )
    } {
        Ok(()) => tracing::info!("hook: installed title fence wait"),
        Err(error) => tracing::warn!(%error, "hook: could not install title fence wait"),
    }
}

#[repr(C)]
pub(super) struct FenceDesc {
    pub(super) context: usize,
    pub(super) compare: usize,
}

pub(super) fn fence_reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

extern "system" fn fence_wait_detour(
    obj: *const c_void,
    expected: u64,
    desc: *const FenceDesc,
    mode: u8,
) {
    let fallback = || {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        type Original = extern "system" fn(*const c_void, u64, *const FenceDesc, u8);
        // SAFETY: the installed detour saved the original with this ABI.
        let original: Original =
            unsafe { std::mem::transmute(FENCE_WAIT_ORIG.load(Ordering::Acquire)) };
        original(obj, expected, desc, mode);
    };
    if obj.is_null() || desc.is_null() {
        return fallback();
    }
    // SAFETY: the title passes a live descriptor for this call.
    let desc = unsafe { &*desc };
    if desc.context != 0 || desc.compare != DEFAULT_COMPARE.load(Ordering::Relaxed) {
        return fallback();
    }
    type Address = extern "system" fn(*const c_void) -> u64;
    // SAFETY: the title's live fence object has an address method at slot 12.
    let get_address: Address = unsafe {
        let vtable = *obj.cast::<*const usize>();
        std::mem::transmute(*vtable.add(0x60 / size_of::<usize>()))
    };
    let addr = get_address(obj);
    if addr == 0 || addr & 7 != 0 {
        return fallback();
    }
    // SAFETY: the fence owns this aligned qword throughout the call.
    let value = unsafe { &*(addr as *const AtomicU64) };
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return fallback();
    }
    if fence_reached(observed, expected) {
        FAST_HITS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for _ in 0..64 {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    loop {
        // SAFETY: `addr` is an aligned live fence qword and `observed` is a local u64.
        let woken = unsafe {
            luna_hle::wait_on_address(
                addr as *const c_void,
                (&raw const observed).cast(),
                8,
                FENCE_WAIT_TIMEOUT_MS,
            )
        };
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            let hit = if woken { &WAKE_HITS } else { &TIMEOUT_HITS };
            let hits = hit.fetch_add(1, Ordering::Relaxed) + 1;
            if hits == 1 || (hits >= 64 && hits.is_power_of_two()) || hits.is_multiple_of(4096) {
                tracing::info!(
                    fast_hits = FAST_HITS.load(Ordering::Relaxed),
                    spin_hits = SPIN_HITS.load(Ordering::Relaxed),
                    wake_hits = WAKE_HITS.load(Ordering::Relaxed),
                    timeout_hits = TIMEOUT_HITS.load(Ordering::Relaxed),
                    timeouts = TIMEOUTS.load(Ordering::Relaxed),
                    fallbacks = FALLBACKS.load(Ordering::Relaxed),
                    "hook: title fence wait counters"
                );
            }
            return;
        }
        if !woken {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Patches the title's constant buffer uploads in the image at `base` to
/// allocate on 256 bytes of the transient pool, if it is a build we have
/// them for (`luna_game::hooks::Hooks::constant_alignments`): a table's
/// constant view in the fed graphics heap is then on 256 bytes of its card
/// buffer, and bound where it is with no copy where no heap view reads it
/// (`luna_gpu`'s `draw::table_constants`). Without them such a view is
/// copied into the list's scratch memory there, as any view off 256 bytes
/// is. Call before the title runs.
pub fn constant_uploads(blake3_hex: &str, base: usize) {
    let Some(hooks) =
        luna_game::hooks::hooks(blake3_hex).filter(|h| !h.constant_alignments.is_empty())
    else {
        tracing::warn!(
            "hook: none for this build (constant buffer uploads): tables' constant views are copied"
        );
        return;
    };
    let placed = hooks
        .constant_alignments
        .iter()
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet; `mov r8d, 10h` becomes
        // `mov r8d, 100h`.
        .filter(|&&rva| {
            match unsafe {
                luna_loader::patch(
                    base + rva,
                    &[0x41, 0xB8, 0x10, 0, 0, 0],
                    &[0x41, 0xB8, 0, 1, 0, 0],
                )
            } {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!("hook: constant alignment at title+{rva:#x} not patched: {e}");
                    false
                }
            }
        })
        .count();
    tracing::debug!(
        "hook: {placed} of {} constant buffer uploads allocate on 256 bytes of the transient pool (bound in place)",
        hooks.constant_alignments.len()
    );
}

#[cfg(test)]
mod tests {
    use super::FENCE_WAIT_TIMEOUT_MS;

    #[test]
    fn fence_wait_timeout_avoids_1ms_timer_polling_and_stays_bounded() {
        const {
            assert!(FENCE_WAIT_TIMEOUT_MS >= 16);
            assert!(FENCE_WAIT_TIMEOUT_MS <= 100);
        }
    }
}
