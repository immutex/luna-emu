use super::*;

/// `sub_140BC0380(this, size, slot)` as it was.
pub(super) static SLOT_ENSURE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The allocator's recursive critical section, as the image has it: the
/// object, the lock and the unlock.
pub(super) static ALLOCATOR_LOCK_OBJECT: AtomicUsize = AtomicUsize::new(0);
pub(super) static ALLOCATOR_LOCK: AtomicUsize = AtomicUsize::new(0);
pub(super) static ALLOCATOR_UNLOCK: AtomicUsize = AtomicUsize::new(0);
/// The allocator's capacity, watermark and two list heads, and whether the
/// one-shot log of them has run.
pub(super) static RANGE_GLOBALS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
pub(super) static RANGE_LOGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The slot ensure's arguments and result, and the lock's one argument.
pub(super) type SlotEnsureFn = unsafe extern "system" fn(usize, u32, usize) -> usize;
pub(super) type LockFn = unsafe extern "system" fn(usize);

/// Says once what the allocator's globals hold: the node array's capacity,
/// the free-range watermark and the two reserved list heads, and whether the
/// heads are the init's adjacent top pair (values `capacity-2`/`capacity-1`,
/// one apart, as the init at `+0x5BA9270` sets them — the globals themselves
/// sit two bytes apart, `0x908f030`/`0x908f032`). That is what makes the
/// free-node patch's `jbe` exactly the out-of-range half rather than a
/// guess (issue #395, S2 §2.2).
pub(super) fn range_geometry_once() {
    if RANGE_LOGGED.load(Ordering::Relaxed) || RANGE_LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    // SAFETY: the title's four globals in its mapped image, read as the title
    // writes them (a u32 and three u16); this is a diagnostic of values the
    // allocator keeps for the run.
    let (capacity, watermark, head_a, head_b) = unsafe {
        (
            (RANGE_GLOBALS[0].load(Ordering::Relaxed) as *const u32).read_volatile(),
            (RANGE_GLOBALS[1].load(Ordering::Relaxed) as *const u16).read_volatile(),
            (RANGE_GLOBALS[2].load(Ordering::Relaxed) as *const u16).read_volatile(),
            (RANGE_GLOBALS[3].load(Ordering::Relaxed) as *const u16).read_volatile(),
        )
    };
    tracing::info!(
        capacity,
        watermark,
        head_a,
        head_b,
        "hook: range allocator's nodes, watermark, heads (heads adjacent, capacity-2/capacity-1: {})",
        head_a.wrapping_add(1) == head_b
    );
}

/// In place of `sub_140BC0380`: the slot's A and B sizes are read, the four
/// free/alloc helpers are called and the tail call runs as one step under the
/// allocator's own lock, so two workers cannot both pass the size test on one
/// slot and overwrite a live node (issue #395: a list cycle a walker spins on,
/// or a dangling -1 link whose merge writes 20 bytes times 0xFFFFFFFF past the
/// array). The helpers take the same object and it is recursive (the lock at
/// `+0x4B40` counts its owner's re-entries), so their own lock/unlock nest.
unsafe extern "system" fn slot_ensure_locked(this: usize, size: u32, slot: usize) -> usize {
    // SAFETY: the original as the detour stored it (an Acquire load pairing
    // with the Release stores below); lock and unlock are stored with them
    // before the detour is placed and never change.
    let original: SlotEnsureFn = unsafe { luna_loader::original(&SLOT_ENSURE_ORIGINAL) };
    let (lock, unlock) = unsafe {
        (
            std::mem::transmute::<usize, LockFn>(ALLOCATOR_LOCK.load(Ordering::Relaxed)),
            std::mem::transmute::<usize, LockFn>(ALLOCATOR_UNLOCK.load(Ordering::Relaxed)),
        )
    };
    let object = ALLOCATOR_LOCK_OBJECT.load(Ordering::Relaxed);
    range_geometry_once();
    // SAFETY: the allocator's own object and entry points, and the body as it
    // was with its own arguments.
    unsafe {
        lock(object);
        let out = original(this, size, slot);
        unlock(object);
        out
    }
}

/// Wraps the title's 16-bit range allocator's slot ensure in the allocator's
/// own lock and makes its free-node check reject the -1 link, in the image at
/// `base`, if it is a build we have them for
/// (`luna_game::hooks::RangeAllocator`). Without the first, two workers can
/// both pass the slot size test and overwrite a live node: the free lists take
/// a cycle (a walker spins for good) or a link becomes -1 (the merge scales it
/// by the node's 20 bytes and writes far outside the array). Without the
/// second, `is_free_node(-1)` is true and the "mint a node" path hands -1 to
/// that merge. Call before the title runs.
///
/// Ported from Victory-xmem's `crates/victory-loader/src/range_allocator.rs`
/// (upstream PR #466, by vMohammad24, GPL-3.0-or-later; ported 2026-12-06):
/// the same two fixes at the same three RVAs, with `luna_loader::detour`
/// building the relay, the copy of the displaced prologue and the jump back,
/// so no page is written executable and writable at once and no hand-written
/// trampoline is needed.
pub fn range_allocator(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "#395's hang and its -1 crash are not fixed";
    let Some(r) = luna_game::hooks::hooks(blake3_hex).and_then(|h| h.range_allocator.as_ref())
    else {
        tracing::warn!("hook: none for this build (range allocator): {WITHOUT}");
        return;
    };
    // Release stores: the hook's Acquire load of the original (stored by
    // the detour placement below) pairs with these, so all of it is in
    // place before the detour can be reached.
    for (slot, rva) in RANGE_GLOBALS
        .iter()
        .zip([r.capacity, r.watermark, r.head_a, r.head_b])
    {
        slot.store(base + rva, Ordering::Release);
    }
    ALLOCATOR_LOCK_OBJECT.store(base + r.lock_object, Ordering::Release);
    ALLOCATOR_LOCK.store(base + r.lock, Ordering::Release);
    ALLOCATOR_UNLOCK.store(base + r.unlock, Ordering::Release);
    let f = &r.slot_ensure;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`;
    // the entry bytes are whole instructions with no rip-relative operand and
    // no branch into them, and no title code runs yet.
    match unsafe {
        luna_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            slot_ensure_locked as *const () as usize,
            &SLOT_ENSURE_ORIGINAL,
        )
    } {
        Ok(()) => tracing::info!(
            site = format_args!("{:#x}", f.rva),
            "hook: range allocator's slot ensure runs under the allocator's lock (the race between workers is gone)"
        ),
        Err(e) => tracing::warn!(
            "hook: range allocator's slot ensure at title+{:#x} not placed: {e}; {WITHOUT}",
            f.rva
        ),
    }
    let p = &r.is_free_node_head;
    // SAFETY: as above; the patch replaces bytes it compares first with as many.
    match unsafe { luna_loader::patch(base + p.rva, p.old, p.new) } {
        Ok(()) => tracing::info!(
            site = format_args!("{:#x}", p.rva),
            "hook: range allocator's free-node check rejects the -1 link (the merge's wild write is unreachable from there)"
        ),
        Err(e) => tracing::warn!(
            "hook: range allocator's free-node check at title+{:#x} not patched: {e}; {WITHOUT}",
            p.rva
        ),
    }
}
