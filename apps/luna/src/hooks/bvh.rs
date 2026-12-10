use super::*;

/// `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` as they were.
pub(super) static BVH_ALLOC: AtomicUsize = AtomicUsize::new(0);
pub(super) static BVH_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer's card address
/// (`luna_gpu::bvh::structure_block`), or what the function as it was makes, a block of the
/// write-combined heap.
extern "system" fn bvh_alloc(size: u64) -> u64 {
    luna_hle::bvh::structure_block(size, |size| {
        // SAFETY: the function as it was, which takes the size and returns the address.
        let original: extern "system" fn(u64) -> u64 =
            unsafe { std::mem::transmute(BVH_ALLOC.load(Ordering::Acquire)) };
        original(size)
    })
}

/// In place of `xmem_free_bvh(memory)`: the layer ends what it holds at the address
/// (`luna_gpu::bvh::structure_freed`), then the function as it was gives the memory back
/// unless it was a buffer of the layer's. The function returns nothing (it ends in jumps to
/// the two frees, or returns what a test left in `rax`; the callers read in the database call
/// it for nothing back), so 0 stands for it when it does not run.
extern "system" fn bvh_freed(memory: u64) -> u64 {
    if !luna_hle::bvh::structure_freed(memory) {
        return 0;
    }
    // SAFETY: the function as it was, which takes the address; its `rax` is passed back.
    let original: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(BVH_FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// Detours `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` in the image at `base`, both or
/// neither (both entries compared first), and gives `luna_gpu::bvh` the structure arena's
/// global and the allocation-failure counts. True when both are in place: only then may the
/// builder's imports be hooked (`run.rs` `bvh_builder`), so that the title's structure memory
/// is the layer's buffers exactly when the layer builds the title's structures. Until the
/// imports are hooked the detours run the functions as they were. Call before the title runs.
/// Places a group of detours of the title's functions (`names` with their
/// table entries, hooks and originals) all or none
/// (`luna_loader::detour_all`); whether all are. For a group whose
/// detours do nothing until the caller turns them on (the ray tracing
/// pair, which runs the functions as they were until the builder's imports
/// are hooked): one that could be placed only in part, and not taken out
/// again, is said as an error and the group counts as not placed; the
/// detours left in the title's code pass through.
fn place_all(
    base: usize,
    what: &str,
    group: &[(&str, &luna_game::hooks::Function, usize, &AtomicUsize)],
) -> bool {
    let detours: Vec<luna_loader::Detour<'_>> = group
        .iter()
        .map(|&(_, f, hook, original)| luna_loader::Detour {
            target: base + f.rva,
            displaced: f.entry,
            rip_relative: f.rip_relative,
            hook,
            original,
        })
        .collect();
    // SAFETY: each entry is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { luna_loader::detour_all(&detours) } {
        luna_loader::Placed::All => {
            for (name, f, ..) in group {
                tracing::debug!("hook: {name} at title+{:#x} ({what})", f.rva);
            }
            true
        }
        luna_loader::Placed::None { index, error } => {
            let (name, f, ..) = group[index];
            tracing::warn!(
                "hook: {name} at title+{:#x} not placed: {error}; none of the group is ({what})",
                f.rva
            );
            false
        }
        luna_loader::Placed::Broken {
            index,
            error,
            broken,
        } => {
            let ((name, f, ..), (undone, g, ..)) = (group[index], group[broken]);
            tracing::error!(
                "hook: {name} at title+{:#x} not placed ({error}), and {undone} at title+{:#x}, placed before it, \
                 could not be taken out: it stays in the title's code and runs the function as it was; the group \
                 counts as not placed ({what})",
                f.rva,
                g.rva
            );
            false
        }
    }
}

pub fn bvh_memory(blake3_hex: &str, base: usize) -> bool {
    let hooks = luna_game::hooks::hooks(blake3_hex);
    let (Some(alloc), Some(free), Some(arena)) = (
        hooks.and_then(|h| h.bvh_alloc),
        hooks.and_then(|h| h.bvh_free),
        hooks.and_then(|h| h.bvh_arena),
    ) else {
        tracing::warn!(
            "hook: none for this build (xmem_alloc_wc_256_or_break, xmem_free_bvh, g_mem_bvh_arena_q)"
        );
        return false;
    };
    // Both entries are compared before either is written, and one refused
    // takes the other out again (`place_all`); the arena is given only then.
    let group = [
        (
            "xmem_alloc_wc_256_or_break",
            &alloc,
            bvh_alloc as *const () as usize,
            &BVH_ALLOC,
        ),
        (
            "xmem_free_bvh",
            &free,
            bvh_freed as *const () as usize,
            &BVH_FREE,
        ),
    ];
    if !place_all(base, "host ray tracing", &group) {
        return false;
    }
    luna_hle::bvh::arena_at(
        base + arena,
        hooks.and_then(|h| h.bvh_alloc_fail).map(|rva| base + rva),
    );
    true
}
