use super::info::*;
use super::low4g::*;
use super::physical1::*;
use super::reservations::*;
use super::*;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
pub(super) fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (asked_kind, asked_protect) = (kind, protect);
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            luna_gpu::regions::reserved(
                base as usize,
                size,
                asked_kind,
                flags,
                asked_protect,
                true,
            );
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    // The write-combined heap is committed as the title allocates from it
    // (`luna_gpu::wcdemand`), where its allocator's entries are hooked.
    let on_demand =
        base.is_null() && luna_gpu::wcdemand::on_demand(asked_kind, flags, asked_protect);
    if on_demand {
        kind &= !MEM_COMMIT;
    }
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`luna_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let mut at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    if at.is_null() && constrained && flags & ADDRESS_32BIT != 0 && release_low4g_cushion() {
        // SAFETY: same arguments, retrying into the freshly freed low-4GiB cushion.
        at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                kind,
                protect,
                &mut parameter,
                1,
            )
        };
    }
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(
            base = format_args!("{base:p}"),
            size,
            size_mb = size / MIB,
            asked_kind = format_args!("{asked_kind:#x}"),
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            lowest = format_args!("{lowest:#x}"),
            highest = format_args!("{highest:#x}"),
            %error,
            "XMemVirtualAlloc: failed"
        );
        if base.is_null() && flags & ADDRESS_32BIT != 0 {
            log_low4g_map();
        }
    } else if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc: placed by the host"
        );
    }
    if !at.is_null() {
        luna_gpu::regions::reserved(
            at as usize,
            size,
            asked_kind,
            flags,
            asked_protect,
            !base.is_null(),
        );
        if tracking() && records(kind) {
            record_reservation(at as usize, size);
        }
    }
    if on_demand && !at.is_null() {
        luna_gpu::wcdemand::reserved(at as usize, size, protect);
    }
    // What physical pages are mapped into, for their places
    // (`Physical::wanted`).
    if kind & MEM_RESERVE_PLACEHOLDER != 0 && !at.is_null() {
        physical().reservations.insert(at as usize, size);
    }
    at
}
