use super::reservations::*;
use super::*;

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
pub(super) const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
pub(super) const PAGES_64K_BIT: u32 = 0x40_0000;
pub(super) const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
pub(super) const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
pub(super) const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
pub(super) const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
pub(super) const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// With `MEM_RELEASE`: joins placeholders that lie side by side (not in
/// windows-sys' memory module).
pub(super) const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// Virtual address space reserved below 4 GiB before `D3D12CreateDevice` runs,
/// so AMD's `amdxc64.dll` cannot exhaust the low 4 GiB before the title's
/// `ADDRESS_32BIT` `XMemVirtualAlloc` (185 MiB descriptor heap) runs.
pub(super) static LOW4G_CUSHION: Mutex<Option<usize>> = Mutex::new(None);

/// Reserves a 512 MiB virtual-only (`MEM_RESERVE`, zero commit) cushion below
/// 4 GiB before the host D3D12 device is created. Released automatically if a
/// 32-bit `XMemVirtualAlloc` needs the space.
pub fn reserve_low4g_cushion() {
    let mut slot = LOW4G_CUSHION.lock_or_poison();
    if slot.is_some() {
        return;
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: std::ptr::null_mut(),
        HighestEndingAddress: u32::MAX as usize as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    for mb in [512usize, 384, 256] {
        // SAFETY: reserves virtual address space only (no commit).
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                mb * MIB,
                MEM_RESERVE,
                PAGE_NOACCESS,
                &mut parameter,
                1,
            )
        };
        if !at.is_null() {
            *slot = Some(at as usize);
            tracing::info!(
                at = format_args!("{at:p}"),
                size_mb = mb,
                "xmem: reserved low-4GiB cushion for 32-bit title allocations"
            );
            return;
        }
    }
}

pub(super) fn release_low4g_cushion() -> bool {
    let mut slot = LOW4G_CUSHION.lock_or_poison();
    let Some(at) = slot.take() else {
        return false;
    };
    // SAFETY: address returned by `VirtualAlloc2(..., MEM_RESERVE, ...)` above.
    unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    tracing::info!(
        at = format_args!("{at:#x}"),
        "xmem: released low-4GiB cushion for 32-bit title allocation"
    );
    true
}
