use super::addr::*;
use super::info::*;
use super::layout::*;
use super::mapping::*;
use super::physical1::*;
use super::reservations::*;
use super::workingset::*;
use super::*;

pub(crate) fn module() -> HleModule {
    luna_gpu::regions::mapped_pages_from(mapped_pages);
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

/// The title's releases of memory, to forget its reservations as they go
/// (see [`title_virtual_free`]).
pub(crate) fn release_module() -> HleModule {
    HleModule {
        name: "xmem release",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![crate::HleExport {
            name: "VirtualFree",
            address: title_virtual_free as *const () as usize,
        }],
    }
}
