//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::LockOrPoison as _;
mod addr;
mod info;
mod joins;
mod layout;
mod low4g;
mod mapping;
mod mods;
mod physical1;
mod reservations;
mod workingset;

pub use addr::XMemVirtualAlloc;
pub use info::{BasicInformation, XMemVirtualQuery};
pub use layout::{XMemAlloc, XMemAllocDefault, XMemFree, XMemFreeDefault, XMemIsToolsMemAvailable};
pub use low4g::reserve_low4g_cushion;
pub use mapping::{XMemFreePhysicalPages, XMemMapPhysicalPages, XMemMapPhysicalPagesScatter};
pub(crate) use mods::{module, release_module};
pub use physical1::{XMemAllocatePhysicalPages, alias_pool_pages};
pub(crate) use reservations::report_title_memory;
pub use workingset::{WorkingSet, XMemGetWorkingSetStatistics, XMemTransferMemory};
#[cfg(test)]
mod tests;
use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};
