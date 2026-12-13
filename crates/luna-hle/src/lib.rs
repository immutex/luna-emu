//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

/// Asserts a struct's size and field offsets against the Xbox console ABI.
#[cfg(test)]
macro_rules! assert_layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {{
        assert_eq!(::core::mem::size_of::<$t>(), $size, "size of {}", stringify!($t));
        $(
            assert_eq!(
                ::core::mem::offset_of!($t, $field),
                $offset,
                "{}.{}",
                stringify!($t),
                stringify!($field)
            );
        )*
    }};
}

pub mod benchroute;
pub mod cpureport;
#[path = "input/firstperson.rs"]
pub mod firstperson;
pub mod fov;
mod host;
#[path = "input/mapmouse.rs"]
pub mod mapmouse;
pub mod modules;
#[path = "input/mousehook.rs"]
pub mod mousehook;
pub mod population;
pub mod rainrange;
mod registry;
pub mod runtime;
pub mod screenfx;
pub mod settings;
pub mod spatial_fallback;
pub mod vehicle;
pub mod weather;

pub use host::HostPolicy;
pub use luna_gpu::bvh;
pub use luna_gpu::cardmem;
pub use luna_gpu::cardzones;
pub use luna_gpu::console;
pub use luna_gpu::copyback;
pub use luna_gpu::descriptor::translate_as_host;
pub use luna_gpu::descriptor::view_slot_freed;
pub use luna_gpu::descriptor::view_slot_freeing;
pub use luna_gpu::dlss;
pub use luna_gpu::dlssfg;
pub use luna_gpu::ffx;
pub use luna_gpu::fsr;
pub use luna_gpu::heapfeed;
pub use luna_gpu::mfg;
pub use luna_gpu::mips;
pub use luna_gpu::pager;
pub use luna_gpu::pieces;
pub use luna_gpu::reflex;
pub use luna_gpu::rootsize;
pub use luna_gpu::sharpen;
pub use luna_gpu::slfg;
pub use luna_gpu::slotfree;
pub use luna_gpu::streamed;
pub use luna_gpu::tablefill;
#[cfg(feature = "diagnostics")]
pub use luna_gpu::tableslots;
pub use luna_gpu::texevents;
pub use luna_gpu::title_wc_heap;
pub use luna_gpu::wcdemand;
pub use luna_gpu::wcheap;
pub use luna_gpu::{fence::wait_on_address, opt_fence_wait};
pub use modules::xmem::alias_pool_pages;
pub use registry::{HleExport, HleModule, registry};

use luna_loader::{ImportResolver, Provenance, Resolution};
use luna_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

/// A hook's after stub (`mapmouse`, `vehicle`, `mousehook`) ran on a thread
/// with no call of the hooked function pending: the return address it would
/// put back is lost, so the title cannot go on. Said in the log and the
/// crash log before the process ends (`abort` runs no handler that would
/// write either, and a report of a silent exit has nothing to go on).
pub(crate) fn hook_return_lost(hook: &str) -> ! {
    let text = hook_return_lost_text(hook, std::thread::current().name());
    tracing::error!("{text}");
    luna_loader::log_crash(&text);
    std::process::abort();
}

/// Length in `u16` elements of the NUL-terminated wide string at `ptr`:
/// the one scan every wide-string reader here shared by copy.
///
/// # Safety
/// `ptr` must point to a NUL-terminated wide string valid for reading.
pub(crate) unsafe fn wide_len(ptr: *const u16) -> usize {
    (0..).take_while(|&i| unsafe { *ptr.add(i) } != 0).count()
}

/// Length of the NUL-terminated wide string at `ptr`, reading at most
/// `max` elements: `Some(len)` only when a NUL is found within `max`
/// elements, so a string of exactly `max` characters (no room seen for
/// its NUL) is truncated (`None`), as is a null `ptr`.
///
/// # Safety
/// `ptr` must point to at least `max` readable `u16` elements, or to a
/// NUL-terminated wide string shorter than `max`.
pub(crate) unsafe fn wide_len_upto(ptr: *const u16, max: usize) -> Option<usize> {
    if ptr.is_null() {
        return None;
    }
    (0..max).find(|&i| unsafe { *ptr.add(i) } == 0)
}

fn hook_return_lost_text(hook: &str, thread: Option<&str>) -> String {
    format!(
        "larp: {hook} returned on thread {} with no call of it pending (its return address is lost); ending",
        thread.unwrap_or("?")
    )
}

#[cfg(test)]
mod wide_len_tests {
    #[test]
    fn wide_len_upto_finds_nul_and_treats_cap_as_truncated() {
        let text: Vec<u16> = "abc\0def".encode_utf16().collect();
        // SAFETY: `text` holds the characters and the NUL.
        unsafe {
            assert_eq!(crate::wide_len_upto(text.as_ptr(), 16), Some(3));
            assert_eq!(crate::wide_len_upto(text.as_ptr(), 4), Some(3));
            // Cap == length: no NUL seen within the cap, so truncated.
            assert_eq!(crate::wide_len_upto(text.as_ptr(), 3), None);
            assert_eq!(crate::wide_len_upto(text.as_ptr(), 0), None);
            assert_eq!(crate::wide_len_upto(std::ptr::null(), 16), None);
        }
        let empty = [0u16];
        // SAFETY: one NUL element.
        unsafe { assert_eq!(crate::wide_len_upto(empty.as_ptr(), 1), Some(0)) };
    }
}

#[cfg(test)]
mod hook_return_lost_tests {
    #[test]
    fn the_crash_log_names_the_hook_and_the_thread() {
        let text = super::hook_return_lost_text("the map camera hook", Some("title 7"));
        assert!(
            text.starts_with("larp: the map camera hook returned on thread title 7 "),
            "{text}"
        );
        assert!(super::hook_return_lost_text("x", None).contains("thread ?"));
    }
}
