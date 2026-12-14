//! Stubs for imports nobody implements yet.
//!
//! Each unresolved import gets 32 bytes of generated code:
//!
//! ```text
//! mov rcx, <&'static ImportSite>   ; 48 B9 imm64
//! mov rax, <unimplemented_import>  ; 48 B8 imm64
//! jmp rax                          ; FF E0
//! ```
//!
//! The jump keeps the title's return address on the stack, so the handler
//! returns straight to the caller. Bring-up then shows exactly which API to
//! implement next, rather than failing at load time.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};
use windows_sys::Win32::System::Diagnostics::Debug::{
    DebugBreak, FlushInstructionCache, IsDebuggerPresent,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// What an unimplemented import does when called.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnimplementedPolicy {
    /// Log, break into an attached debugger, then abort. The default:
    /// silently continuing usually crashes later and further from the cause.
    #[default]
    Trap,
    /// Log once per import and return 0. Useful to push through bring-up.
    ReturnZero,
}

/// Identifies one unresolved import. Leaked: lives as long as the process.
#[derive(Debug)]
pub struct ImportSite {
    pub dll: String,
    pub symbol: String,
    pub policy: UnimplementedPolicy,
    pub calls: AtomicU64,
}

extern "system" fn unimplemented_import(site: &'static ImportSite) -> u64 {
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    match site.policy {
        UnimplementedPolicy::ReturnZero => {
            if previous == 0 {
                tracing::warn!(dll = %site.dll, symbol = %site.symbol, "unimplemented import: called, returning 0");
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(dll = %site.dll, symbol = %site.symbol, "unimplemented import: called");
            // Into the crash log too: `abort` ends the process without
            // running the handlers that write it.
            let (dll, symbol) = (&site.dll, &site.symbol);
            let text = format!("larp: unimplemented import {dll}!{symbol} called");
            crate::log_crash(&text);
            // SAFETY: plain Win32 calls without preconditions.
            unsafe {
                if IsDebuggerPresent() != 0 {
                    DebugBreak();
                }
            }
            std::process::abort();
        }
    }
}

const THUNK_SIZE: usize = 32;

/// Executable memory holding one stub per unresolved import.
pub(crate) struct ThunkBlock {
    base: *mut u8,
    len: usize,
    used: usize,
}

impl ThunkBlock {
    /// Reserves room for `count` stubs (writable until [`Self::seal`]).
    pub(crate) fn new(count: usize) -> Result<Self> {
        let len = (count.max(1) * THUNK_SIZE).next_multiple_of(4096);
        // SAFETY: fresh anonymous allocation; no existing memory is touched.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u8;
        if base.is_null() {
            bail!(
                "VirtualAlloc for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(ThunkBlock { base, len, used: 0 })
    }

    /// Emits a stub for `site` and returns its address.
    pub(crate) fn emit(&mut self, site: &'static ImportSite) -> Result<usize> {
        if self.used + THUNK_SIZE > self.len {
            bail!("import stub block is full");
        }
        let handler = unimplemented_import as extern "system" fn(&'static ImportSite) -> u64;
        let code = mov_jmp_stub::<THUNK_SIZE>(
            [0x48, 0xB9],
            site as *const ImportSite as u64,
            handler as *const () as u64,
        );
        // SAFETY: `used + THUNK_SIZE <= len`, and the block is still writable.
        let at = unsafe {
            let at = self.base.add(self.used);
            std::ptr::copy_nonoverlapping(code.as_ptr(), at, THUNK_SIZE);
            at
        };
        self.used += THUNK_SIZE;
        Ok(at as usize)
    }

    /// Makes the block read+execute. The block is intentionally leaked:
    /// title code may hold these addresses for the life of the process.
    pub(crate) fn seal(self) -> Result<()> {
        let mut old = 0;
        // SAFETY: `base..base+len` is the allocation made in `new`.
        let ok = unsafe { VirtualProtect(self.base as _, self.len, PAGE_EXECUTE_READ, &mut old) };
        if ok == 0 {
            bail!(
                "VirtualProtect for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: flushing our own process's instruction cache for our own block.
        unsafe { FlushInstructionCache(GetCurrentProcess(), self.base as _, self.len) };
        Ok(())
    }
}

/// Builds an `N`-byte (`N >= 22`) `mov <reg>, imm64; mov rax, imm64; jmp rax`
/// stub padded with `int3` (`0xCC`). `reg_opcode` is `[0x48, 0xB9]` for `rcx`
/// or `[0x49, 0xBB]` for `r11`.
pub(crate) fn mov_jmp_stub<const N: usize>(reg_opcode: [u8; 2], arg: u64, target: u64) -> [u8; N] {
    const { assert!(N >= 22) };
    let mut code = [0xCC_u8; N];
    code[0..2].copy_from_slice(&reg_opcode);
    code[2..10].copy_from_slice(&arg.to_le_bytes());
    code[10..12].copy_from_slice(&[0x48, 0xB8]);
    code[12..20].copy_from_slice(&target.to_le_bytes());
    code[20..22].copy_from_slice(&[0xFF, 0xE0]);
    code
}

#[cfg(test)]
mod tests {
    use super::{THUNK_SIZE, mov_jmp_stub};

    #[test]
    fn mov_jmp_stub_encodes_exact_x64_bytes_for_rcx_and_r11() {
        let rcx =
            mov_jmp_stub::<THUNK_SIZE>([0x48, 0xB9], 0x1122_3344_5566_7788, 0xAABB_CCDD_EEFF_0011);
        assert_eq!(
            &rcx[..24],
            &[
                0x48, 0xB9, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x48, 0xB8, 0x11, 0x00,
                0xFF, 0xEE, 0xDD, 0xCC, 0xBB, 0xAA, 0xFF, 0xE0, 0xCC, 0xCC,
            ]
        );
        assert!(rcx[22..].iter().all(|&b| b == 0xCC));
        let r11 = mov_jmp_stub::<24>([0x49, 0xBB], 1, 2);
        assert_eq!(&r11[0..2], &[0x49, 0xBB]);
        assert_eq!(&r11[10..12], &[0x48, 0xB8]);
        assert_eq!(&r11[20..24], &[0xFF, 0xE0, 0xCC, 0xCC]);
    }
}
