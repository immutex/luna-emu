//! Detours: our code in place of a title function, which stays callable.
//!
//! ```text
//! function:  jmp relay              ; E9 rel32, over its first instructions
//! relay:     jmp [rip+0]; <hook>    ; FF 25 00000000, imm64
//! original:  <the instructions the jump displaced>
//!            jmp [rip+0]; <function + their length>
//! ```
//!
//! The relay and the copy lie in a page of ours within reach of a 32-bit
//! jump of the function (as the TLS thunks do, `crate::tls`); the hook may
//! lie anywhere. Calling `original` runs the function as it was: no
//! register is touched on either way, and from the end of the displaced
//! instructions on the function's frame and unwind data are its own (a
//! stack walk from inside it passes through the hook's frame to the
//! title's caller). The copy itself has no unwind data: a walk of a thread
//! caught in those few instructions reads it as a leaf.
//!
//! The caller names the displaced bytes (whole instructions, five bytes or
//! more, from the disassembly of the one build the hook is for), and they
//! are compared with the image before anything is written, so another build
//! is refused and not broken. A moved instruction needs one thing changed,
//! a RIP-relative displacement, and the caller says where those lie; the
//! end of the instruction holding each displacement (its RIP once executed,
//! trailing immediate bytes included) is found by decoding the displaced
//! bytes here, so a store-with-immediate relocates from its last byte and
//! not from the displacement's end.
//! Relative branches and calls cannot be displaced, nor can instructions
//! another branch of the function jumps to.

use luna_core::LockOrPoison as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// `jmp [rip+0]`, followed by the address.
const JUMP: [u8; 6] = [0xFF, 0x25, 0, 0, 0, 0];
const JUMP_LEN: usize = JUMP.len() + 8;
/// The most bytes a detour displaces: a five-byte jump can end inside an
/// instruction of up to fifteen.
const MAX_DISPLACED: usize = 19;
/// One detour's room in a page: the relay, the copy and the jump back.
const SLOT: usize = (JUMP_LEN + MAX_DISPLACED + JUMP_LEN).next_multiple_of(16);
const PAGE: usize = 0x1000;
/// How far from a function a page of an earlier detour may lie to serve it
/// too. A new page lies within 1 GiB (`crate::tls::near`), and a 32-bit
/// displacement reaches 2 GiB: the rest is for what the displaced
/// instructions address, elsewhere in the function's image.
const REACH: usize = 0x6000_0000;

/// # Safety
/// `slot` holds the function as it was, of type `F` (stored by the detour
/// placement before the hook could be reached).
#[inline(always)]
pub unsafe fn original<F: Copy>(slot: &AtomicUsize) -> F {
    let at = slot.load(Ordering::Acquire);
    debug_assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// Our pages and how much of each is used.
static PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

#[derive(Debug, thiserror::Error)]
pub enum DetourError {
    #[error(
        "a detour displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {0}"
    )]
    Length(usize),
    #[error("a displacement at {0} is not inside the displaced bytes")]
    Displacement(usize),
    #[error("the code at {0:#x} is not the code the hook was written for")]
    OtherCode(usize),
    #[error("no free page near {0:#x}")]
    NoRoom(usize),
    #[error("{0:#x} is out of reach of a 32-bit displacement")]
    Reach(usize),
    #[error("the code at {0:#x} cannot be made writable")]
    Protect(usize),
}

/// Puts `hook` in place of the function at `target`, whose first bytes are
/// `displaced`, and stores in `original` what to call for the function as
/// it was (same signature), before the first call can reach the hook.
/// `rip_relative` holds the offsets in `displaced` of the 32-bit
/// displacements of RIP-relative operands. On an error the function is as
/// it was.
///
/// # Safety
/// `target` is the start of a function in mapped code whose first
/// `displaced.len()` bytes are whole instructions that no branch targets and
/// that hold no relative branch; `hook` has the function's signature and
/// lives as long as the process; no thread is executing those bytes (the
/// write over them is not atomic: detours go in before the title runs).
pub unsafe fn detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    // SAFETY: forwarded from `detour`'s safety contract.
    unsafe { detour_in(&PAGES, target, displaced, rip_relative, hook, original) }
}

/// One detour of a group placed all or none ([`detour_all`]): what
/// [`detour`] takes.
pub struct Detour<'a> {
    pub target: usize,
    pub displaced: &'a [u8],
    pub rip_relative: &'a [usize],
    pub hook: usize,
    pub original: &'a AtomicUsize,
}

/// What became of a group of detours placed all or none.
#[derive(Debug)]
pub enum Placed {
    /// Every detour of the group is in place.
    All,
    /// None is: the group's `index`-th was refused (`error`), before
    /// anything was written when the code is not the code named, else after
    /// every one placed before it was taken out again (its bytes read back
    /// as they were, its `original` 0 again).
    None { index: usize, error: DetourError },
    /// The `index`-th was refused (`error`) and the `broken`-th, placed
    /// before it, could not be taken out: the image holds part of the
    /// group. The title must not run.
    Broken {
        index: usize,
        error: DetourError,
        broken: usize,
    },
}

/// Places every detour of `group` ([`detour`]) or none. Each one's length,
/// displacements and code are checked first, before anything is written;
/// then they are placed in order, and when one is refused all placed
/// before it are taken out, the last first, each read back
/// ([`Placed::Broken`] if one does not read as it was). For detours that
/// only work together.
///
/// The check before the first write ends in the same state the taking out
/// does, so no test tells them apart. What it saves is the moment between:
/// a group that is going to be refused never has a jump written into the
/// title's code and removed again, which taking out cannot undo for a
/// thread that ran it meanwhile.
/// A detour taken out keeps its relay's room in our page (a few dozen
/// bytes, never used again).
///
/// # Safety
/// As [`detour`]'s, for every detour of the group.
pub unsafe fn detour_all(group: &[Detour<'_>]) -> Placed {
    for (index, d) in group.iter().enumerate() {
        // SAFETY: the caller's: each target is mapped code that long.
        if let Err(error) = unsafe { preflight(d) } {
            return Placed::None { index, error };
        }
    }
    // SAFETY: the caller's, for each detour; taking out writes back the
    // bytes compared before.
    let placed = all_or_none(
        group,
        |d| unsafe { detour(d.target, d.displaced, d.rip_relative, d.hook, d.original) },
        |d| unsafe { undetour(d) },
    );
    match placed {
        Ok(()) => Placed::All,
        Err((index, error, None)) => Placed::None { index, error },
        Err((index, error, Some(broken))) => Placed::Broken {
            index,
            error,
            broken,
        },
    }
}

/// What [`detour`] checks before it writes anything.
///
/// # Safety
/// `d.target` is mapped code of `d.displaced.len()` bytes or more.
unsafe fn preflight(d: &Detour<'_>) -> Result<(), DetourError> {
    let len = d.displaced.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    if let Some(&at) = d.rip_relative.iter().find(|&&at| at + 4 > len) {
        return Err(DetourError::Displacement(at));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(d.target as *const u8, len) } != d.displaced {
        return Err(DetourError::OtherCode(d.target));
    }
    Ok(())
}

/// `place` for each of `items` in order; at the first refused, `undo` for
/// each placed before it, the last first. The refused one's place, its
/// error, and the first undo that failed (in the order they ran), if one
/// did.
fn all_or_none<T, E>(
    items: &[T],
    mut place: impl FnMut(&T) -> Result<(), E>,
    mut undo: impl FnMut(&T) -> bool,
) -> Result<(), (usize, E, Option<usize>)> {
    for (index, item) in items.iter().enumerate() {
        if let Err(error) = place(item) {
            let mut broken = None;
            for (done, item) in items[..index].iter().enumerate().rev() {
                if !undo(item) {
                    broken.get_or_insert(done);
                }
            }
            return Err((index, error, broken));
        }
    }
    Ok(())
}

/// Takes the detour `d`, placed, out: its displaced bytes go back over the
/// jump, and its `original` is 0 again. Whether the function's first bytes
/// read as they were.
///
/// # Safety
/// `d` was placed by [`detour`]; no thread is executing its bytes or can
/// reach the hook through them.
unsafe fn undetour(d: &Detour<'_>) -> bool {
    let len = d.displaced.len();
    // SAFETY: the function's first bytes, by contract, made writable for
    // the write and given their protection back.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(d.target as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(d.displaced.as_ptr(), d.target as *mut u8, len);
        VirtualProtect(d.target as *const _, len, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), d.target as *const _, len);
        let whole = std::slice::from_raw_parts(d.target as *const u8, len) == d.displaced;
        if whole {
            d.original.store(0, Ordering::Release);
        }
        whole
    }
}

unsafe fn detour_in(
    pages_pool: &Mutex<Vec<(usize, usize)>>,
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    let len = displaced.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    if let Some(&at) = rip_relative.iter().find(|&&at| at + 4 > len) {
        return Err(DetourError::Displacement(at));
    }
    // RIP after the instruction holding each displacement: its end offset,
    // trailing immediate bytes included (decoding the displaced bytes).
    let mut ends: Vec<usize> = Vec::with_capacity(rip_relative.len());
    for &at in rip_relative {
        let mut decoder =
            iced_x86::Decoder::with_ip(64, displaced, 0, iced_x86::DecoderOptions::NONE);
        let mut upto = 0;
        let end = loop {
            let ins = decoder.decode();
            if ins.is_invalid() || upto >= len {
                return Err(DetourError::Displacement(at));
            }
            if at >= upto && at < upto + ins.len() {
                break upto + ins.len();
            }
            upto += ins.len();
        };
        ends.push(end);
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != displaced {
        return Err(DetourError::OtherCode(target));
    }
    let mut pages = pages_pool.lock_or_poison();
    let serves =
        |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
    let index = match pages.iter().position(serves) {
        Some(index) => index,
        None => {
            let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
            pages.push((page as usize, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let relay = page + used;
    let copy = relay + JUMP_LEN;

    let mut code = Vec::with_capacity(SLOT);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    code.extend_from_slice(displaced);
    for (&at, &end) in rip_relative.iter().zip(&ends) {
        // The operand is where it was; the instruction is not. RIP after the
        // instruction is its end offset, immediate bytes included.
        let field = JUMP_LEN + at;
        let old = i32::from_le_bytes(code[field..field + 4].try_into().expect("four bytes"));
        let aimed = (target + end).wrapping_add_signed(old as isize);
        let new = i32::try_from(aimed as i64 - (copy + end) as i64)
            .map_err(|_| DetourError::Reach(aimed))?;
        code[field..field + 4].copy_from_slice(&new.to_le_bytes());
    }
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&((target + len) as u64).to_le_bytes());
    let jump =
        i32::try_from(relay as i64 - (target + 5) as i64).map_err(|_| DetourError::Reach(relay))?;

    // SAFETY: our page, executable whenever a detour in it can run (other
    // slots of it may be running now); then the function's first bytes, by
    // contract, made writable for the jump and given their protection back.
    unsafe {
        let mut target_old = 0u32;
        if VirtualProtect(
            target as *const _,
            len,
            PAGE_EXECUTE_READWRITE,
            &mut target_old,
        ) == 0
        {
            return Err(DetourError::Protect(target));
        }
        let mut page_old = 0u32;
        if VirtualProtect(
            page as *const _,
            PAGE,
            PAGE_EXECUTE_READWRITE,
            &mut page_old,
        ) == 0
        {
            VirtualProtect(target as *const _, len, target_old, &mut target_old);
            return Err(DetourError::Protect(page));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len());
        VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut page_old);
        FlushInstructionCache(GetCurrentProcess(), relay as *const _, code.len());

        // Commit the relay slot and publish `original` only after both
        // `VirtualProtect` calls succeed, and before patching `target`.
        pages[index].1 = used + SLOT;
        original.store(copy, Ordering::Release);

        let entry = std::slice::from_raw_parts_mut(target as *mut u8, len);
        // The jump, and traps over what is left of the last instruction.
        entry[0] = 0xE9;
        entry[1..5].copy_from_slice(&jump.to_le_bytes());
        entry[5..].fill(0xCC);
        VirtualProtect(target as *const _, len, target_old, &mut target_old);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    tracing::trace!(
        target = format_args!("{target:#x}"),
        relay = format_args!("{relay:#x}"),
        hook = format_args!("{hook:#x}"),
        "detour: placed"
    );
    Ok(())
}

/// The 32-bit displacement that takes a five-byte jump or call at `target`
/// to `hook`: to the hook itself where it is in reach, else to a relay
/// (`jmp [rip+0]; <hook>`) in a page of ours near `target`.
fn reach(target: usize, hook: usize) -> Result<i32, DetourError> {
    let aim = |to: usize| i32::try_from(to as i64 - (target + 5) as i64).ok();
    if let Some(jump) = aim(hook) {
        return Ok(jump);
    }
    let mut pages = PAGES.lock_or_poison();
    let serves =
        |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
    let index = match pages.iter().position(serves) {
        Some(index) => index,
        None => {
            let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
            pages.push((page as usize, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let relay = page + used;
    let jump = aim(relay).ok_or(DetourError::Reach(relay))?;
    let mut code = Vec::with_capacity(JUMP_LEN);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    // SAFETY: our page, executable whenever a detour in it can run.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(DetourError::Protect(page));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len());
        VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut old);
        FlushInstructionCache(GetCurrentProcess(), relay as *const _, code.len());
    }
    pages[index].1 = used + SLOT;
    Ok(jump)
}

/// Puts `hook` in place of the function at `target` for good: the
/// function's entry jumps to the hook (directly, or through a relay in a
/// page of ours when the hook is out of a 32-bit jump's reach) and nothing
/// that can run the function as it was is kept. `entry` names the
/// function's first bytes, compared with the image before anything is
/// written, so another build is refused and not broken. On an error the
/// function is as it was.
///
/// The bytes the jump covers are never run again, so unlike [`detour`]'s
/// they may hold a relative call or branch, or a RIP-relative operand. What
/// is still required: `entry` is whole instructions of five bytes or more
/// (the jump's five, with traps over the rest of the last), no thread is
/// inside them while they are written, and the function is at least as long
/// as the jump.
///
/// # Safety
/// `target` is the start of a function in mapped code, at least five bytes
/// long, whose first bytes are `entry`; `hook` has the function's signature
/// and does all the function did that its callers rely on, and lives as long
/// as the process; no thread is executing those bytes (replacements go in
/// before the title runs).
pub unsafe fn replace(target: usize, entry: &[u8], hook: usize) -> Result<(), DetourError> {
    let len = entry.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != entry {
        return Err(DetourError::OtherCode(target));
    }
    let jump = reach(target, hook)?;
    // SAFETY: the function's first bytes, by contract, made writable for the
    // jump and given their protection back.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(DetourError::Protect(target));
        }
        let bytes = std::slice::from_raw_parts_mut(target as *mut u8, len);
        bytes[0] = 0xE9;
        bytes[1..5].copy_from_slice(&jump.to_le_bytes());
        bytes[5..].fill(0xCC);
        VirtualProtect(target as *const _, len, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    tracing::trace!(
        target = format_args!("{target:#x}"),
        hook = format_args!("{hook:#x}"),
        "replacement: placed"
    );
    Ok(())
}

/// Makes the call at `target` (the five bytes `old`: `E8` and a 32-bit
/// displacement) call `hook` in place of the function it named; the
/// arguments and the return are the instruction's own, so `hook` has the
/// signature of the function it stands in for at this one site. On an error
/// the code is as it was.
///
/// # Safety
/// `target` is a direct call in mapped code whose bytes are `old`; `hook`
/// may be called there and lives as long as the process; no thread is
/// executing those bytes (they go in before the title runs).
pub unsafe fn call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    if old[0] != 0xE8 {
        return Err(DetourError::OtherCode(target));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, 5) } != old {
        return Err(DetourError::OtherCode(target));
    }
    let to = reach(target, hook)?;
    let mut new = [0xE8u8; 5];
    new[1..].copy_from_slice(&to.to_le_bytes());
    // SAFETY: as this function's contract.
    unsafe { patch(target, old, &new) }
}

/// `len` zeroed, writable bytes of ours that a 32-bit displacement in code
/// near `target` reaches, for a table of the title's moved out of its
/// image ([`patch`] then aims the instructions that address it). Never
/// freed.
pub fn near_data(target: usize, len: usize) -> Result<usize, DetourError> {
    crate::tls::near_block(target, 0, len)
        .map(|p| p as usize)
        .map_err(|_| DetourError::NoRoom(target))
}

/// Writes `new` over the bytes `old` of title code at `target` (whole
/// instructions of the same length). On an error the code is as it was.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions, and
/// `new` is code that may stand there; no thread is executing those bytes
/// (patches go in before the title runs).
pub unsafe fn patch(target: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
    let len = old.len();
    if len == 0 || new.len() != len {
        return Err(DetourError::Length(new.len()));
    }
    // SAFETY: mapped code, by contract; made writable for the write and
    // given its protection back.
    unsafe {
        if std::slice::from_raw_parts(target as *const u8, len) != old {
            return Err(DetourError::OtherCode(target));
        }
        let mut before = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut before) == 0 {
            return Err(DetourError::Protect(target));
        }
        std::ptr::copy_nonoverlapping(new.as_ptr(), target as *mut u8, len);
        VirtualProtect(target as *const _, len, before, &mut before);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    Ok(())
}

/// Puts `stub` (position-independent code that ends in `ret` and leaves
/// every register the title's code at `target` still needs) in a page of
/// ours near `target` and writes a call to it over the instructions `old`
/// there (whole instructions, five bytes or more; what is left of them
/// becomes no-ops). The stub does what `old` did, and more. On an error the
/// code is as it was.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions that no
/// branch enters but at their first; `stub` may run in their place; no
/// thread is executing those bytes (stubs go in before the title runs).
pub unsafe fn call_stub(target: usize, old: &[u8], stub: &[u8]) -> Result<(), DetourError> {
    if !(5..=MAX_DISPLACED).contains(&old.len()) {
        return Err(DetourError::Length(old.len()));
    }
    if stub.len() > SLOT {
        return Err(DetourError::Length(stub.len()));
    }
    let at = {
        let mut pages = PAGES.lock_or_poison();
        let serves =
            |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
        let index = match pages.iter().position(serves) {
            Some(index) => index,
            None => {
                let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
                pages.push((page as usize, 0));
                pages.len() - 1
            }
        };
        let (page, used) = pages[index];
        // SAFETY: our page, executable whenever code in it can run.
        unsafe {
            let mut was = 0u32;
            if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut was) == 0 {
                return Err(DetourError::Protect(page));
            }
            std::ptr::copy_nonoverlapping(stub.as_ptr(), (page + used) as *mut u8, stub.len());
            VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut was);
            FlushInstructionCache(GetCurrentProcess(), (page + used) as *const _, stub.len());
        }
        pages[index].1 = used + SLOT;
        page + used
    };
    let to = i32::try_from(at as i64 - (target + 5) as i64).map_err(|_| DetourError::Reach(at))?;
    let mut new = vec![0x90u8; old.len()];
    new[0] = 0xE8;
    new[1..5].copy_from_slice(&to.to_le_bytes());
    // SAFETY: as this function's contract.
    unsafe { patch(target, old, &new) }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
        MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn detour_failed_target_protect_leaves_original_and_pages_unchanged() {
        extern "system" fn dummy_hook() {}

        // Create a pagefile-backed section, write a 5-byte stub via a writable
        // view, then map a read-only view so reading `displaced` succeeds while
        // `VirtualProtect(..., PAGE_EXECUTE_READWRITE)` fails deterministically.
        let stub = [0x90u8; 5];
        // SAFETY: Win32 section creation, view mapping, and cleanup.
        unsafe {
            let mapping = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!mapping.is_null());

            let rw = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!rw.Value.is_null());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), rw.Value.cast::<u8>(), stub.len());
            assert_ne!(UnmapViewOfFile(rw), 0);

            let ro = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, PAGE);
            assert!(!ro.Value.is_null());

            let target = ro.Value as usize;
            let original = AtomicUsize::new(0);
            // Use a test-local pool so parallel tests mutating global `PAGES`
            // can never race with our slot-usage assertions.
            let local_pages: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

            let err = detour_in(
                &local_pages,
                target,
                &stub,
                &[],
                dummy_hook as *const () as usize,
                &original,
            )
            .expect_err("VirtualProtect(PAGE_EXECUTE_READWRITE) must fail on FILE_MAP_READ view");
            assert!(
                matches!(err, DetourError::Protect(addr) if addr == target),
                "unexpected error: {err:?}"
            );
            assert_eq!(
                original.load(Ordering::Acquire),
                0,
                "original must not be mutated when VirtualProtect(target) fails"
            );
            let used_after: usize = local_pages
                .lock_or_poison()
                .iter()
                .map(|&(_, used)| used)
                .sum();
            assert_eq!(
                used_after, 0,
                "relay slot must not be consumed when VirtualProtect(target) fails"
            );

            for (page, _) in local_pages.into_inner().unwrap_or_else(|e| e.into_inner()) {
                assert_ne!(VirtualFree(page as *mut _, 0, MEM_RELEASE), 0);
            }
            assert_ne!(UnmapViewOfFile(ro), 0);
            assert_ne!(CloseHandle(mapping), 0);
        }
    }

    #[test]
    fn detour_relocates_rip_relative_instruction_and_runs_original_trampoline() {
        static ORIG: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn hook(x: u32) -> u32 {
            // SAFETY: `ORIG` holds the trampoline matching `extern "system" fn(u32) -> u32`.
            let orig: extern "system" fn(u32) -> u32 =
                unsafe { std::mem::transmute(ORIG.load(Ordering::Acquire)) };
            orig(x) + 100
        }

        // Code layout in a freshly allocated executable page:
        //   0x00: 8b 05 0a 00 00 00   mov eax, dword ptr [rip + 10]  (targets 0x10)
        //   0x06: 01 c8               add eax, ecx
        //   0x08: c3                  ret
        //   0x10: 2a 00 00 00         u32 = 42
        let displaced = [0x8b, 0x05, 0x0a, 0x00, 0x00, 0x00];
        let mut page_bytes = [0u8; 20];
        page_bytes[0..6].copy_from_slice(&displaced);
        page_bytes[6..9].copy_from_slice(&[0x01, 0xc8, 0xc3]);
        page_bytes[16..20].copy_from_slice(&42u32.to_le_bytes());

        // SAFETY: allocate private executable page, verify baseline call, detour, and free.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!mem.is_null());
            std::ptr::copy_nonoverlapping(page_bytes.as_ptr(), mem.cast::<u8>(), page_bytes.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(mem, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), mem, page_bytes.len());

            let func: extern "system" fn(u32) -> u32 = std::mem::transmute(mem);
            assert_eq!(func(5), 47);

            ORIG.store(0, Ordering::Release);
            detour(
                mem as usize,
                &displaced,
                &[2],
                hook as *const () as usize,
                &ORIG,
            )
            .expect("detour must succeed on executable page");
            assert_ne!(ORIG.load(Ordering::Acquire), 0);
            assert_eq!(func(5), 147);

            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn detour_relocates_rip_relative_store_with_trailing_immediate() {
        static TRAIL_ORIG: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn hook(_x: u32) -> u32 {
            // SAFETY: `TRAIL_ORIG` holds the trampoline matching `extern "system" fn(u32) -> u32`.
            let orig: extern "system" fn(u32) -> u32 =
                unsafe { std::mem::transmute(TRAIL_ORIG.load(Ordering::Acquire)) };
            orig(0) + 100
        }

        //   0x00: c7 05 0e 00 00 00 07 00 00 00   mov dword ptr [rip+14], 7 (ends 0x0a; global at 0x18)
        //   0x0a: 8b 05 08 00 00 00               mov eax, dword ptr [rip+8] (ends 0x10; global at 0x18)
        //   0x10: c3                              ret
        //   0x18: 2a 00 00 00                     u32 = 42
        // Relocating from the displacement's end instead of the instruction's
        // end aims the store four bytes early, into the second instruction.
        let displaced = [0xc7, 0x05, 0x0e, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00];
        let mut page_bytes = [0u8; 28];
        page_bytes[0..10].copy_from_slice(&displaced);
        page_bytes[10..16].copy_from_slice(&[0x8b, 0x05, 0x08, 0x00, 0x00, 0x00]);
        page_bytes[16] = 0xc3;
        page_bytes[24..28].copy_from_slice(&42u32.to_le_bytes());

        // SAFETY: allocate private executable page, verify baseline, detour, free.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!mem.is_null());
            std::ptr::copy_nonoverlapping(page_bytes.as_ptr(), mem.cast::<u8>(), page_bytes.len());
            let mut old = 0u32;
            // Execute-write: the function under test stores to its global.
            assert_ne!(
                VirtualProtect(mem, PAGE, PAGE_EXECUTE_READWRITE, &mut old),
                0
            );
            FlushInstructionCache(GetCurrentProcess(), mem, page_bytes.len());

            let func: extern "system" fn(u32) -> u32 = std::mem::transmute(mem);
            let global = mem.cast::<u8>().add(24).cast::<u32>();
            assert_eq!(func(0), 7);
            assert_eq!(global.read_unaligned(), 7);
            global.write_unaligned(42);
            assert_eq!(global.read_unaligned(), 42);

            TRAIL_ORIG.store(0, Ordering::Release);
            detour(
                mem as usize,
                &displaced,
                &[2],
                hook as *const () as usize,
                &TRAIL_ORIG,
            )
            .expect("detour must succeed on executable page");
            assert_ne!(TRAIL_ORIG.load(Ordering::Acquire), 0);
            assert_eq!(
                func(0),
                107,
                "trampoline must store through the relocated displacement"
            );
            assert_eq!(global.read_unaligned(), 7);

            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }

    /// All or none: a refusal takes out what was placed, the last first; a
    /// take-out that fails is said with the first one that did.
    #[test]
    fn all_or_none_takes_out_what_was_placed_and_says_a_broken_take_out() {
        let mut log = Vec::new();
        let r = all_or_none(
            &[0, 1, 2, 3],
            |&i| if i == 2 { Err("no") } else { Ok(()) },
            |&i| {
                log.push(i);
                true
            },
        );
        assert_eq!(r, Err((2, "no", None)));
        assert_eq!(log, [1, 0]);
        let r = all_or_none(
            &[0, 1, 2],
            |&i| if i == 2 { Err("no") } else { Ok(()) },
            |&i| i != 1,
        );
        assert_eq!(r, Err((2, "no", Some(1))));
        let mut undone = false;
        assert_eq!(
            all_or_none(
                &[0, 1],
                |_| Ok::<(), ()>(()),
                |_| {
                    undone = true;
                    true
                }
            ),
            Ok(())
        );
        assert!(!undone);
    }

    /// Code that is not the code named refuses the group before anything is
    /// written; a detour refused after others were placed leaves those
    /// functions as they were, running as before.
    #[test]
    fn detour_all_places_none_when_one_is_refused() {
        static FIRST: AtomicUsize = AtomicUsize::new(0);
        static SECOND: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn hook(x: u32) -> u32 {
            x + 1000
        }
        // lea eax, [rcx + 1] / nop / nop / ret: five bytes of whole instructions, then the ret.
        let code = [0x8d, 0x41, 0x01, 0x90, 0x90, 0xc3];
        let displaced = &code[..5];
        // SAFETY: memory and code of the test's own; a read-only view of a
        // section, whose protection cannot be raised, for a detour whose
        // compare passes and whose write is refused.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!mem.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), mem.cast::<u8>(), code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), mem.cast::<u8>().add(0x100), code.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(mem, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), mem, PAGE);
            let (first, second) = (mem as usize, mem as usize + 0x100);
            let func: extern "system" fn(u32) -> u32 = std::mem::transmute(first);
            let item = |target, original| Detour {
                target,
                displaced,
                rip_relative: &[],
                hook: hook as *const () as usize,
                original,
            };

            // Other code at the second: nothing is written.
            let other = [0x90u8; 5];
            let group = [
                item(first, &FIRST),
                Detour {
                    displaced: &other,
                    ..item(second, &SECOND)
                },
            ];
            assert!(matches!(
                detour_all(&group),
                Placed::None {
                    index: 1,
                    error: DetourError::OtherCode(_)
                }
            ));
            assert_eq!(std::slice::from_raw_parts(first as *const u8, 5), displaced);
            assert_eq!(FIRST.load(Ordering::Acquire), 0);

            // The second's write refused: the first is taken out again.
            let mapping = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!mapping.is_null());
            let rw = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!rw.Value.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), rw.Value.cast::<u8>(), code.len());
            assert_ne!(UnmapViewOfFile(rw), 0);
            let ro = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, PAGE);
            assert!(!ro.Value.is_null());
            let group = [item(first, &FIRST), item(ro.Value as usize, &SECOND)];
            assert!(matches!(
                detour_all(&group),
                Placed::None {
                    index: 1,
                    error: DetourError::Protect(_)
                }
            ));
            assert_eq!(std::slice::from_raw_parts(first as *const u8, 5), displaced);
            assert_eq!(
                FIRST.load(Ordering::Acquire),
                0,
                "the taken-out detour's original is unset"
            );
            assert_eq!(func(5), 6, "the function runs as it was");

            // Both writable: both placed.
            let group = [item(first, &FIRST), item(second, &SECOND)];
            assert!(matches!(detour_all(&group), Placed::All));
            assert_eq!(func(5), 1005);

            assert_ne!(UnmapViewOfFile(ro), 0);
            assert_ne!(CloseHandle(mapping), 0);
            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }
}
