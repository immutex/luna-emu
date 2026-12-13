//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`luna_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::LockOrPoison as _;
use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::{host, host_opt};
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host_opt!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32)?;
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take(len as usize)
        .collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n]
        .iter()
        .rev()
        .fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs, equally sized L3 domains would otherwise be
/// unioned and disable `fast` placement. Pick the lowest-numbered domain only
/// when it can provide all console processors; otherwise preserve the union.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ, or one sufficiently large domain when equal-sized L3 caches
/// span multiple CCDs; otherwise all of that class. `None` where the host
/// does not describe its cores or has several processor groups.
fn better() -> Option<u64> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores
        .iter()
        .filter(|core| core.0 == fastest)
        .fold(0, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    let under = largest_cache_mask(&caches, fast);
    Some(if under & fast != 0 {
        under & fast
    } else {
        fast
    })
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(luna_core::config::env_var_os("CORES").as_deref());
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// `LARP_CORES` (`fast`, `title` or `free`), as [`luna_core::switch::word`]
/// reads it: anything else is [`Mode::Fast`].
fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    match luna_core::switch::word_in("LARP_CORES", value, &["fast", "title", "free"]) {
        Some("title") => Mode::Title,
        Some("free") => Mode::Free,
        _ => Mode::Fast,
    }
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    if bound_to().is_some() {
        luna_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        luna_gpu::on_report(report);
    }
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    static BOUND: OnceLock<Option<usize>> = OnceLock::new();
    *BOUND.get_or_init(|| if mode() == Mode::Fast { chosen() } else { None })
}

/// Minimum logical P-core threads required for automatic affinity pinning.
/// 4P-core mobile hybrid CPUs (8 P-threads) oversubscribe 8 recording threads
/// plus render/submit/layer threads; 6P-core (12 P-threads) and 8P-core (16
/// P-threads) desktop CPUs have enough P-threads to avoid spilling onto E-cores.
const AUTO_BIND_MIN_LOGICAL_CPUS: u32 = 10;

fn should_bind_better(wanted: u64, allowed: u64, explicit_fast: bool) -> bool {
    if wanted == 0 || wanted == allowed {
        return false;
    }
    explicit_fast || wanted.count_ones() >= AUTO_BIND_MIN_LOGICAL_CPUS
}

fn chosen() -> Option<usize> {
    // `GetCurrentProcess` stays `host!`: the pseudo-handle cannot be
    // absent where kernel32 resolved at all, and nothing binds without it.
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let Some(get) = host_opt!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32) else {
        tracing::warn!(
            "thread placement: the host would not say the process's processors; nothing is bound"
        );
        return None;
    };
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!(
            "thread placement: the host would not say the process's processors; nothing is bound"
        );
        return None;
    }
    let Some(better) = better() else {
        tracing::info!(
            "thread placement: the host does not describe its cores in one group; nothing is bound"
        );
        return None;
    };
    // (Inside what the process was started with.)
    let wanted = better & allowed as u64;
    if wanted == 0 || wanted == allowed as u64 {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return None;
    }
    let explicit_fast = luna_core::config::env_var_result("CORES")
        .is_ok_and(|v| v.trim().eq_ignore_ascii_case("fast"));
    if !should_bind_better(wanted, allowed as u64, explicit_fast) {
        tracing::info!(
            better = listed(wanted),
            free = listed(allowed as u64),
            "thread placement: fewer than 10 better logical CPUs (e.g. 4P-core hybrid); leaving threads free across all processors (set LARP_CORES=fast to force pinning)"
        );
        return None;
    }
    tracing::info!(
        bound = listed(wanted),
        free = listed(allowed as u64),
        "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
         as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, the host \
         libraries' threads) runs on all of the process's processors"
    );
    Some(wanted as usize)
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads bound so far: the title's, the layer's frame threads; and binds
/// the host refused.
static BOUND_THREADS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    let Some(set) = host_opt!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize) else {
        return;
    };
    if set(thread, mask) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

fn current_thread() -> *mut c_void {
    // `host!` by design, as `GetCurrentProcess` above: the current
    // thread's pseudo-handle cannot be absent, and a null stub
    // would silently unbind every title thread.
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    bind(current_thread(), Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`luna_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 3]> = Mutex::new([0; 3]);
    let now: [u64; 3] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock_or_poison();
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound to the better cores so far: {} title threads, {} of the layer's frame threads; \
         {} binds refused",
        now[0],
        now[1],
        now[2]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let Some(create) = host_opt!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void) else {
        // SAFETY: no pointers; 127 is ERROR_PROC_NOT_FOUND.
        unsafe { windows_sys::Win32::Foundation::SetLastError(127) };
        return std::ptr::null_mut();
    };
    if bound_to().is_none() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(
        attributes,
        stack,
        start,
        parameter,
        flags | CREATE_SUSPENDED,
        id,
    );
    if thread.is_null() {
        return thread;
    }
    bind(thread, Side::Title);
    if flags & CREATE_SUSPENDED == 0
        && let Some(resume) = host_opt!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)
    {
        resume(thread);
    }
    thread
}

/// What [`SetThreadAffinityMask`] does with a mask asked by a title image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AffinityAction {
    /// Keep [`bound_to`]'s mask (`Mode::Fast` when bound) and report it as the previous mask.
    KeepBound(usize),
    /// Drop the console mask without calling the host (`Mode::Free`, unbound `Mode::Fast`, or
    /// `Mode::Title` when the host lacks one fast core per console processor) and report the
    /// thread's existing mask.
    DropMask { title_mode: bool },
    /// Translate console processors to the host's mapped core mask (`Mode::Title`).
    Translate(u64),
    /// Pass through to `kernel32!SetThreadAffinityMask` (`mask == 0`, or non-console masks in
    /// `Mode::Title`).
    PassThrough,
}

fn decide_affinity_mask(
    mode: Mode,
    bound: Option<usize>,
    mask: usize,
    place_title: impl FnOnce(u64) -> Placed,
) -> AffinityAction {
    if mask == 0 {
        return AffinityAction::PassThrough;
    }
    match mode {
        Mode::Title => match place_title(mask as u64) {
            Placed::AsItIs => AffinityAction::PassThrough,
            Placed::Host(host) => AffinityAction::Translate(host),
            Placed::Dropped => AffinityAction::DropMask { title_mode: true },
        },
        Mode::Fast | Mode::Free => match bound {
            Some(bound) => AffinityAction::KeepBound(bound),
            None => AffinityAction::DropMask { title_mode: false },
        },
    }
}

/// The mask `thread` currently runs on, as `SetThreadAffinityMask` would have returned had it
/// changed it (`0` if `thread` is not a valid thread handle).
fn current_thread_mask(thread: *mut c_void) -> usize {
    let Some(get) = host_opt!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32) else {
        return 0;
    };
    let mut previous = GroupAffinity {
        mask: 0,
        group: 0,
        reserved: [0; 3],
    };
    if get(thread, &mut previous) == 0 {
        0
    } else {
        previous.mask
    }
}

/// A title image's mask for a thread: in [`Mode::Fast`] and [`Mode::Free`] not
/// passed on (the module's text; the answer is the mask the thread already
/// has); in [`Mode::Title`] translated from console processors to host cores
/// just like [`SetThreadGroupAffinity`].
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    let set = host_opt!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let log_dropped = || {
        SAID.call_once(|| {
            tracing::debug!(
                asked = listed(mask as u64),
                "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
            )
        });
    };
    match decide_affinity_mask(mode(), bound_to(), mask, placed) {
        AffinityAction::KeepBound(bound) => {
            log_dropped();
            bound
        }
        AffinityAction::DropMask { title_mode } => {
            if title_mode {
                said(mask as u64, None, true);
            } else {
                log_dropped();
            }
            current_thread_mask(thread)
        }
        AffinityAction::Translate(host_mask) => {
            let Some(set) = set else {
                // SAFETY: no pointers; 127 is ERROR_PROC_NOT_FOUND.
                unsafe { windows_sys::Win32::Foundation::SetLastError(127) };
                return 0;
            };
            let previous = set(thread, host_mask as usize);
            said(mask as u64, Some(host_mask), previous != 0);
            previous
        }
        AffinityAction::PassThrough => match set {
            Some(set) => set(thread, mask),
            None => {
                // SAFETY: as above.
                unsafe { windows_sys::Win32::Foundation::SetLastError(127) };
                0
            }
        },
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found
        .iter()
        .map(|core| core.0)
        .max()
        .ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found
        .iter()
        .filter(|core| core.0 == fastest && core.1 != 0)
        .map(|core| core.1)
        .collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first {
            format!("{first}")
        } else {
            format!("{first}-{}", n - 1)
        });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS)
                .filter(|k| mask >> k & 1 == 1)
                .fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock_or_poison();
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(
            console = listed(mask),
            "thread placement: the title places a thread on console processors; not passed on"
        ),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let Some(set) = host_opt!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32) else {
        // SAFETY: no pointers; 127 is ERROR_PROC_NOT_FOUND.
        unsafe { windows_sys::Win32::Foundation::SetLastError(127) };
        return 0;
    };
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title {
        placed(asked.mask as u64)
    } else {
        Placed::Dropped
    };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity {
                mask: mask as usize,
                ..asked
            };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let Some(get) = host_opt!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32) else {
                // SAFETY: as above.
                unsafe { windows_sys::Win32::Foundation::SetLastError(127) };
                return 0;
            };
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AffinityAction, CONSOLE_PROCESSORS, Mode, Placed, current_thread, current_thread_mask,
        decide_affinity_mask, largest_cache_mask, parse_mode,
    };
    use std::ffi::OsStr;

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Fast, "unset");
        assert_eq!(mode("fast"), Mode::Fast);
        assert_eq!(mode("title"), Mode::Title);
        assert_eq!(mode("free"), Mode::Free);
        assert_eq!(mode("FREE"), Mode::Free);
        assert_eq!(mode(" Title\r"), Mode::Title);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), Mode::Fast, "{value:?}");
        }
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second),
            first
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second),
            first | second
        );
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (96, second)], first | second),
            second
        );
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(
                &[(96, larger_cache), (32, smaller_cache)],
                larger_cache | smaller_cache
            ),
            larger_cache
        );
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
    }

    #[test]
    fn set_thread_affinity_mask_drops_console_masks_in_fast_and_free_even_when_unbound() {
        // Bound `Mode::Fast` keeps returning the bound mask.
        assert_eq!(
            decide_affinity_mask(Mode::Fast, Some(0x303c03), 1 << 4, |_| unreachable!()),
            AffinityAction::KeepBound(0x303c03)
        );
        // Unbound `Mode::Fast` (uniform CPUs or small/non-SMT hybrids) and `Mode::Free`
        // must drop console single-processor masks instead of pinning onto raw logical CPUs.
        for mode in [Mode::Fast, Mode::Free] {
            assert_eq!(
                decide_affinity_mask(mode, None, 1 << 4, |_| unreachable!()),
                AffinityAction::DropMask { title_mode: false },
                "{mode:?}"
            );
        }
        // `mask == 0` still passes through so Win32 reports ERROR_INVALID_PARAMETER.
        for (mode, bound) in [
            (Mode::Fast, Some(0xff)),
            (Mode::Fast, None),
            (Mode::Free, None),
            (Mode::Title, None),
        ] {
            assert_eq!(
                decide_affinity_mask(mode, bound, 0, |_| unreachable!()),
                AffinityAction::PassThrough
            );
        }
    }

    #[test]
    fn set_thread_affinity_mask_translates_or_drops_in_title_mode() {
        assert_eq!(
            decide_affinity_mask(Mode::Title, None, 1 << 2, |_| Placed::Host(0x30)),
            AffinityAction::Translate(0x30)
        );
        assert_eq!(
            decide_affinity_mask(Mode::Title, None, 1 << 2, |_| Placed::Dropped),
            AffinityAction::DropMask { title_mode: true }
        );
        assert_eq!(
            decide_affinity_mask(Mode::Title, None, 1 << CONSOLE_PROCESSORS, |_| {
                Placed::AsItIs
            }),
            AffinityAction::PassThrough
        );
    }

    #[test]
    fn current_thread_mask_reports_live_non_zero_affinity_and_rejects_null() {
        assert_ne!(current_thread_mask(current_thread()), 0);
        assert_eq!(current_thread_mask(std::ptr::null_mut()), 0);
    }
}

#[cfg(test)]
mod hybrid_cutoff_tests {
    use super::*;

    #[test]
    fn auto_free_targets_4p_hybrid_only_and_honors_explicit_fast() {
        // 4P+8E mobile hybrid (8 logical P-threads, 16 total): auto-free unless LARP_CORES=fast.
        let mask_4p: u64 = 0x00FF;
        let mask_16: u64 = 0xFFFF;
        assert!(!should_bind_better(mask_4p, mask_16, false));
        assert!(should_bind_better(mask_4p, mask_16, true));

        // Exact cutoff boundary at AUTO_BIND_MIN_LOGICAL_CPUS = 10: 9 auto-frees, 10 binds.
        let mask_9: u64 = (1u64 << 9) - 1;
        let mask_10: u64 = (1u64 << 10) - 1;
        assert!(!should_bind_better(mask_9, mask_16, false));
        assert!(should_bind_better(mask_9, mask_16, true));
        assert!(should_bind_better(mask_10, mask_16, false));

        // 6P+4E desktop hybrid (12 logical P-threads, 16 total): stays pinned to P-cores.
        let mask_6p: u64 = 0x0FFF;
        assert!(should_bind_better(mask_6p, mask_16, false));

        // 8P+8E desktop hybrid (16 logical P-threads, 24 total): stays pinned to P-cores.
        let mask_8p: u64 = 0xFFFF;
        let mask_24: u64 = 0xFF_FFFF;
        assert!(should_bind_better(mask_8p, mask_24, false));

        // Uniform CPU (wanted == allowed): never binds.
        assert!(!should_bind_better(mask_16, mask_16, true));
    }
}
