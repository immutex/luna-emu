//! What our threads are waiting for when the title stops making frames.
//!
//! Each thread that waits at one of our locks or conditions notes what it
//! waits for in a slot of its own ([`doing`]: a word, an address or number,
//! and since when), and puts back what it noted before when the wait ends.
//! The noting is a few atomic stores, made only where a thread is about to
//! block (a lock found held, a condition waited on), so it costs nothing
//! on the paths that do not wait.
//!
//! A thread of ours ([`start`]) looks at the frame count once a second.
//! When no frame has begun for `LARP_STALL_S` seconds (20 by default; 0
//! turns it off) it says, once per stall, every slot that is not idle: the
//! thread (its id and name), what it waits for, where, and for how long;
//! and the state of the locks it can look at without waiting (the guards'
//! and the journal's: held or free, and the thread that last took each).
//! One run stopped for 4 min 30 s with nothing said; this says who waits for
//! whom.

use luna_core::LockOrPoison as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a thread is doing, as noted in its slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Doing {
    /// Nothing noted (running, or never waited).
    Nothing = 0,
    /// A kept thread with nothing to do (`crate::shadow`'s wide refresh).
    Idle,
    /// Waiting for the guards' lock (`crate::watch`).
    GuardsLock,
    /// Waiting for the write-watch journal's lock.
    JournalLock,
    /// Waiting to read title memory in place while the runtime changes its
    /// mapping (argument: the address).
    ReadingWait,
    /// The runtime waiting to change title memory's mapping until reads in
    /// place end (argument: the address).
    ChangeWait,
    /// Our handler of a write to a guarded block (argument: the address).
    Handler,
    /// Waiting for the card (a fence).
    CardWait,
    /// Waiting for the line of submissions sent ahead to move (a flight
    /// landed, joined, or the relay moved).
    LineWait,
    /// Waiting for the other threads' jobs of a wide refresh.
    WideWait,
    /// Waiting for a pipeline another thread makes.
    PipelineWait,
    /// Making a pipeline on this thread (a draw or dispatch waits for it).
    PipelineMake,
}

impl Doing {
    fn from(n: u32) -> Doing {
        const ALL: [Doing; 12] = [
            Doing::Nothing,
            Doing::Idle,
            Doing::GuardsLock,
            Doing::JournalLock,
            Doing::ReadingWait,
            Doing::ChangeWait,
            Doing::Handler,
            Doing::CardWait,
            Doing::LineWait,
            Doing::WideWait,
            Doing::PipelineWait,
            Doing::PipelineMake,
        ];
        ALL.get(n as usize).copied().unwrap_or(Doing::Nothing)
    }
}

/// Threads with a slot at most; later ones note nothing.
const SLOTS: usize = 256;

/// A cache line of its own: only its thread writes it, and a slot shared
/// a line with two others before (each store of one thread took the line
/// from the others).
#[repr(align(64))]
struct Slot {
    /// The thread's id (0: free).
    thread: AtomicU32,
    what: AtomicU32,
    arg: AtomicU64,
    /// Milliseconds since the process's clock began, as [`COARSE`] had it.
    since: AtomicU64,
    /// Reuses of this slot: bumped as its owner gives it back, so a
    /// report ([`say`]) can tell a slot recycled under it from its own.
    generation: AtomicU32,
    /// Notes made ([`doing`]) and locks taken ([`took`]) by the thread
    /// (diagnostics; only the thread itself counts, with a plain store).
    #[cfg(feature = "diagnostics")]
    counts: [AtomicU64; 2],
}

static SLOT: [Slot; SLOTS] = [const {
    Slot {
        thread: AtomicU32::new(0),
        what: AtomicU32::new(0),
        arg: AtomicU64::new(0),
        since: AtomicU64::new(0),
        generation: AtomicU32::new(0),
        #[cfg(feature = "diagnostics")]
        counts: [const { AtomicU64::new(0) }; 2],
    }
}; SLOTS];

/// The process's clock in milliseconds ([`now_ms`]) as the thread that
/// watches for stalls last read it (every 100 ms): what a note stores,
/// with no clock read of its own. One run: 8,346 notes and 26,239 locks
/// taken a frame, each with a read of the clock.
static COARSE: AtomicU64 = AtomicU64::new(0);

/// [`COARSE`], or the clock itself while nothing keeps it (the watching
/// thread not started, or `LARP_STALL_S=0`).
fn coarse() -> u64 {
    match COARSE.load(Relaxed) {
        0 => now_ms(),
        at => at,
    }
}
static TAKEN: AtomicU32 = AtomicU32::new(0);

/// Slots given back by threads that ended, for reuse: a run's threads
/// come and go, and slots taken for good ran out at [`SLOTS`] threads
/// ever, after which later threads noted nothing.
static FREE: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

/// This thread's slot, given back when the thread ends ([`Mine`]).
struct Mine(u32);

impl Drop for Mine {
    fn drop(&mut self) {
        let s = &SLOT[self.0 as usize];
        // Cleared and generation-bumped before the slot is offered for
        // reuse, so no stale note of this thread's can be read as the
        // next owner's (and a report mid-recycle skips the slot).
        s.since.store(0, Relaxed);
        s.arg.store(0, Relaxed);
        s.what.store(Doing::Nothing as u32, Relaxed);
        #[cfg(feature = "diagnostics")]
        for count in &s.counts {
            count.store(0, Relaxed);
        }
        s.thread.store(0, Relaxed);
        s.generation.fetch_add(1, Relaxed);
        FREE.lock_or_poison().push(self.0);
    }
}

thread_local! {
    /// This thread's slot guard (`None`: none taken yet).
    static MINE: std::cell::RefCell<Option<Mine>> = const { std::cell::RefCell::new(None) };
}

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// A slot index: a freed one if there is one, else the next fresh one,
/// else `None` (every slot in use: later threads note nothing, as
/// [`SLOTS`] has always said — a note must never block the work it
/// only observes). The fresh counter is restored on a miss, so it
/// never passes [`SLOTS`].
fn acquire_slot() -> Option<u32> {
    if let Some(i) = FREE.lock_or_poison().pop() {
        return Some(i);
    }
    let i = TAKEN.fetch_add(1, Relaxed);
    if (i as usize) < SLOTS {
        return Some(i);
    }
    TAKEN.fetch_sub(1, Relaxed);
    None
}

fn slot() -> Option<&'static Slot> {
    let i = MINE.try_with(|mine| {
        let mut mine = mine.borrow_mut();
        if mine.is_none()
            && let Some(i) = acquire_slot()
        {
            SLOT[i as usize].thread.store(thread_id(), Relaxed);
            *mine = Some(Mine(i));
        }
        mine.as_ref().map(|m| m.0)
    });
    i.ok().flatten().map(|i| &SLOT[i as usize])
}

/// What [`doing`] returns: puts the slot back as it was when dropped.
pub(crate) struct Noted {
    before: Option<(u32, u64, u64)>,
    /// The profiler's zone of it (`luna_tracy`).
    #[allow(dead_code)]
    zone: luna_tracy::Zone,
}

/// The profiler's zone of `what`.
fn zone(what: Doing) -> luna_tracy::Zone {
    use luna_tracy::location as at;
    if !luna_tracy::connected() {
        return luna_tracy::Zone::off();
    }
    luna_tracy::Zone::at(match what {
        Doing::Nothing => return luna_tracy::Zone::off(),
        Doing::Idle => at!("idle"),
        Doing::GuardsLock => at!("wait: the guards' lock"),
        Doing::JournalLock => at!("wait: the write-watch journal's lock"),
        Doing::ReadingWait => at!("wait: reading in place while the mapping changes"),
        Doing::ChangeWait => at!("wait: a mapping change until reads in place end"),
        Doing::Handler => at!("guard fault: a write to a guarded block"),
        Doing::CardWait => at!("wait: the card (a fence)"),
        Doing::LineWait => at!("wait: the line of flights"),
        Doing::WideWait => at!("wait: the other threads' refresh jobs"),
        Doing::PipelineWait => at!("pipeline: wait for another thread's"),
        Doing::PipelineMake => at!("pipeline: make here"),
    })
}

impl Drop for Noted {
    fn drop(&mut self) {
        if let (Some((what, arg, since)), Some(s)) = (self.before, slot()) {
            s.what.store(what, Relaxed);
            s.arg.store(arg, Relaxed);
            s.since.store(since, Relaxed);
        }
    }
}

/// Notes in this thread's slot that it is doing `what` (at `arg`) until
/// what this returns is dropped: plain stores into the thread's own cache
/// line, the time from [`COARSE`].
pub(crate) fn doing(what: Doing, arg: u64) -> Noted {
    let zone = zone(what);
    let Some(s) = slot() else {
        return Noted { before: None, zone };
    };
    #[cfg(feature = "diagnostics")]
    s.counts[0].store(s.counts[0].load(Relaxed) + 1, Relaxed);
    let before = (
        s.what.load(Relaxed),
        s.arg.load(Relaxed),
        s.since.load(Relaxed),
    );
    s.arg.store(arg, Relaxed);
    s.since.store(coarse(), Relaxed);
    s.what.store(what as u32, Relaxed);
    Noted {
        before: Some(before),
        zone,
    }
}

/// Diagnostics: notes made ([`doing`]) and locks taken ([`took`]) since
/// the last call, all threads: summed from the slots.
#[cfg(feature = "diagnostics")]
pub(crate) fn notes() -> [u64; 2] {
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    std::array::from_fn(|i| {
        let all: u64 = SLOT[..taken]
            .iter()
            .map(|s| s.counts[i].load(Relaxed))
            .sum();
        all.saturating_sub(LAST[i].swap(all, Relaxed))
    })
}

/// The thread that last took a lock of [`crate::watch`] (0 the guards', 1
/// the journal's), and when ([`COARSE`]).
pub(crate) static TAKER: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

/// This thread took lock `which` of [`TAKER`]. Stored only where it
/// changes: a thread that takes the lock again and again within the same
/// tenth of a second reads the line and leaves it shared.
pub(crate) fn took(which: usize) {
    #[cfg(feature = "diagnostics")]
    if let Some(s) = slot() {
        s.counts[1].store(s.counts[1].load(Relaxed) + 1, Relaxed);
    }
    let (thread, at) = (u64::from(thread_id()), coarse());
    if TAKER[which][0].load(Relaxed) != thread {
        TAKER[which][0].store(thread, Relaxed);
    }
    if TAKER[which][1].load(Relaxed) != at {
        TAKER[which][1].store(at, Relaxed);
    }
}

/// The seconds without a new frame after which the stall is said
/// (`LARP_STALL_S`, 20 by default; 0: never).
fn after_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| parse_stall_s(luna_core::config::env_var_result("STALL_S").ok().as_deref()))
}

/// `LARP_STALL_S`'s value in seconds, 20 when unset or not a number.
/// Trimmed like the other env numbers: `set LARP_STALL_S=0 && ...` in
/// cmd keeps the space, and a padded `0` must still turn the watcher off.
fn parse_stall_s(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(20)
}

/// Starts the thread that watches for stalls, once.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if after_s() == 0 {
        return;
    }
    ONCE.call_once(|| {
        start_watcher(|| {
            std::thread::Builder::new()
                .name("larp-stall".into())
                .spawn(|| {
                    let mut frame = crate::frame::current();
                    let mut since = std::time::Instant::now();
                    // Said at the time, and once more at three times it (what
                    // moved between the two tells a slow wait from a stuck one).
                    let mut said = 0;
                    loop {
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        COARSE.store(now_ms(), Relaxed);
                        crate::host::tick();
                        let now = crate::frame::current();
                        if now != frame {
                            (frame, since, said) = (now, std::time::Instant::now(), 0);
                            continue;
                        }
                        let s = since.elapsed().as_secs();
                        if (said == 0 && s >= after_s()) || (said == 1 && s >= 3 * after_s()) {
                            said += 1;
                            say(&format!("no frame begun for {s} s (frame {frame})"));
                            if said == 2 {
                                stacks("still no frame");
                            }
                        }
                    }
                })
        });
    });
}

/// Runs `spawn` and, only on success, leaves `COARSE` ticking from the new
/// watcher (a frozen `COARSE` would poison every since-stamp). On failure
/// `COARSE` stays 0 and [`coarse`] falls back to the live clock.
fn start_watcher(spawn: impl FnOnce() -> std::io::Result<std::thread::JoinHandle<()>>) -> bool {
    match spawn() {
        Ok(_handle) => {
            COARSE.store(now_ms(), Relaxed);
            true
        }
        Err(e) => {
            tracing::warn!(error = %e, "stall: no thread to watch for stalls");
            false
        }
    }
}

/// What prints every thread's stack (`luna_loader::dump_stacks`,
/// [`stacks_with`]).
static STACKS: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Keeps `dump` for [`stacks`].
pub(crate) fn stacks_with(dump: fn()) {
    let _ = STACKS.set(dump);
}

/// Every thread's stack, once per run: where each thread waits during a
/// stall (at a lock of ours, the title's, or in the system). At the second
/// report of a stall, three times `LARP_STALL_S` without a frame: a
/// title that has stopped for good says nothing else, and no debugger
/// attaches from outside under Proton. `LARP_STACKS` (diagnostics
/// builds) prints them at set times instead.
fn stacks(why: &str) {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(dump) = STACKS.get() else { return };
    if DONE.swap(true, Relaxed) {
        return;
    }
    tracing::warn!("stall: {why}; every thread's stack follows (said once)");
    dump();
}

/// The name a thread was given (`SetThreadDescription`), if any.
fn name_of(thread: u32) -> String {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };
    // SAFETY: a handle opened and closed here; the description is the
    // system's string, freed with `LocalFree`.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, thread);
        if handle.is_null() {
            return String::new();
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        let ok = GetThreadDescription(handle, &mut text) >= 0 && !text.is_null();
        let mut name = String::new();
        if ok {
            let mut n = 0;
            while *text.add(n) != 0 && n < 256 {
                n += 1;
            }
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            windows_sys::Win32::Foundation::LocalFree(text.cast());
        }
        CloseHandle(handle);
        name
    }
}

/// Says what every thread with a slot is waiting for, and the locks'
/// state, under `why`.
pub(crate) fn say(why: &str) {
    let now = now_ms();
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    let mut lines = Vec::new();
    let mut idle = 0;
    for s in &SLOT[..taken] {
        let generation = s.generation.load(Relaxed);
        let what = Doing::from(s.what.load(Relaxed));
        match what {
            Doing::Nothing => continue,
            Doing::Idle => {
                idle += 1;
                continue;
            }
            _ => {}
        }
        let thread = s.thread.load(Relaxed);
        let arg = s.arg.load(Relaxed);
        let at = format!("at {arg:#x}");
        let line = format!(
            "thread {thread} \"{}\": {what:?} {at} for {} ms",
            name_of(thread),
            now.saturating_sub(s.since.load(Relaxed))
        );
        // Recycled under this report: not this thread's wait any more.
        if s.generation.load(Relaxed) == generation {
            lines.push(line);
        }
    }
    // What waiting queues hold: a title thread may wait for a fence whose
    // signal a queue holds behind a wait (`crate::queue::held_report`).
    let queues = crate::queue::held_report();
    let locks = crate::watch::locks_state();
    let taker = |w: usize| {
        let (t, at) = (TAKER[w][0].load(Relaxed), TAKER[w][1].load(Relaxed));
        format!(
            "last taken by thread {t} \"{}\" {} ms ago",
            name_of(t as u32),
            now.saturating_sub(at)
        )
    };
    let head = format!(
        "stall: {why}; {}; {} threads of ours noted a wait ({idle} more idle); guards' lock {} ({}), journal's {} ({}); {}",
        crate::host::submitting_now(),
        lines.len(),
        if locks.0 { "held" } else { "free" },
        taker(0),
        if locks.1 { "held" } else { "free" },
        taker(1),
        locks.2
    );
    // Into a file of its own first (`stalls.log` in `LARP_DATA_DIR`):
    // if what stopped the title is the log itself (a writer that no
    // longer reads the output), the lines below never come out.
    if let Some(dir) = luna_core::config::env_var_os("DATA_DIR") {
        use std::io::Write;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(std::path::Path::new(&dir).join("stalls.log"))
        {
            let _ = writeln!(file, "{head}");
            for line in lines.iter().chain(&queues) {
                let _ = writeln!(file, "  {line}");
            }
        }
    }
    tracing::warn!("{head}");
    for line in lines.iter().chain(&queues) {
        tracing::warn!("  stall: {line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_stall_s_reads_a_padded_number_and_defaults_to_20() {
        assert_eq!(parse_stall_s(None), 20);
        assert_eq!(parse_stall_s(Some("30")), 30);
        assert_eq!(parse_stall_s(Some(" 30 ")), 30);
        assert_eq!(parse_stall_s(Some("0 ")), 0); // padded 0 still disables: start() checks == 0
        assert_eq!(parse_stall_s(Some("soon")), 20);
        assert_eq!(parse_stall_s(Some("-1")), 20);
    }

    #[test]
    fn watcher_reports_spawn_failure_without_touching_coarse() {
        assert!(!start_watcher(|| {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "no thread",
            ))
        }));
    }

    #[test]
    fn watcher_reports_spawn_success() {
        assert!(start_watcher(|| std::thread::Builder::new().spawn(|| {})));
    }

    #[test]
    fn slots_are_reclaimed_by_short_lived_threads() {
        // More threads than slots, one after another: each ending
        // thread gives its slot back for the next. (A spawn that finds
        // every slot held by long-lived threads of the running suite
        // is retried: exhaustion notes nothing, it never blocks.)
        for _ in 0..300 {
            let mut noted = false;
            for _ in 0..100 {
                noted = std::thread::spawn(|| doing(Doing::Idle, 0).before.is_some())
                    .join()
                    .unwrap();
                if noted {
                    break;
                }
            }
            assert!(noted, "every short-lived thread got a slot");
        }
        assert!((TAKEN.load(Relaxed) as usize) <= SLOTS);
    }

    #[test]
    fn slot_reuse_caps_at_slots_under_a_barrier_of_threads() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        use std::time::{Duration, Instant};
        let acquired = AtomicUsize::new(0);
        let missed = AtomicUsize::new(0);
        let release = AtomicBool::new(false);
        let indices: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..260 {
                scope.spawn(|| {
                    let Some(slot) = slot() else {
                        missed.fetch_add(1, Relaxed);
                        return;
                    };
                    let index = ((slot as *const Slot) as usize - (SLOT.as_ptr() as usize))
                        / std::mem::size_of::<Slot>();
                    indices.lock().unwrap().push(index);
                    acquired.fetch_add(1, Relaxed);
                    while !release.load(Relaxed) {
                        std::thread::yield_now();
                    }
                    // Give the slot back explicitly (thread end would).
                    MINE.with(|mine| *mine.borrow_mut() = None);
                });
            }
            // Every thread has been answered (a slot held, or none
            // left). Holders keep theirs until `release`, so at most
            // SLOTS of the 260 hold one and the rest missed — however
            // many slots threads of the running suite hold besides.
            let deadline = Instant::now() + Duration::from_secs(30);
            while acquired.load(Relaxed) + missed.load(Relaxed) < 260 {
                if Instant::now() >= deadline {
                    release.store(true, Relaxed);
                    panic!(
                        "only {} of 260 threads answered",
                        acquired.load(Relaxed) + missed.load(Relaxed)
                    );
                }
                std::thread::yield_now();
            }
            release.store(true, Relaxed);
        });
        let indices = indices.lock().unwrap();
        assert_eq!(
            indices.len() + missed.load(Relaxed),
            260,
            "every thread was answered"
        );
        assert!(
            missed.load(Relaxed) >= 260 - SLOTS,
            "at most SLOTS threads held a slot at once"
        );
        assert!(indices.iter().all(|&i| i < SLOTS));
        let distinct: std::collections::HashSet<usize> = indices.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            indices.len(),
            "no two holders shared a slot"
        );
        assert!((TAKEN.load(Relaxed) as usize) <= SLOTS, "the counter caps");
    }
}
