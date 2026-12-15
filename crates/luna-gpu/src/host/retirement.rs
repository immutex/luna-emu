//! GPU flight retirement, submit registration guard, bounded COM reaper, and host RAM/clock tracking.

use super::*;

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
pub(super) static RETIRED: Mutex<std::collections::BTreeMap<u64, Vec<Retired>>> =
    Mutex::new(std::collections::BTreeMap::new());
/// Count of objects currently stored in [`RETIRED`] and [`RETIRED_RELEASE`],
/// updated under their mutexes so [`retired_waiting`] can return `0` lock-free
/// when truly idle.
pub(super) static RETIRED_QUEUED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// Submissions started and finished (waited for).
pub(super) static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Packed pre-[`STARTED`] registration and idle retire-gate state:
/// - bits `0..40` (`& REG_TOKEN_MASK`): monotonic submit registration token issued atomically
///   with the active pre-[`STARTED`] submitter count increment on [`enter_submit_guard`] entry;
/// - bits `40..52` (`& REG_COUNT_MASK`, `>> REG_SHIFT`): count of [`Host::submit`] /
///   [`Host::execute_own`] calls currently between [`enter_submit_guard`] entry and post-stamp
///   completion;
/// - bits `52..64` (`& RETIRE_GATE_MASK`, `>> RETIRE_GATE_SHIFT`): re-entrant idle retire-gate
///   depth held across inline `drop(object)` in [`retire`] and [`retire_release`] (re-entrant so
///   completion drops such as `rt::Remake::drop` that recursively call [`retire`] stay lock-free
///   without self-deadlocking while keeping new submitters blocked until the outermost idle drop
///   finishes).
pub(super) static REGISTERING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) const REG_SHIFT: u32 = 40;
pub(super) const REG_ONE: u64 = 1u64 << REG_SHIFT;
pub(super) const REG_TOKEN_MASK: u64 = (1u64 << REG_SHIFT) - 1;
pub(super) const REG_COUNT_MAX: u64 = (1u64 << 12) - 1;
pub(super) const REG_COUNT_MASK: u64 = REG_COUNT_MAX << REG_SHIFT;
pub(super) const RETIRE_GATE_SHIFT: u32 = 52;
pub(super) const RETIRE_GATE_ONE: u64 = 1u64 << RETIRE_GATE_SHIFT;
pub(super) const RETIRE_GATE_MAX: u64 = (1u64 << 12) - 1;
pub(super) const RETIRE_GATE_MASK: u64 = RETIRE_GATE_MAX << RETIRE_GATE_SHIFT;
const _: () = {
    assert!((REG_TOKEN_MASK & REG_COUNT_MASK) == 0);
    assert!((REG_TOKEN_MASK & RETIRE_GATE_MASK) == 0);
    assert!((REG_COUNT_MASK & RETIRE_GATE_MASK) == 0);
    assert!((REG_TOKEN_MASK | REG_COUNT_MASK | RETIRE_GATE_MASK) == u64::MAX);
};

#[inline]
pub(super) const fn reg_count(raw: u64) -> u64 {
    (raw & REG_COUNT_MASK) >> REG_SHIFT
}

#[inline]
pub(super) const fn retire_gate_count(raw: u64) -> u64 {
    (raw & RETIRE_GATE_MASK) >> RETIRE_GATE_SHIFT
}

#[cfg(test)]
#[inline]
pub(super) fn registering_count() -> usize {
    reg_count(REGISTERING.load(Ordering::SeqCst)) as usize
}

#[cfg(test)]
#[inline]
pub(super) fn retire_gate_depth() -> usize {
    retire_gate_count(REGISTERING.load(Ordering::SeqCst)) as usize
}

/// Panic-safe RAII guard holding one unit of [`RETIRE_GATE_ONE`] in [`REGISTERING`]
/// until the inline idle `drop(object)` has finished.
pub(super) struct IdleRetireGateGuard;

impl Drop for IdleRetireGateGuard {
    fn drop(&mut self) {
        REGISTERING.fetch_sub(RETIRE_GATE_ONE, Ordering::SeqCst);
    }
}

/// Lock-free idle retire gate acquisition.
///
/// Soundness under the `SeqCst` total order:
/// - `compare_exchange` increments `retire_gate_count` only when `reg_count == 0` (and below
///   [`RETIRE_GATE_MAX`]).
/// - Any submitter that exited `reg_count` earlier released [`DisarmRegisteringOnDrop`] strictly
///   after advancing [`STARTED`] in [`ActiveGuard::advance_started`] (or aborted in
///   [`ActiveGuard::drop`] under [`SUBMIT_WINDOW`] without submitting), so its [`STARTED`] update
///   is visible to the post-CAS `STARTED <= FINISHED` check.
/// - While `retire_gate_count > 0`, no new submitter can pass [`enter_submit_guard`]'s gate CAS,
///   so [`STARTED`] cannot advance and no new submission can begin using host resources until
///   [`IdleRetireGateGuard`] drops strictly after `drop(object)` completes.
#[inline]
pub(super) fn try_enter_idle_retire_gate() -> Option<IdleRetireGateGuard> {
    if STARTED.load(Ordering::SeqCst) > FINISHED.load(Ordering::SeqCst) {
        return None;
    }
    let guard = loop {
        let cur = REGISTERING.load(Ordering::SeqCst);
        if reg_count(cur) != 0 || retire_gate_count(cur) >= RETIRE_GATE_MAX {
            return None;
        }
        #[cfg(test)]
        run_retire_after_zero_reg_hook();
        if REGISTERING
            .compare_exchange(
                cur,
                cur + RETIRE_GATE_ONE,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            break IdleRetireGateGuard;
        }
        std::hint::spin_loop();
    };
    if STARTED.load(Ordering::SeqCst) <= FINISHED.load(Ordering::SeqCst) {
        Some(guard)
    } else {
        drop(guard);
        None
    }
}

pub(super) struct SubmitWindow {
    pub(super) active: Vec<u64>,
    pub(super) retired_contiguous: u64,
    pub(super) retired_out_of_order: Vec<u64>,
    pub(super) pending_retired: Vec<(u64, Retired)>,
    pub(super) pending_release: Vec<ReleaseEntry>,
}

impl SubmitWindow {
    pub(super) const fn new() -> Self {
        Self {
            active: Vec::new(),
            retired_contiguous: 0,
            retired_out_of_order: Vec::new(),
            pending_retired: Vec::new(),
            pending_release: Vec::new(),
        }
    }

    pub(super) fn complete_token(&mut self, token: u64) {
        if let Some(pos) = self.active.iter().position(|&t| t == token) {
            self.active.swap_remove(pos);
        }
        if token == self.retired_contiguous + 1 {
            self.retired_contiguous = token;
            while let Some(pos) = self
                .retired_out_of_order
                .iter()
                .position(|&t| t == self.retired_contiguous + 1)
            {
                self.retired_out_of_order.swap_remove(pos);
                self.retired_contiguous += 1;
            }
        } else if token > self.retired_contiguous + 1 {
            self.retired_out_of_order.push(token);
        }
    }

    pub(super) fn drain_ready(&mut self) -> (Vec<Retired>, Vec<ReleaseEntry>) {
        let settled = self.retired_contiguous;
        let ready_retired = if self.pending_retired.is_empty() {
            Vec::new()
        } else {
            let (ready, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending_retired)
                .into_iter()
                .partition(|(need, _)| *need <= settled);
            self.pending_retired = keep;
            ready.into_iter().map(|(_, obj)| obj).collect()
        };
        let ready_release = if self.pending_release.is_empty() {
            Vec::new()
        } else {
            let (ready, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending_release)
                .into_iter()
                .partition(|(need, ..)| *need <= settled);
            self.pending_release = keep;
            ready
        };
        (ready_retired, ready_release)
    }
}

pub(super) static SUBMIT_WINDOW: Mutex<SubmitWindow> = Mutex::new(SubmitWindow::new());

pub(super) struct DisarmRegisteringOnDrop;

impl Drop for DisarmRegisteringOnDrop {
    fn drop(&mut self) {
        REGISTERING.fetch_sub(REG_ONE, Ordering::SeqCst);
    }
}

pub(super) struct ActiveGuard {
    pub(super) token: Option<u64>,
}

impl ActiveGuard {
    pub(super) fn advance_started(mut self) -> u64 {
        let token = self
            .token
            .take()
            .expect("active submit guard already consumed");
        let _disarm = DisarmRegisteringOnDrop;
        let (number, ready_retired, ready_release) = {
            let mut win = SUBMIT_WINDOW.lock_or_poison();
            let number = STARTED.fetch_add(1, Ordering::SeqCst) + 1;
            win.complete_token(token);
            let (ready_retired, ready_release) = win.drain_ready();
            (number, ready_retired, ready_release)
        };
        stamp_ready_retirements(number, ready_retired, ready_release);
        number
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        let Some(token) = self.token.take() else {
            return;
        };
        let _disarm = DisarmRegisteringOnDrop;
        let (stamp, ready_retired, ready_release) = {
            let mut win = SUBMIT_WINDOW.lock_or_poison();
            win.complete_token(token);
            let stamp = STARTED.load(Ordering::SeqCst);
            let (ready_retired, ready_release) = win.drain_ready();
            (stamp, ready_retired, ready_release)
        };
        if ready_retired.is_empty() && ready_release.is_empty() {
            return;
        }
        if stamp <= FINISHED.load(Ordering::SeqCst) {
            drop((ready_retired, ready_release));
        } else {
            stamp_ready_retirements(stamp, ready_retired, ready_release);
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GuardHookStage {
    BlockedOnRetireGate,
    BeforeLock,
    AfterLock,
    AfterActivePush,
}

#[cfg(test)]
thread_local! {
    pub(super) static ENTER_SUBMIT_GUARD_HOOK: std::cell::Cell<Option<(GuardHookStage, Box<dyn FnOnce()>)>> =
        const { std::cell::Cell::new(None) };
    pub(super) static RETIRE_ENTRY_HOOK: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
    pub(super) static RETIRE_AFTER_ZERO_REG_HOOK: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn run_enter_submit_guard_hook(stage: GuardHookStage) {
    ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
        if let Some((wanted, hook)) = slot.take() {
            if wanted == stage {
                hook();
            } else {
                slot.set(Some((wanted, hook)));
            }
        }
    });
}

#[cfg(test)]
pub(super) fn run_retire_entry_hook() {
    if let Some(hook) = RETIRE_ENTRY_HOOK.with(|slot| slot.take()) {
        hook();
    }
}

#[cfg(test)]
pub(super) fn run_retire_after_zero_reg_hook() {
    if let Some(hook) = RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| slot.take()) {
        hook();
    }
}

pub(super) fn enter_submit_guard() -> ActiveGuard {
    let mut spins = 0u32;
    let token = loop {
        let cur = REGISTERING.load(Ordering::SeqCst);
        if retire_gate_count(cur) != 0 || reg_count(cur) >= REG_COUNT_MAX {
            #[cfg(test)]
            if retire_gate_count(cur) != 0 {
                run_enter_submit_guard_hook(GuardHookStage::BlockedOnRetireGate);
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            continue;
        }
        assert!(
            (cur & REG_TOKEN_MASK) < REG_TOKEN_MASK,
            "REGISTERING token overflow"
        );
        if REGISTERING
            .compare_exchange(cur, cur + REG_ONE + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            break (cur & REG_TOKEN_MASK) + 1;
        }
        std::hint::spin_loop();
    };
    let guard = ActiveGuard { token: Some(token) };
    #[cfg(test)]
    run_enter_submit_guard_hook(GuardHookStage::BeforeLock);
    let mut win = SUBMIT_WINDOW.lock_or_poison();
    #[cfg(test)]
    run_enter_submit_guard_hook(GuardHookStage::AfterLock);
    win.active.push(token);
    #[cfg(test)]
    run_enter_submit_guard_hook(GuardHookStage::AfterActivePush);
    drop(win);
    guard
}

pub(super) fn stamp_ready_retirements(
    stamp: u64,
    ready_retired: Vec<Retired>,
    ready_release: Vec<ReleaseEntry>,
) {
    if !ready_retired.is_empty() {
        let drop_now = {
            let mut retired = RETIRED.lock_or_poison();
            if stamp <= FINISHED.load(Ordering::SeqCst) {
                ready_retired
            } else {
                let count = ready_retired.len();
                retired.entry(stamp).or_default().extend(ready_retired);
                RETIRED_QUEUED.fetch_add(count, Ordering::SeqCst);
                Vec::new()
            }
        };
        drop(drop_now);
    }
    if !ready_release.is_empty() {
        let drop_now = {
            let mut retired = RETIRED_RELEASE.lock_or_poison();
            if stamp <= FINISHED.load(Ordering::SeqCst) {
                ready_release
            } else {
                let count = ready_release.len();
                retired.entry(stamp).or_default().extend(
                    ready_release
                        .into_iter()
                        .map(|(_, bytes, obj)| (stamp, bytes, obj)),
                );
                RETIRED_QUEUED.fetch_add(count, Ordering::SeqCst);
                Vec::new()
            }
        };
        drop(drop_now);
    }
}

/// Host submissions started so far, and the number up to which they have
/// finished: what is noted at the first is read by no list the card may
/// still run once the second has reached it.
pub(crate) fn submissions() -> (u64, u64) {
    (
        STARTED.load(Ordering::Acquire),
        FINISHED.load(Ordering::Acquire),
    )
}

/// A list of ours sent ahead of a submission, open, and the lease of the
/// allocator it records from (`crate::allocators`).
pub(crate) type Small = (crate::allocators::Lease, ID3D12GraphicsCommandList);

/// A retired object, dropped on whatever thread finishes the submission.
pub(super) struct Retired(#[allow(dead_code)] pub(super) Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// [`now_ms`] as it was last moved ([`tick`]): at every submission, at
/// every frame begun and every 100 ms by the thread that watches for stalls
/// (`crate::stall`). 0: not moved yet. A host object is noted as used at
/// every bind that names it (a run's profile: the clock was 4% of the
/// recording threads' samples), for an idle time of seconds.
pub(super) static COARSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves [`COARSE_MS`] to the clock (never back, whichever thread moves it
/// last).
pub(crate) fn tick() {
    COARSE_MS.fetch_max(now_ms(), Ordering::Relaxed);
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start, by [`COARSE_MS`] (the clock itself until that is
/// first moved). Host copies of title memory and host textures note when
/// they were last used with it.
pub(crate) fn moment() -> u64 {
    let ms = match COARSE_MS.load(Ordering::Relaxed) {
        0 => now_ms(),
        ms => ms,
    };
    (crate::frame::current() << 32) | ((ms / 100) & 0xffff_ffff)
}

/// A number no earlier call gave, never 0: what a container of the bind
/// path's takes each time it is emptied (a host list's [`HostList::id`] at
/// its reset), so that a note of the number says "this container, with
/// nothing emptied since", whichever list or state is pooled and used again.
pub(crate) fn fresh_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Notes in `used` that it was used at this [`moment`]: stored only where
/// that changes, so that threads binding the same object within a tenth of
/// a second read its line and leave it shared.
pub(crate) fn note_used(used: &std::sync::atomic::AtomicU64) {
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
    }
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Whether a cached `GlobalMemoryStatusEx` sample taken at `at` is still fresh
/// at `now` (within 1 second).
fn headroom_cache_fresh(at: u64, now: u64) -> bool {
    now.saturating_sub(at) < 1_000
}

/// Host memory headroom `(avail_phys_bytes, avail_pagefile_bytes)` from
/// `GlobalMemoryStatusEx`, cached for 1 second across all callers
/// (`host_ram_ok`, `ram_idle_ms`, and `textures::mips::detile::staged_cap`)
/// so hot card-copy and texture-staging decisions do not issue uncached Win32
/// syscalls.
pub(crate) fn memory_headroom() -> Option<(u64, u64)> {
    static CACHE: Mutex<Option<(u64, Option<(u64, u64)>)>> = Mutex::new(None);
    let now = now_ms();
    {
        let cache = CACHE.lock_or_poison();
        if let Some((at, sample)) = *cache
            && headroom_cache_fresh(at, now)
        {
            return sample;
        }
    }
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let sample = (unsafe { GlobalMemoryStatusEx(&mut m) } != 0)
        .then_some((m.ullAvailPhys, m.ullAvailPageFile));
    *CACHE.lock_or_poison() = Some((now, sample));
    sample
}

/// Available physical RAM on the host in bytes, cached for 1 second via
/// [`memory_headroom`].
pub(crate) fn available_physical_ram() -> Option<u64> {
    memory_headroom().map(|(phys, _)| phys)
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (loose
/// shadows), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// Until this moment ([`now_ms`]) the host is short of memory
/// ([`relieve`]); 0: it has not been.
static RELIEF_UNTIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host refused memory in the last three seconds ([`relieve`]):
/// idle host copies of title memory then go after the shortest wait
/// (`crate::shadow::let_go_idle`).
pub(crate) fn relieving() -> bool {
    relieving_at(RELIEF_UNTIL.load(Ordering::Relaxed), now_ms())
}

/// [`relieving`] at `now` with relief lasting until `until` (0: never
/// asked for).
fn relieving_at(until: u64, now: u64) -> bool {
    until != 0 && now < until
}

/// The host refused memory (`E_OUTOFMEMORY`): the command allocators kept
/// reset for reuse go now (`crate::allocators::relieve`). Nothing else is
/// freed here. For the three seconds after, the sweep before a submission
/// (`crate::shadow::let_go_idle`, once a second at most) takes the
/// shortest idle wait for host copies of title memory; a copy still has to
/// have been idle that long and for four frames, and its memory comes
/// back only when the submissions that use it have finished. Only what
/// nothing holds goes, and only under locks that are taken last (the
/// allocators' free list), so it may be called with any lock of the layer
/// held.
pub(crate) fn relieve() {
    RELIEF_UNTIL.store(now_ms() + 3_000, Ordering::Relaxed);
    let allocators = crate::allocators::relieve();
    static TOLD: AtomicU32 = AtomicU32::new(0);
    if TOLD.fetch_add(1, Ordering::Relaxed) < 32 {
        tracing::warn!(
            free_allocators = allocators,
            "out of host memory: kept command allocators let go, idle host copies go sooner; trying again"
        );
    }
}

/// `E_OUTOFMEMORY`, the only refusal [`again_on_oom`] tries again.
const OOM: windows::core::HRESULT = windows::core::HRESULT(crate::object::E_OUTOFMEMORY);

/// The waits, in milliseconds, before each new try of [`again_on_oom`]:
/// five tries over about two seconds (the card finishing work gives memory
/// back too).
const OOM_WAITS_MS: [u64; 5] = [10, 50, 200, 500, 1_000];

/// `make` again after [`relieve`] while the host refuses it for lack of
/// memory (`E_OUTOFMEMORY` only: a removed device, an invalid call or any
/// other refusal is returned at once), up to five times over about two
/// seconds; then its last result.
pub(crate) fn again_on_oom<T>(
    make: impl FnMut() -> windows::core::Result<T>,
) -> windows::core::Result<T> {
    again_on_oom_with(make, relieve, |ms| {
        std::thread::sleep(std::time::Duration::from_millis(ms))
    })
}

/// [`again_on_oom`] with its relief and its wait given.
fn again_on_oom_with<T>(
    mut make: impl FnMut() -> windows::core::Result<T>,
    mut relieve: impl FnMut(),
    mut wait: impl FnMut(u64),
) -> windows::core::Result<T> {
    let mut result = make();
    for ms in OOM_WAITS_MS {
        match &result {
            Err(e) if e.code() == OOM => {
                relieve();
                wait(ms);
                result = make();
            }
            _ => break,
        }
    }
    result
}

#[cfg(test)]
mod oom_tests {
    use super::*;

    #[test]
    fn relief_lasts_until_its_moment_and_is_off_when_never_asked_for() {
        assert!(!relieving_at(0, 0));
        assert!(!relieving_at(0, 5_000));
        assert!(relieving_at(8_000, 5_000));
        assert!(relieving_at(8_000, 7_999));
        assert!(!relieving_at(8_000, 8_000));
        assert!(!relieving_at(8_000, 9_000));
    }

    /// The real relief: asking for it turns the three seconds on (the
    /// free allocators it lets go are none in a test). Nothing turns them
    /// off again but time, so no other test can make this one fail.
    #[test]
    fn relieve_turns_relief_on() {
        relieve();
        assert!(relieving());
    }

    fn refused(code: u32) -> windows::core::Error {
        windows::core::Error::from(windows::core::HRESULT(code as i32))
    }

    #[test]
    fn only_out_of_memory_is_tried_again() {
        // E_INVALIDARG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_HUNG.
        for code in [0x8007_0057_u32, 0x887A_0005, 0x887A_0006] {
            let (mut tries, mut relieved) = (0, 0);
            let r: windows::core::Result<()> = again_on_oom_with(
                || {
                    tries += 1;
                    Err(refused(code))
                },
                || relieved += 1,
                |_| {},
            );
            assert_eq!(r.unwrap_err().code().0 as u32, code);
            assert_eq!((tries, relieved), (1, 0), "{code:#x}");
        }
    }

    #[test]
    fn out_of_memory_is_relieved_and_tried_again_until_made() {
        let (mut tries, mut relieved, mut waited) = (0, 0, Vec::new());
        let r = again_on_oom_with(
            || {
                tries += 1;
                if tries < 3 {
                    Err(refused(0x8007_000E))
                } else {
                    Ok(7)
                }
            },
            || relieved += 1,
            |ms| waited.push(ms),
        );
        assert_eq!(r.unwrap(), 7);
        assert_eq!((tries, relieved), (3, 2));
        assert_eq!(waited, [10, 50]);
    }

    #[test]
    fn out_of_memory_is_tried_again_five_times_at_most() {
        let (mut tries, mut relieved, mut waited) = (0, 0, 0);
        let r: windows::core::Result<()> = again_on_oom_with(
            || {
                tries += 1;
                Err(refused(0x8007_000E))
            },
            || relieved += 1,
            |ms| waited += ms,
        );
        assert_eq!(r.unwrap_err().code(), OOM);
        assert_eq!((tries, relieved, waited), (6, 5, 1_760));
    }

    #[test]
    fn a_later_other_refusal_ends_the_tries() {
        let mut tries = 0;
        let r: windows::core::Result<()> = again_on_oom_with(
            || {
                tries += 1;
                Err(refused(if tries == 1 { 0x8007_000E } else { 0x887A_0005 }))
            },
            || {},
            |_| {},
        );
        assert_eq!(r.unwrap_err().code().0 as u32, 0x887A_0005);
        assert_eq!(tries, 2);
    }
}

/// The least free physical RAM, in MiB, for making new host copies
/// (`LARP_HOST_RAM_FLOOR_MB`, default 768; `0` turns the gate off).
/// Ported from Kelvaroq's 0091 host RAM floor: a run there died
/// `E_OUTOFMEMORY` with commit still showing 1,682 MB free but only
/// 147 MB of RAM resident — commit charge is not the resource that ran
/// out.
pub(super) fn host_ram_floor_mb() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        host_ram_floor_from(
            luna_core::config::env_var_result("HOST_RAM_FLOOR_MB")
                .ok()
                .as_deref(),
        )
    })
}

/// `LARP_HOST_RAM_FLOOR_MB`'s value: the megabyte count it parses to
/// (default 768, junk reads as the default).
pub(super) fn host_ram_floor_from(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(768)
        .min(1 << 26)
}

/// Whether new host copies may be made with `avail` bytes of free
/// physical RAM: always when the floor is off or RAM could not be asked
/// (an unanswerable host counts as room, as in Kelvaroq's gate).
pub(super) fn host_ram_ok_for(avail: Option<u64>, floor_mb: u64) -> bool {
    floor_mb == 0 || avail.is_none_or(|a| (a >> 20) >= floor_mb)
}

/// Whether a new host copy may be made now: [`host_ram_ok_for`] at the
/// run's floor and the RAM available at this moment. Consulted only
/// where a copy is *optional* (a card-side shadow copy): paths that
/// return host memory (uploads) are never gated on it.
pub(crate) fn host_ram_ok() -> bool {
    host_ram_ok_for(available_physical_ram(), host_ram_floor_mb())
}

#[cfg(test)]
mod host_ram_floor_tests {
    use super::*;

    #[test]
    fn the_ram_floor_is_a_megabyte_count_with_a_sane_default() {
        assert_eq!(host_ram_floor_from(None), 768);
        assert_eq!(host_ram_floor_from(Some("512")), 512);
        assert_eq!(host_ram_floor_from(Some(" 0 ")), 0);
        assert_eq!(host_ram_floor_from(Some("soon")), 768);
    }

    #[test]
    fn the_measured_death_state_is_not_room() {
        // 147 MiB resident free with a 768 MiB floor: no new host copies.
        assert!(!host_ram_ok_for(Some(147 << 20), 768));
        assert!(host_ram_ok_for(Some(768 << 20), 768));
        assert!(!host_ram_ok_for(Some((768 << 20) - (1 << 20)), 768));
    }

    #[test]
    fn unknown_ram_and_a_zero_floor_count_as_room() {
        assert!(host_ram_ok_for(None, 768));
        assert!(host_ram_ok_for(Some(0), 0));
        assert!(host_ram_ok_for(None, 0));
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Whether [`Host::sweep`] should run [`sweep`] before a submission starts.
#[inline]
pub(super) fn should_sweep_before_submit(behind: bool, now: u64, last_swept: u64) -> bool {
    !behind || now > last_swept + SWEEP_SETTLE_MS
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory).
pub(super) fn sweep() {
    tick();
    // Staged views, every few frames (`crate::descriptor::stage`).
    crate::descriptor::stage::sweep();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::save_lists_soon();
    crate::descriptor::sweep_stale_kept();
    crate::shadow::let_go_idle();
    let finished = finished();
    crate::shadow::trim_uploads(finished, now);
    crate::heapfeed::trim_uploads(finished, now);
    crate::texevents::trim_uploads(finished, now);
    crate::pieces::trim_uploads(finished, now);
    trim_host_list_spares(now);
    crate::allocators::trim_idle(now);
    crate::heaps::trim_idle();
}

/// The number of the last submission finished (waited for, or landed).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// The number of the last submission started.
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// `LARP_D3D12_DEBUG`: whether the D3D12 debug layer is asked for. Read once
/// per run, so device creation and the pipeline watchdog see one answer.
pub(crate) fn d3d12_debug_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| luna_core::switch::on("LARP_D3D12_DEBUG"))
}

/// `LARP_D3D12_GBV`: whether GPU-based validation is asked for, which acts
/// only with the debug layer on ([`d3d12_debug_on`]). Read once per run.
pub(crate) fn d3d12_gbv_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| d3d12_debug_on() && luna_core::switch::on("LARP_D3D12_GBV"))
}

/// `LARP_NOTE_BUFFERS=1`: whether host objects of 1 MiB or more are
/// logged as they are made and as they go ([`note_buffer`], [`note_texture`]).
pub(super) fn notes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| luna_core::config::env_var_os("NOTE_BUFFERS").is_some_and(|v| v == "1"))
}

/// `LARP_NOTE_BUFFERS=1`: a log line for each host buffer of 1 MiB or
/// more as it is made (what it is for, its size, its address on the card),
/// and one as the host destroys it ([`Gone`]), to name the objects whose
/// memory a fault report's address lay in: the report lists every range
/// that ever held the address, with the times it was bound and unbound.
pub(crate) fn note_buffer(what: &'static str, buffer: &ID3D12Resource, size: u64) {
    if size < (1 << 20) || !notes_on() {
        return;
    }
    // SAFETY: a plain query of a buffer.
    let at = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        what,
        size,
        at = format_args!("{at:#x}"),
        "noted host objects: a buffer made"
    );
    Gone::attach(buffer, what, format!("size={size} at={at:#x}"));
}

/// `LARP_NOTE_BUFFERS=1`: as [`note_buffer`], for a host texture of 1 MiB
/// or more (by the host's allocation size). D3D12 gives a texture no address
/// on the card: the fault report names its range by the image's size, levels
/// and format, so its line gives those.
pub(crate) fn note_texture(what: &'static str, texture: &ID3D12Resource) {
    if !notes_on() {
        return;
    }
    let Some(host) = host() else { return };
    // SAFETY: plain queries of a live texture and the device.
    let (desc, size) = unsafe {
        let desc = texture.GetDesc();
        (
            desc,
            host.device
                .GetResourceAllocationInfo(0, &[desc])
                .SizeInBytes,
        )
    };
    if size < (1 << 20) {
        return;
    }
    let shape = format!(
        "size={size} {}x{}x{} levels={} format={} flags={:#x}",
        desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0, desc.Flags.0
    );
    tracing::debug!(what, "noted host objects: a texture made, {shape}");
    Gone::attach(texture, what, shape);
}

/// What a noted host object was, logged when the host destroys the object:
/// kept as private data of the object, which the host releases when it
/// destroys it, after it gave back the object's memory (vkd3d-proton
/// `d3d12_resource_destroy`, as D3D12 does). A minimal COM object: its first
/// field is the table of `IUnknown`'s three methods.
#[repr(C)]
pub(super) struct Gone {
    pub(super) methods: &'static GoneMethods,
    pub(super) refs: AtomicU32,
    pub(super) what: &'static str,
    pub(super) shape: String,
    /// The object, as [`LET_GO`] has it.
    #[cfg(feature = "diagnostics")]
    pub(super) object: usize,
}

#[repr(C)]
pub(super) struct GoneMethods {
    pub(super) query: unsafe extern "system" fn(
        *mut std::ffi::c_void,
        *const windows::core::GUID,
        *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT,
    pub(super) add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    pub(super) release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

/// The key of [`Gone`] in an object's private data.
pub(super) const GONE_KEY: windows::core::GUID =
    windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f14);

pub(super) static GONE_METHODS: GoneMethods = GoneMethods {
    query: Gone::query,
    add_ref: Gone::add_ref,
    release: Gone::release,
};

impl Gone {
    /// Gives `object` a [`Gone`] that logs `what` and `shape` when the host
    /// destroys it.
    pub(super) fn attach(object: &ID3D12Resource, what: &'static str, shape: String) {
        Gone::attach_as(object, &GONE_KEY, what, shape);
    }

    /// [`Gone::attach`] under `key`: an object has one `Gone` for each key.
    pub(super) fn attach_as(
        object: &ID3D12Resource,
        key: &windows::core::GUID,
        what: &'static str,
        shape: String,
    ) {
        let gone = Box::into_raw(Box::new(Gone {
            methods: &GONE_METHODS,
            refs: AtomicU32::new(1),
            what,
            shape,
            #[cfg(feature = "diagnostics")]
            object: object.as_raw() as usize,
        }));
        // SAFETY: a COM object of ours, its first field its method table;
        // the `IUnknown` made here owns the reference it was made with.
        let unknown = unsafe { windows::core::IUnknown::from_raw(gone.cast()) };
        // SAFETY: a plain call on a live object; the host takes a reference
        // of its own.
        if let Err(e) = unsafe { object.SetPrivateDataInterface(key, &unknown) } {
            tracing::warn!(error = %e, what, "noted host objects: one takes no private data; its end is not said");
        }
    }

    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller passes an interface id and a place for the answer.
        unsafe {
            if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                Gone::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        unsafe { &*this.cast::<Gone>() }
            .refs
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        let left = unsafe { &*this.cast::<Gone>() }
            .refs
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let gone = unsafe { Box::from_raw(this.cast::<Gone>()) };
            #[cfg(feature = "diagnostics")]
            if gone.what == crate::shows::WHAT {
                crate::shows::gone(gone.object, &gone.shape);
                return left;
            }
            tracing::debug!(
                what = gone.what,
                "noted host objects: one gone, {}",
                gone.shape
            );
            #[cfg(feature = "diagnostics")]
            if gone.what == LET_GO_WHAT {
                let mut let_go = LET_GO.lock_or_poison();
                if let Some(map) = let_go.as_mut() {
                    map.remove(&gone.object);
                    LET_GO_N.store(map.len(), Ordering::Relaxed);
                }
            }
        }
        left
    }
}

/// The key of `crate::shows`'s [`Gone`] in an object's private data.
#[cfg(feature = "diagnostics")]
pub(super) const SHOWN_KEY: windows::core::GUID =
    windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f16);

/// Diagnostics (`crate::shows`): `object`, written into a descriptor for
/// the first time, tells that record its end, with `shape`.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_shown(object: &ID3D12Resource, shape: String) {
    Gone::attach_as(object, &SHOWN_KEY, crate::shows::WHAT, shape);
}

/// Diagnostics: the host textures a freed slot's host slot showed when it
/// was made null with the slot still held back from the title's pool
/// (`crate::descriptor::host`, `HostHeap::make_from`; `crate::slotfree`),
/// by the object's address with what was said of it, from that null until
/// the host destroys the texture ([`Gone`] under [`LET_GO_KEY`]). A card
/// fault's dump has named destroyed textures of the sizes such nulls let
/// go, read by a program half a minute after: the lines say whether the
/// null is what ends the texture (who else holds it then), when the host
/// destroys it, and whether a slot is made of it again in between
/// ([`shown_after_let_go`]); named objects carry the null in their name,
/// so a dump says whether its texture is one of these.
#[cfg(feature = "diagnostics")]
pub(super) static LET_GO: Mutex<Option<FastMap<usize, String>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
pub(super) static LET_GO_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
pub(super) const LET_GO_WHAT: &str = "a texture let go at a held slot's null";
/// The key of [`LET_GO`]'s [`Gone`] in a texture's private data.
#[cfg(feature = "diagnostics")]
pub(super) const LET_GO_KEY: windows::core::GUID =
    windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f15);

/// Diagnostics ([`LET_GO`]): the host slot `slot` of the title slot at
/// `handle` is made null while the title's pool has not the slot back, and
/// lets go of `texture`, which it showed (the caller holds `texture` by a
/// reference of its own beside the slot's). `others`: the other slots of
/// the heap that keep the texture, how many and the first of them; asked
/// only when something beside the slot holds it, and at most
/// [`LET_GO_LOOKS`] times a frame (it walks the heap's slots).
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go_at_null(
    texture: &ID3D12Resource,
    slot: u32,
    handle: u64,
    showed: &str,
    others: impl FnOnce() -> (usize, Vec<u32>),
) {
    /// The walks of the heap a frame, and the lines since the start.
    const LET_GO_LOOKS: u64 = 8;
    const LET_GO_SAID: u64 = 4000;
    static LOOKS: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw = texture.as_raw() as usize;
    let frame = crate::frame::current();
    // (The slot's reference and the caller's.)
    let beside = references(texture).saturating_sub(2);
    // SAFETY: a plain query of a live texture.
    let d = unsafe { texture.GetDesc() };
    let shape = format!(
        "{}x{}x{} levels={} format={} flags={:#x}",
        d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0
    );
    let slots = if beside == 0 {
        "none looked for".to_string()
    } else {
        let look = {
            let mut looks = LOOKS.lock_or_poison();
            if looks.0 != frame {
                *looks = (frame, 0);
            }
            looks.1 += 1;
            looks.1 <= LET_GO_LOOKS
        };
        if look {
            let (n, first) = others();
            format!("{n} {first:?}")
        } else {
            "not looked for (the frame's walks are spent)".to_string()
        }
    };
    let said = format!(
        "slot {slot} at {handle:#x}, frame {frame}, {shape}, object {raw:#x}; it showed {showed}; references beside the slot's {beside} (other slots of the heap, lists, staged views, the texture's owner); other slots that keep it: {slots}"
    );
    let first = {
        let mut let_go = LET_GO.lock_or_poison();
        let map = let_go.get_or_insert_with(Default::default);
        let first = map.insert(raw, said.clone()).is_none();
        LET_GO_N.store(map.len(), Ordering::Relaxed);
        first
    };
    if SAID.fetch_add(1, Ordering::Relaxed) < LET_GO_SAID {
        tracing::trace!(
            "freed view slots: a held slot's null lets go of a host texture{}: {said}",
            if first {
                ""
            } else {
                " (let go by another such null before)"
            }
        );
    }
    if first {
        name(texture, || {
            format!("let go at null: slot {slot} frame {frame} {shape}")
        });
        Gone::attach_as(texture, &LET_GO_KEY, LET_GO_WHAT, said);
    }
}

/// Diagnostics ([`LET_GO`]): host slot `slot` is made of `texture`; said
/// if a held slot's null let go of that texture and the host has not
/// destroyed it since.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_after_let_go(texture: &ID3D12Resource, slot: u32, by: &str) {
    if LET_GO_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let let_go = LET_GO.lock_or_poison();
    if let Some(said) = let_go
        .as_ref()
        .and_then(|map| map.get(&(texture.as_raw() as usize)))
        && SAID.fetch_add(1, Ordering::Relaxed) < 400
    {
        tracing::debug!(
            "freed view slots: slot {slot} is made ({by}) of a host texture a held slot's null let go of (frame {}): {said}",
            crate::frame::current()
        );
    }
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    #[cfg(test)]
    run_retire_entry_hook();
    if let Some(_gate) = try_enter_idle_retire_gate() {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let started = {
        let mut win = SUBMIT_WINDOW.lock_or_poison();
        let last_token = REGISTERING.load(Ordering::SeqCst) & REG_TOKEN_MASK;
        if last_token > win.retired_contiguous {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            win.pending_retired
                .push((last_token, Retired(Box::new(object))));
            return;
        }
        STARTED.load(Ordering::SeqCst)
    };
    if started <= FINISHED.load(Ordering::SeqCst) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let drop_now = {
        let mut retired = RETIRED.lock_or_poison();
        if started <= FINISHED.load(Ordering::SeqCst) {
            Some(object)
        } else {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            retired
                .entry(started)
                .or_default()
                .push(Retired(Box::new(object)));
            RETIRED_QUEUED.fetch_add(1, Ordering::SeqCst);
            None
        }
    };
    if let Some(object) = drop_now {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
    }
}

/// Bounded background reaper for release-only GPU objects (upload buffers,
/// shadow Arcs) whose `Drop` performs only COM `Release()` / memory free —
/// never completion side effects such as `rt::Remake`.
pub(super) type ReleaseEntry = (u64, usize, Box<dyn std::any::Any + Send>);
pub(super) static RETIRED_RELEASE: Mutex<std::collections::BTreeMap<u64, Vec<ReleaseEntry>>> =
    Mutex::new(std::collections::BTreeMap::new());
/// Approximate upload bytes currently queued in `larp-reaper`; batches that
/// would push retained memory over `REAPER_BYTE_BUDGET` drop inline instead.
pub(super) static REAPER_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
pub(super) const REAPER_BYTE_BUDGET: usize = 64 * 1024 * 1024;

/// Deduplicates upload buffers by key and sums each unique buffer's width
/// once. A streaming burst queues thousands of uploads onto a handful of
/// arena buffers; retiring each duplicate separately enqueued one
/// synchronous `RETIRED` entry (and a COM release) per op.
fn dedup_buffers_by_key<T>(
    buffers: impl IntoIterator<Item = T>,
    mut key_of: impl FnMut(&T) -> usize,
    mut bytes_of: impl FnMut(&T) -> usize,
) -> (Vec<T>, usize) {
    let mut seen = crate::host::FastSet::default();
    let mut unique = Vec::new();
    let mut total_bytes = 0usize;
    for buffer in buffers {
        if seen.insert(key_of(&buffer)) {
            total_bytes = total_bytes.saturating_add(bytes_of(&buffer));
            unique.push(buffer);
        }
    }
    (unique, total_bytes)
}

/// Deduplicates upload `ID3D12Resource` handles by raw COM pointer and
/// retires them in one [`retire_release`] batch weighted by unique buffer
/// bytes.
pub(crate) fn retire_unique_upload_buffers(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let (unique, bytes) = dedup_buffers_by_key(
        buffers,
        |b| b.as_raw() as usize,
        |b| {
            // SAFETY: live D3D12 buffer resource.
            usize::try_from(unsafe { b.GetDesc() }.Width).unwrap_or(usize::MAX)
        },
    );
    if !unique.is_empty() {
        retire_release(bytes, unique);
    }
}

pub(crate) fn retire_release<T: Send + 'static>(bytes: usize, object: T) {
    #[cfg(test)]
    run_retire_entry_hook();
    if let Some(_gate) = try_enter_idle_retire_gate() {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let started = {
        let mut win = SUBMIT_WINDOW.lock_or_poison();
        let last_token = REGISTERING.load(Ordering::SeqCst) & REG_TOKEN_MASK;
        if last_token > win.retired_contiguous {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            win.pending_release
                .push((last_token, bytes, Box::new(object)));
            return;
        }
        STARTED.load(Ordering::SeqCst)
    };
    if started <= FINISHED.load(Ordering::SeqCst) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let drop_now = {
        let mut retired = RETIRED_RELEASE.lock_or_poison();
        if started <= FINISHED.load(Ordering::SeqCst) {
            Some(object)
        } else {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            retired
                .entry(started)
                .or_default()
                .push((started, bytes, Box::new(object)));
            RETIRED_QUEUED.fetch_add(1, Ordering::SeqCst);
            None
        }
    };
    if let Some(object) = drop_now {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
    }
}

pub(super) fn reaper_tx() -> Option<&'static std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>>
{
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>>> =
        OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<ReleaseEntry>)>(64);
        std::thread::Builder::new()
            .name("larp-reaper".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                while let Ok((bytes, batch)) = rx.recv() {
                    drop(batch);
                    if bytes != 0 {
                        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                    }
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

/// Drains all entries waiting on submissions `<= finished`, updating `RETIRED_QUEUED`.
/// Skips `split_off` when nothing is ready or when everything in `map` is ready.
fn take_settled<T>(
    map: &Mutex<std::collections::BTreeMap<u64, Vec<T>>>,
    finished: u64,
) -> std::collections::BTreeMap<u64, Vec<T>> {
    let mut retired = map.lock_or_poison();
    if retired.first_key_value().is_none_or(|(&k, _)| k > finished) {
        return std::collections::BTreeMap::new();
    }
    let done = if finished == u64::MAX
        || retired
            .last_key_value()
            .is_some_and(|(&k, _)| k <= finished)
    {
        std::mem::take(&mut *retired)
    } else {
        let keep = retired.split_off(&(finished + 1));
        std::mem::replace(&mut *retired, keep)
    };
    let count = done.values().map(Vec::len).sum::<usize>();
    if count != 0 {
        RETIRED_QUEUED.fetch_sub(count, Ordering::SeqCst);
    }
    done
}

/// Drops what waited for submissions up to `finished`.
/// `RETIRED` (which may hold completion actions like `rt::Remake`) is always
/// dropped synchronously before returning; `RETIRED_RELEASE` (release-only COM
/// uploads/shadows) is handed to the bounded `larp-reaper` worker when enabled
/// and within `REAPER_BYTE_BUDGET`, falling back to inline drop otherwise —
/// or dropped inline at once where `inline` (a frame reset / upscaler
/// switch, returning VRAM to WDDM before new render targets allocate).
pub(super) fn bury(finished: u64, inline: bool) {
    if RETIRED_QUEUED.load(Ordering::SeqCst) == 0 {
        return;
    }
    drop(take_settled(&RETIRED, finished));
    let ready = take_settled(&RETIRED_RELEASE, finished);
    if ready.is_empty() || inline {
        return;
    }
    let release_done: Vec<ReleaseEntry> = ready.into_values().flatten().collect();
    let batch_bytes = release_done
        .iter()
        .fold(0usize, |acc, (_, b, _)| acc.saturating_add(*b));
    send_or_drop_reaper(batch_bytes, release_done);
}

/// Offloads a settled release batch to the bounded async reaper when within
/// budget; otherwise drops inline.
fn send_or_drop_reaper(batch_bytes: usize, batch: Vec<ReleaseEntry>) {
    if batch_bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(batch_bytes, Ordering::Relaxed);
        if prev.saturating_add(batch_bytes) <= REAPER_BYTE_BUDGET {
            if let Err(
                std::sync::mpsc::TrySendError::Full((bytes, batch))
                | std::sync::mpsc::TrySendError::Disconnected((bytes, batch)),
            ) = tx.try_send((batch_bytes, batch))
            {
                if bytes != 0 {
                    REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                }
                drop(batch);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(batch_bytes, Ordering::Relaxed);
    }
    drop(batch);
}

/// Immediately offloads an already-settled release-only object to the async
/// reaper when within budget; else drops inline.
pub(crate) fn reap_now<T: Send + 'static>(bytes: usize, object: T) {
    if bytes <= REAPER_BYTE_BUDGET && reaper_tx().is_some() {
        send_or_drop_reaper(bytes, vec![(0, bytes, Box::new(object))]);
    } else {
        drop(object);
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
pub(super) static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line (`crate::shadow::memory_line`): the objects that
/// wait for a submission to finish now ([`RETIRED`], [`RETIRED_RELEASE`],
/// and any pre-[`STARTED`] [`SUBMIT_WINDOW`] items).
///
/// Lock-free when truly idle: masking [`REGISTERING`] to active submitter
/// count plus monotonic token (`ACTIVE_OR_TOKEN_MASK`) ignores concurrent idle
/// retire-gate depth; if `reg_count == 0` both before and after observing
/// `RETIRED_QUEUED == 0` with identical registration token, no submitter was
/// active or entered anywhere in that interval, so `SUBMIT_WINDOW` and
/// in-transit batches were empty at the instant `RETIRED_QUEUED == 0` was read.
pub(crate) fn retired_waiting() -> usize {
    const ACTIVE_OR_TOKEN_MASK: u64 = REG_COUNT_MASK | REG_TOKEN_MASK;
    let reg = REGISTERING.load(Ordering::SeqCst) & ACTIVE_OR_TOKEN_MASK;
    if reg_count(reg) == 0
        && RETIRED_QUEUED.load(Ordering::SeqCst) == 0
        && (REGISTERING.load(Ordering::SeqCst) & ACTIVE_OR_TOKEN_MASK) == reg
    {
        return 0;
    }
    let pending = if reg_count(reg) == 0
        && (REGISTERING.load(Ordering::SeqCst) & ACTIVE_OR_TOKEN_MASK) == reg
    {
        0
    } else {
        let win = SUBMIT_WINDOW.lock_or_poison();
        win.pending_retired.len() + win.pending_release.len()
    };
    let retired = RETIRED
        .lock_or_poison()
        .values()
        .map(Vec::len)
        .sum::<usize>();
    let release = RETIRED_RELEASE
        .lock_or_poison()
        .values()
        .map(Vec::len)
        .sum::<usize>();
    retired + release + pending
}

pub(super) fn try_enter_sweep(flag: &std::sync::atomic::AtomicBool) -> Option<SweepGuard<'_>> {
    if flag.swap(true, Ordering::Acquire) {
        None
    } else {
        Some(SweepGuard(flag))
    }
}

pub(super) struct SweepGuard<'a>(pub(super) &'a std::sync::atomic::AtomicBool);

impl Drop for SweepGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod execute_own_retirement_tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::{Duration, Instant};

    use super::*;

    static LOCK: Mutex<()> = Mutex::new(());

    struct StateGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        started: u64,
        finished: u64,
        registering: u64,
        retired_contiguous: u64,
    }

    impl StateGuard {
        fn clear_thread_hooks() {
            ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                let _ = slot.take();
            });
            RETIRE_ENTRY_HOOK.with(|slot| {
                let _ = slot.take();
            });
            RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                let _ = slot.take();
            });
        }

        fn enter(started: u64, finished: u64) -> Self {
            let lock = LOCK.lock_or_poison();
            Self::clear_thread_hooks();
            let prev_started = STARTED.swap(started, Ordering::SeqCst);
            let prev_finished = FINISHED.swap(finished, Ordering::SeqCst);
            let prev_registering = REGISTERING.swap(0, Ordering::SeqCst);
            let retired_contiguous = {
                let mut win = SUBMIT_WINDOW.lock_or_poison();
                let prev = win.retired_contiguous;
                win.retired_contiguous = 0;
                win.retired_out_of_order.clear();
                win.active.clear();
                win.pending_retired.clear();
                win.pending_release.clear();
                prev
            };
            {
                let mut retired = RETIRED.lock_or_poison();
                let mut release = RETIRED_RELEASE.lock_or_poison();
                retired.clear();
                release.clear();
                RETIRED_QUEUED.store(0, Ordering::SeqCst);
            }
            Self {
                _lock: lock,
                started: prev_started,
                finished: prev_finished,
                registering: prev_registering,
                retired_contiguous,
            }
        }
    }

    impl Drop for StateGuard {
        fn drop(&mut self) {
            Self::clear_thread_hooks();
            {
                let mut retired = RETIRED.lock_or_poison();
                let mut release = RETIRED_RELEASE.lock_or_poison();
                retired.clear();
                release.clear();
                RETIRED_QUEUED.store(0, Ordering::SeqCst);
            }
            {
                let mut win = SUBMIT_WINDOW.lock_or_poison();
                win.active.clear();
                win.retired_out_of_order.clear();
                win.pending_retired.clear();
                win.pending_release.clear();
                win.retired_contiguous = self.retired_contiguous;
            }
            REGISTERING.store(self.registering, Ordering::SeqCst);
            STARTED.store(self.started, Ordering::SeqCst);
            FINISHED.store(self.finished, Ordering::SeqCst);
        }
    }

    struct FlagOnDrop(Arc<AtomicBool>);
    impl Drop for FlagOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn wait_until(mut ready: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ready() {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    fn wait_for_flag(flag: &AtomicBool) -> bool {
        wait_until(|| flag.load(Ordering::SeqCst))
    }

    #[test]
    fn execute_own_active_guard_defers_retire_until_submission_finishes() {
        let _state = StateGuard::enter(10, 10);

        // Idle: immediate drop when no submit/execute_own is active and STARTED <= FINISHED.
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        let idle = Arc::new(AtomicBool::new(false));
        retire(FlagOnDrop(idle.clone()));
        assert!(idle.load(Ordering::SeqCst));

        // Simulate `execute_own` active before `STARTED` advances (`started == finished == 10`).
        let retired = Arc::new(AtomicBool::new(false));
        let retired_release = Arc::new(AtomicBool::new(false));
        let guard = enter_submit_guard();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);

        retire(FlagOnDrop(retired.clone()));
        retire_release(64, FlagOnDrop(retired_release.clone()));
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));
        assert!(
            super::super::clock::removal_context()
                .contains("retirement entries queued for numbered submissions now 0;")
        );

        // Advancing `STARTED` to 11 drains pending items and stamps them 11.
        assert_eq!(guard.advance_started(), 11);
        assert!(
            super::super::clock::removal_context()
                .contains("retirement entries queued for numbered submissions now 2;")
        );
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

        // `bury(10, ..)` must keep items stamped for submission 11; `bury(11, ..)` drops them.
        bury(10, false);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        FINISHED.store(11, Ordering::SeqCst);
        bury(11, false);
        assert!(retired.load(Ordering::SeqCst));
        assert!(wait_for_flag(&retired_release));
        assert!(
            super::super::clock::removal_context()
                .contains("retirement entries queued for numbered submissions now 0;")
        );

        // Unwind inside guarded scope releases pending items without stranding when idle.
        let unwound = Arc::new(AtomicBool::new(false));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = enter_submit_guard();
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
            retire(FlagOnDrop(unwound.clone()));
            panic!("simulated unwind before STARTED");
        }));
        assert!(panicked.is_err());
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert!(unwound.load(Ordering::SeqCst));
    }

    #[test]
    fn execute_own_active_guard_concurrent_retire_in_pre_started_window() {
        let _state = StateGuard::enter(20, 20);
        let entered_window = Arc::new(Barrier::new(2));
        let retired_queued = Arc::new(Barrier::new(2));
        let retired = Arc::new(AtomicBool::new(false));
        let retired_release = Arc::new(AtomicBool::new(false));

        let submitter = {
            let entered_window = Arc::clone(&entered_window);
            let retired_queued = Arc::clone(&retired_queued);
            std::thread::spawn(move || {
                let guard = enter_submit_guard();
                entered_window.wait();
                retired_queued.wait();
                assert_eq!(guard.advance_started(), 21);
            })
        };

        entered_window.wait();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
        retire(FlagOnDrop(retired.clone()));
        retire_release(128, FlagOnDrop(retired_release.clone()));
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));
        retired_queued.wait();
        submitter.join().unwrap();

        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert_eq!(STARTED.load(Ordering::SeqCst), 21);

        bury(20, false);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        FINISHED.store(21, Ordering::SeqCst);
        bury(21, false);
        assert!(retired.load(Ordering::SeqCst));
        assert!(wait_for_flag(&retired_release));
    }

    #[test]
    fn execute_own_active_guard_covers_multiple_concurrent_submitters_and_barging() {
        let _state = StateGuard::enter(30, 30);
        let both_entered = Arc::new(Barrier::new(3));
        let release_t1 = Arc::new(Barrier::new(2));
        let release_t2 = Arc::new(Barrier::new(2));
        let retired = Arc::new(AtomicBool::new(false));
        let retired_release = Arc::new(AtomicBool::new(false));

        let t1 = {
            let both_entered = Arc::clone(&both_entered);
            let release_t1 = Arc::clone(&release_t1);
            std::thread::spawn(move || {
                let g1 = enter_submit_guard();
                both_entered.wait();
                release_t1.wait();
                assert_eq!(g1.advance_started(), 32);
            })
        };
        let t2 = {
            let both_entered = Arc::clone(&both_entered);
            let release_t2 = Arc::clone(&release_t2);
            std::thread::spawn(move || {
                let g2 = enter_submit_guard();
                both_entered.wait();
                release_t2.wait();
                assert_eq!(g2.advance_started(), 33);
            })
        };

        both_entered.wait();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 2);
        retire(FlagOnDrop(retired.clone()));
        retire_release(128, FlagOnDrop(retired_release.clone()));
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        // Third submitter enters AFTER retire and barges ahead to claim submission 31 first.
        let barger = enter_submit_guard();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 3);
        assert_eq!(barger.advance_started(), 31);
        FINISHED.store(31, Ordering::SeqCst);
        bury(31, false);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        // T1 advances to 32 while T2 is still pre-STARTED; objects remain protected through 32.
        release_t1.wait();
        t1.join().unwrap();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
        FINISHED.store(32, Ordering::SeqCst);
        bury(32, false);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        // T2 finally claims 33; pending items stamp at 33 and survive until 33 completes.
        release_t2.wait();
        t2.join().unwrap();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert_eq!(STARTED.load(Ordering::SeqCst), 33);
        bury(32, false);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        FINISHED.store(33, Ordering::SeqCst);
        bury(33, false);
        assert!(retired.load(Ordering::SeqCst));
        assert!(wait_for_flag(&retired_release));
    }

    #[test]
    fn execute_own_retire_synchronizes_with_mid_registration_guard_entry() {
        fn check_mid_registration_window(
            base: u64,
            stage: GuardHookStage,
            do_retire: impl FnOnce(FlagOnDrop),
        ) {
            let _state = StateGuard::enter(base, base);
            let guard_paused = Arc::new(Barrier::new(2));
            let retire_entered = Arc::new(Barrier::new(2));
            let guard_ready = Arc::new(Barrier::new(2));
            let before_advance = Arc::new(Barrier::new(2));
            let dropped = Arc::new(AtomicBool::new(false));

            let submitter = {
                let guard_paused = Arc::clone(&guard_paused);
                let retire_entered = Arc::clone(&retire_entered);
                let guard_ready = Arc::clone(&guard_ready);
                let before_advance = Arc::clone(&before_advance);
                std::thread::spawn(move || {
                    ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                        slot.set(Some((
                            stage,
                            Box::new(move || {
                                assert_eq!(registering_count(), 1);
                                if stage == GuardHookStage::BeforeLock {
                                    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
                                }
                                guard_paused.wait();
                                retire_entered.wait();
                                for _ in 0..64 {
                                    std::thread::yield_now();
                                }
                            }),
                        )));
                    });
                    let guard = enter_submit_guard();
                    guard_ready.wait();
                    before_advance.wait();
                    assert_eq!(guard.advance_started(), base + 1);
                })
            };

            guard_paused.wait();
            assert!(try_enter_idle_retire_gate().is_none());
            RETIRE_ENTRY_HOOK.with(|slot| {
                slot.set(Some(Box::new(move || {
                    assert!(try_enter_idle_retire_gate().is_none());
                    retire_entered.wait();
                })));
            });

            do_retire(FlagOnDrop(Arc::clone(&dropped)));
            assert!(!dropped.load(Ordering::SeqCst));
            guard_ready.wait();
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
            assert_eq!(retired_waiting(), 1);

            before_advance.wait();
            submitter.join().unwrap();

            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
            assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
            bury(base, false);
            assert!(!dropped.load(Ordering::SeqCst));

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1, false);
            assert!(wait_for_flag(&dropped));
            assert_eq!(retired_waiting(), 0);
        }

        for (i, stage) in [
            GuardHookStage::BeforeLock,
            GuardHookStage::AfterLock,
            GuardHookStage::AfterActivePush,
        ]
        .into_iter()
        .enumerate()
        {
            let base = 40 + (i as u64) * 20;
            check_mid_registration_window(base, stage, retire);
            check_mid_registration_window(base + 10, stage, |item| retire_release(128, item));
        }
    }

    #[test]
    fn idle_fast_path_is_genuinely_lock_free_when_mutexes_are_held() {
        let _state = StateGuard::enter(120, 120);
        {
            let gate = try_enter_idle_retire_gate();
            assert!(gate.is_some());
            assert_eq!(retire_gate_depth(), 1);
        }
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

        let all_locked = Arc::new(Barrier::new(2));
        let release_all_locks = Arc::new(Barrier::new(2));

        let holder = {
            let all_locked = Arc::clone(&all_locked);
            let release_all_locks = Arc::clone(&release_all_locks);
            std::thread::spawn(move || {
                let win = SUBMIT_WINDOW.lock().unwrap();
                let retired = RETIRED.lock().unwrap();
                let release = RETIRED_RELEASE.lock().unwrap();
                all_locked.wait();
                release_all_locks.wait();
                drop((release, retired, win));
            })
        };

        all_locked.wait();

        // `retire`, `retire_release`, and `retired_waiting` must all complete
        // without locking `SUBMIT_WINDOW`, `RETIRED`, or `RETIRED_RELEASE` when
        // truly idle (all three mutexes are currently held by `holder`).
        let dropped_retired = Arc::new(AtomicBool::new(false));
        let dropped_release = Arc::new(AtomicBool::new(false));
        retire(FlagOnDrop(Arc::clone(&dropped_retired)));
        retire_release(64, FlagOnDrop(Arc::clone(&dropped_release)));
        assert!(dropped_retired.load(Ordering::SeqCst));
        assert!(dropped_release.load(Ordering::SeqCst));
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(retired_waiting(), 0);
        {
            // Holding an idle retire gate must not cause `retired_waiting()` to
            // fall back to locking `SUBMIT_WINDOW` / `RETIRED` / `RETIRED_RELEASE`.
            let _gate = try_enter_idle_retire_gate().expect("idle gate should enter");
            assert_eq!(retire_gate_depth(), 1);
            assert_eq!(retired_waiting(), 0);
        }
        assert_eq!(retire_gate_depth(), 0);

        release_all_locks.wait();
        holder.join().unwrap();

        // When an item IS queued in `RETIRED` (not truly idle) while no submitter
        // is registering, `retired_waiting` must NOT falsely return `0` and must
        // still avoid locking `SUBMIT_WINDOW`.
        STARTED.store(121, Ordering::SeqCst);
        let queued = Arc::new(AtomicBool::new(false));
        retire(FlagOnDrop(Arc::clone(&queued)));
        assert!(!queued.load(Ordering::SeqCst));

        let win_locked = Arc::new(Barrier::new(2));
        let release_win = Arc::new(Barrier::new(2));
        let win_holder = {
            let win_locked = Arc::clone(&win_locked);
            let release_win = Arc::clone(&release_win);
            std::thread::spawn(move || {
                let _win = SUBMIT_WINDOW.lock().unwrap();
                win_locked.wait();
                release_win.wait();
            })
        };
        win_locked.wait();
        assert_eq!(retired_waiting(), 1);
        release_win.wait();
        win_holder.join().unwrap();

        FINISHED.store(121, Ordering::SeqCst);
        bury(121, false);
        assert!(queued.load(Ordering::SeqCst));
        assert_eq!(retired_waiting(), 0);
    }

    #[test]
    fn concurrent_submit_registration_and_retire_stress_never_drops_early() {
        const MAX_RETIRES: usize = 6000;

        struct DropClearsAlive {
            idx: usize,
            alive: Arc<Vec<AtomicBool>>,
        }
        impl Drop for DropClearsAlive {
            fn drop(&mut self) {
                self.alive[self.idx].store(false, Ordering::SeqCst);
            }
        }

        let _state = StateGuard::enter(200, 200);
        let premature = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(
            (0..=MAX_RETIRES)
                .map(|_| AtomicBool::new(true))
                .collect::<Vec<_>>(),
        );
        let current_slot = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(4));
        let done = Arc::new(AtomicBool::new(false));
        let completions = Arc::new(Mutex::new((200u64, BTreeSet::<u64>::new())));

        let mut handles = Vec::new();
        for s in 0..2usize {
            let start = Arc::clone(&start);
            let alive = Arc::clone(&alive);
            let current_slot = Arc::clone(&current_slot);
            let premature = Arc::clone(&premature);
            let completions = Arc::clone(&completions);
            handles.push(std::thread::spawn(move || {
                start.wait();
                for step in 0..1200u32 {
                    let early_observed = Arc::new(AtomicUsize::new(MAX_RETIRES));
                    let mode = (step as usize + s) & 3;
                    if mode == 1 || mode == 2 {
                        let stage = if mode == 1 {
                            GuardHookStage::BeforeLock
                        } else {
                            GuardHookStage::AfterLock
                        };
                        let current_slot = Arc::clone(&current_slot);
                        let early_observed = Arc::clone(&early_observed);
                        ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                            slot.set(Some((
                                stage,
                                Box::new(move || {
                                    early_observed.store(
                                        current_slot.load(Ordering::SeqCst),
                                        Ordering::SeqCst,
                                    );
                                    std::thread::yield_now();
                                }),
                            )));
                        });
                    }

                    let guard = enter_submit_guard();
                    let early_idx = early_observed.load(Ordering::SeqCst);
                    let pre_started_idx = current_slot.load(Ordering::SeqCst);
                    if !alive[early_idx].load(Ordering::SeqCst)
                        || !alive[pre_started_idx].load(Ordering::SeqCst)
                    {
                        premature.store(true, Ordering::SeqCst);
                    }
                    if step & 7 == 0 {
                        std::thread::yield_now();
                    }
                    if !alive[early_idx].load(Ordering::SeqCst)
                        || !alive[pre_started_idx].load(Ordering::SeqCst)
                    {
                        premature.store(true, Ordering::SeqCst);
                    }

                    let number = guard.advance_started();
                    if step & 3 == 0 {
                        std::thread::yield_now();
                    }

                    {
                        let mut comp = completions.lock().unwrap();
                        // `number` has not been marked completed yet, so `FINISHED < number`
                        // holds strictly here; neither `early_idx` nor `pre_started_idx`
                        // may have been dropped yet.
                        assert!(FINISHED.load(Ordering::SeqCst) < number);
                        if !alive[early_idx].load(Ordering::SeqCst)
                            || !alive[pre_started_idx].load(Ordering::SeqCst)
                        {
                            premature.store(true, Ordering::SeqCst);
                        }
                        let (settled, pending_set) = &mut *comp;
                        pending_set.insert(number);
                        loop {
                            let next = *settled + 1;
                            if !pending_set.remove(&next) {
                                break;
                            }
                            *settled = next;
                            FINISHED.store(next, Ordering::SeqCst);
                            bury(next, false);
                        }
                    }

                    // Periodically pause briefly when caught up so `try_enter_idle_retire_gate`
                    // and `retired_waiting` exercise the idle lock-free path under contention.
                    if step & 15 == 0 {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        for r in 0..2usize {
            let start = Arc::clone(&start);
            let done = Arc::clone(&done);
            let alive = Arc::clone(&alive);
            let current_slot = Arc::clone(&current_slot);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let mut iter = 0u64;
                loop {
                    let claimed =
                        current_slot.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                            if cur < MAX_RETIRES && (!done.load(Ordering::Relaxed) || cur < 400) {
                                Some(cur + 1)
                            } else {
                                None
                            }
                        });
                    let Ok(idx) = claimed else {
                        if done.load(Ordering::Relaxed)
                            || current_slot.load(Ordering::Relaxed) >= MAX_RETIRES
                        {
                            break;
                        }
                        std::thread::yield_now();
                        continue;
                    };
                    let item = DropClearsAlive {
                        idx,
                        alive: Arc::clone(&alive),
                    };
                    if (iter + r as u64) & 1 == 0 {
                        retire(item);
                    } else {
                        retire_release(32, item);
                    }
                    if iter & 15 == 0 {
                        let _ = retired_waiting();
                    }
                    iter += 1;
                }
            }));
        }

        for h in handles.drain(..2) {
            h.join().unwrap();
        }
        done.store(true, Ordering::SeqCst);
        for h in handles {
            h.join().unwrap();
        }

        let final_started = STARTED.load(Ordering::SeqCst);
        FINISHED.store(final_started, Ordering::SeqCst);
        bury(final_started, false);

        let retired_total = current_slot.load(Ordering::SeqCst);
        assert!(retired_total >= 400);
        for flag in alive.iter().take(retired_total) {
            assert!(
                wait_for_cleared(flag),
                "retired object remained stranded after final bury"
            );
        }
        assert!(alive[MAX_RETIRES].load(Ordering::SeqCst));

        assert!(
            !premature.load(Ordering::SeqCst),
            "retired object dropped before concurrent submission finished"
        );
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert_eq!(registering_count(), 0);
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(retired_waiting(), 0);
    }

    #[test]
    fn retire_defers_when_submitter_enters_after_zero_registering_observation() {
        fn check_after_zero_reg_race(
            base: u64,
            do_retire: impl FnOnce(FlagOnDrop) + Send + 'static,
        ) {
            let _state = StateGuard::enter(base, base);
            let zero_reg_observed = Arc::new(Barrier::new(2));
            let submitter_registered = Arc::new(Barrier::new(2));
            let before_advance = Arc::new(Barrier::new(2));
            let dropped = Arc::new(AtomicBool::new(false));

            let retirer = {
                let zero_reg_observed = Arc::clone(&zero_reg_observed);
                let submitter_registered = Arc::clone(&submitter_registered);
                let dropped = Arc::clone(&dropped);
                std::thread::spawn(move || {
                    RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                        slot.set(Some(Box::new(move || {
                            assert_eq!(registering_count(), 0);
                            assert_eq!(retire_gate_depth(), 0);
                            zero_reg_observed.wait();
                            submitter_registered.wait();
                        })));
                    });
                    do_retire(FlagOnDrop(dropped));
                })
            };

            // Pause retiring thread strictly after observing `reg_count == 0` and before its CAS.
            zero_reg_observed.wait();

            let submitter = {
                let submitter_registered = Arc::clone(&submitter_registered);
                let before_advance = Arc::clone(&before_advance);
                std::thread::spawn(move || {
                    let guard = enter_submit_guard();
                    assert_eq!(registering_count(), 1);
                    assert_eq!(retire_gate_depth(), 0);
                    submitter_registered.wait();
                    before_advance.wait();
                    assert_eq!(guard.advance_started(), base + 1);
                })
            };

            // Retirer resumes, loses its gate CAS against the new submitter, and defers.
            retirer.join().unwrap();
            assert!(!dropped.load(Ordering::SeqCst));
            assert_eq!(retire_gate_depth(), 0);
            assert_eq!(registering_count(), 1);
            assert_eq!(STARTED.load(Ordering::SeqCst), base);
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
            assert_eq!(retired_waiting(), 1);

            before_advance.wait();
            submitter.join().unwrap();

            assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
            assert_eq!(registering_count(), 0);
            assert_eq!(retire_gate_depth(), 0);
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

            bury(base, false);
            assert!(!dropped.load(Ordering::SeqCst));
            assert_eq!(retired_waiting(), 1);

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1, false);
            assert!(wait_for_flag(&dropped));
            assert_eq!(retired_waiting(), 0);
        }

        check_after_zero_reg_race(300, retire);
        check_after_zero_reg_race(310, |item| retire_release(128, item));

        // Also cover the case where the racing submitter completes `advance_started()`
        // (`reg_count` returns to 0 while `STARTED > FINISHED`) before the paused
        // retirer retries its gate CAS: the post-CAS `STARTED <= FINISHED` check must
        // roll back `IdleRetireGateGuard` and defer until `FINISHED` catches up.
        fn check_after_zero_reg_completed_submit_race(
            base: u64,
            do_retire: impl FnOnce(FlagOnDrop) + Send + 'static,
        ) {
            let _state = StateGuard::enter(base, base);
            let zero_reg_observed = Arc::new(Barrier::new(2));
            let submit_started = Arc::new(Barrier::new(2));
            let dropped = Arc::new(AtomicBool::new(false));

            let retirer = {
                let zero_reg_observed = Arc::clone(&zero_reg_observed);
                let submit_started = Arc::clone(&submit_started);
                let dropped = Arc::clone(&dropped);
                std::thread::spawn(move || {
                    RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                        slot.set(Some(Box::new(move || {
                            assert_eq!(registering_count(), 0);
                            assert_eq!(retire_gate_depth(), 0);
                            zero_reg_observed.wait();
                            submit_started.wait();
                        })));
                    });
                    do_retire(FlagOnDrop(dropped));
                })
            };

            zero_reg_observed.wait();

            let guard = enter_submit_guard();
            assert_eq!(guard.advance_started(), base + 1);
            assert_eq!(registering_count(), 0);
            assert_eq!(FINISHED.load(Ordering::SeqCst), base);

            submit_started.wait();
            retirer.join().unwrap();

            assert!(!dropped.load(Ordering::SeqCst));
            assert_eq!(retire_gate_depth(), 0);
            assert_eq!(registering_count(), 0);
            assert_eq!(retired_waiting(), 1);

            bury(base, false);
            assert!(!dropped.load(Ordering::SeqCst));

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1, false);
            assert!(wait_for_flag(&dropped));
            assert_eq!(retired_waiting(), 0);
        }

        check_after_zero_reg_completed_submit_race(312, retire);
        check_after_zero_reg_completed_submit_race(316, |item| retire_release(128, item));
    }

    #[test]
    fn submitter_honors_retire_gate_until_idle_drop_completes() {
        struct PauseInDrop {
            in_drop: Arc<Barrier>,
            release_drop: Arc<Barrier>,
            drop_done: Arc<AtomicBool>,
        }

        impl Drop for PauseInDrop {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 1);
                self.in_drop.wait();
                self.release_drop.wait();
                self.drop_done.store(true, Ordering::SeqCst);
            }
        }

        fn check_gate_blocks_submitter(
            base: u64,
            do_retire: impl FnOnce(PauseInDrop) + Send + 'static,
        ) {
            let _state = StateGuard::enter(base, base);
            let in_drop = Arc::new(Barrier::new(2));
            let release_drop = Arc::new(Barrier::new(2));
            let blocked_on_gate = Arc::new(AtomicBool::new(false));
            let drop_done = Arc::new(AtomicBool::new(false));
            let submit_entered = Arc::new(AtomicBool::new(false));

            let retirer = {
                let in_drop = Arc::clone(&in_drop);
                let release_drop = Arc::clone(&release_drop);
                let drop_done = Arc::clone(&drop_done);
                std::thread::spawn(move || {
                    do_retire(PauseInDrop {
                        in_drop,
                        release_drop,
                        drop_done,
                    });
                })
            };

            in_drop.wait();
            assert_eq!(retire_gate_depth(), 1);
            assert!(!drop_done.load(Ordering::SeqCst));

            let submitter = {
                let blocked_on_gate = Arc::clone(&blocked_on_gate);
                let drop_done = Arc::clone(&drop_done);
                let submit_entered = Arc::clone(&submit_entered);
                std::thread::spawn(move || {
                    ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                        slot.set(Some((
                            GuardHookStage::BlockedOnRetireGate,
                            Box::new(move || {
                                blocked_on_gate.store(true, Ordering::SeqCst);
                            }),
                        )));
                    });
                    let guard = enter_submit_guard();
                    let saw_drop_done = drop_done.load(Ordering::SeqCst);
                    submit_entered.store(true, Ordering::SeqCst);
                    assert!(
                        saw_drop_done,
                        "enter_submit_guard returned before idle drop completed"
                    );
                    assert_eq!(retire_gate_depth(), 0);
                    assert_eq!(guard.advance_started(), base + 1);
                })
            };

            assert!(
                wait_until(|| blocked_on_gate.load(Ordering::SeqCst)
                    || submit_entered.load(Ordering::SeqCst)),
                "timed out waiting for submitter to reach retire gate"
            );
            for _ in 0..128 {
                std::thread::yield_now();
            }
            let saw_blocked = blocked_on_gate.load(Ordering::SeqCst);
            let entered_early = submit_entered.load(Ordering::SeqCst);
            let drop_finished_early = drop_done.load(Ordering::SeqCst);
            let mid_reg_count = registering_count();
            let mid_gate_depth = retire_gate_depth();

            release_drop.wait();
            retirer.join().unwrap();
            submitter.join().unwrap();

            assert!(saw_blocked, "submitter did not observe active retire gate");
            assert!(
                !entered_early,
                "submitter entered while retire gate was held"
            );
            assert!(!drop_finished_early);
            assert_eq!(mid_reg_count, 0);
            assert_eq!(mid_gate_depth, 1);

            assert!(drop_done.load(Ordering::SeqCst));
            assert!(submit_entered.load(Ordering::SeqCst));
            assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
            assert_eq!(registering_count(), 0);
            assert_eq!(retire_gate_depth(), 0);

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1, false);
            assert_eq!(retired_waiting(), 0);
        }

        check_gate_blocks_submitter(320, retire);
        check_gate_blocks_submitter(330, |item| retire_release(128, item));
    }

    #[test]
    fn reentrant_idle_retire_inside_drop_does_not_deadlock() {
        struct Leaf {
            expected_depth: usize,
            dropped: Arc<AtomicBool>,
        }

        impl Drop for Leaf {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), self.expected_depth);
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        struct InnerRetiresLeaf {
            inner_dropped: Arc<AtomicBool>,
            leaf_dropped: Arc<AtomicBool>,
        }

        impl Drop for InnerRetiresLeaf {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 2);
                retire(Leaf {
                    expected_depth: 3,
                    dropped: Arc::clone(&self.leaf_dropped),
                });
                assert!(self.leaf_dropped.load(Ordering::SeqCst));
                assert_eq!(retire_gate_depth(), 2);
                self.inner_dropped.store(true, Ordering::SeqCst);
            }
        }

        struct OuterRetiresInner {
            outer_dropped: Arc<AtomicBool>,
            inner_dropped: Arc<AtomicBool>,
            leaf_dropped: Arc<AtomicBool>,
            release_leaf_dropped: Arc<AtomicBool>,
        }

        impl Drop for OuterRetiresInner {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 1);
                retire(InnerRetiresLeaf {
                    inner_dropped: Arc::clone(&self.inner_dropped),
                    leaf_dropped: Arc::clone(&self.leaf_dropped),
                });
                assert!(self.inner_dropped.load(Ordering::SeqCst));
                assert_eq!(retire_gate_depth(), 1);

                retire_release(
                    64,
                    Leaf {
                        expected_depth: 2,
                        dropped: Arc::clone(&self.release_leaf_dropped),
                    },
                );
                assert!(self.release_leaf_dropped.load(Ordering::SeqCst));
                assert_eq!(retire_gate_depth(), 1);
                self.outer_dropped.store(true, Ordering::SeqCst);
            }
        }

        let _state = StateGuard::enter(340, 340);
        let all_locked = Arc::new(Barrier::new(2));
        let release_all_locks = Arc::new(Barrier::new(2));
        let holder = {
            let all_locked = Arc::clone(&all_locked);
            let release_all_locks = Arc::clone(&release_all_locks);
            std::thread::spawn(move || {
                let win = SUBMIT_WINDOW.lock().unwrap();
                let retired = RETIRED.lock().unwrap();
                let release = RETIRED_RELEASE.lock().unwrap();
                all_locked.wait();
                release_all_locks.wait();
                drop((release, retired, win));
            })
        };
        all_locked.wait();

        let outer_dropped = Arc::new(AtomicBool::new(false));
        let inner_dropped = Arc::new(AtomicBool::new(false));
        let leaf_dropped = Arc::new(AtomicBool::new(false));
        let release_leaf_dropped = Arc::new(AtomicBool::new(false));

        retire(OuterRetiresInner {
            outer_dropped: Arc::clone(&outer_dropped),
            inner_dropped: Arc::clone(&inner_dropped),
            leaf_dropped: Arc::clone(&leaf_dropped),
            release_leaf_dropped: Arc::clone(&release_leaf_dropped),
        });

        assert!(outer_dropped.load(Ordering::SeqCst));
        assert!(inner_dropped.load(Ordering::SeqCst));
        assert!(leaf_dropped.load(Ordering::SeqCst));
        assert!(release_leaf_dropped.load(Ordering::SeqCst));
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(registering_count(), 0);
        assert_eq!(retired_waiting(), 0);

        release_all_locks.wait();
        holder.join().unwrap();

        // Panic inside an idle `Drop::drop` must still unwind `IdleRetireGateGuard`
        // so `retire_gate_depth` returns to 0 and subsequent submitters do not hang.
        struct PanicInDrop;
        impl Drop for PanicInDrop {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 1);
                panic!("simulated panic in idle drop");
            }
        }
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            retire(PanicInDrop);
        }));
        assert!(unwound.is_err());
        assert_eq!(retire_gate_depth(), 0);

        let guard = enter_submit_guard();
        assert_eq!(guard.advance_started(), 341);
        FINISHED.store(341, Ordering::SeqCst);
        bury(341, false);
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(registering_count(), 0);
    }

    fn wait_for_cleared(flag: &AtomicBool) -> bool {
        wait_until(|| !flag.load(Ordering::SeqCst))
    }

    #[test]
    fn execute_own_texture_chain_and_sweep_cadence() {
        let shown_key = 0x1000usize;
        let empty_over: [usize; 0] = [];
        let single: Vec<usize> = std::iter::once(shown_key)
            .chain(empty_over.iter().copied())
            .collect();
        assert_eq!(single, vec![0x1000]);

        let multi_over = [0x2000usize, 0x3000usize];
        let chained: Vec<usize> = std::iter::once(shown_key)
            .chain(multi_over.iter().copied())
            .collect();
        assert_eq!(chained, vec![0x1000, 0x2000, 0x3000]);

        // Present-only or drained frames (`behind == false`) always sweep;
        // frames behind active flights sweep only after `SWEEP_SETTLE_MS`.
        assert!(should_sweep_before_submit(false, 100, 100));
        assert!(!should_sweep_before_submit(
            true,
            100 + SWEEP_SETTLE_MS,
            100
        ));
        assert!(should_sweep_before_submit(
            true,
            100 + SWEEP_SETTLE_MS + 1,
            100
        ));
    }

    #[test]
    fn sweep_guard_rejects_concurrent_reentry_and_unwinds_cleanly() {
        let flag = AtomicBool::new(false);
        {
            let first = try_enter_sweep(&flag);
            assert!(first.is_some());
            assert!(flag.load(Ordering::Acquire));
            // Concurrent second sweep skips non-blocking rather than stalling.
            assert!(try_enter_sweep(&flag).is_none());
        }
        assert!(!flag.load(Ordering::Acquire));

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = try_enter_sweep(&flag).expect("flag should be free");
            panic!("simulated panic in sweep");
        }));
        assert!(panicked.is_err());
        assert!(!flag.load(Ordering::Acquire));
        assert!(try_enter_sweep(&flag).is_some());
    }

    #[test]
    fn stamp_ready_retirements_drops_immediately_when_finished_already_caught_up() {
        let _state = StateGuard::enter(80, 80);
        let dropped_retired = Arc::new(AtomicBool::new(false));
        let dropped_release = Arc::new(AtomicBool::new(false));

        // Simulate `FINISHED` having already caught up to (and buried) `stamp`
        // before a preempted thread reaches `stamp_ready_retirements`.
        stamp_ready_retirements(
            80,
            vec![Retired(Box::new(FlagOnDrop(Arc::clone(&dropped_retired))))],
            vec![(0, 64, Box::new(FlagOnDrop(Arc::clone(&dropped_release))))],
        );

        assert!(dropped_retired.load(Ordering::SeqCst));
        assert!(dropped_release.load(Ordering::SeqCst));
        assert_eq!(retired_waiting(), 0);
    }
}

#[cfg(test)]
mod mips_retire_batch_tests {
    use super::dedup_buffers_by_key;

    #[test]
    fn deduplicates_upload_buffers_and_counts_unique_bytes_once() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Buf {
            ptr: usize,
            bytes: usize,
        }

        let arena_a = Buf {
            ptr: 0x1000,
            bytes: 32 << 20,
        };
        let own_b = Buf {
            ptr: 0x2000,
            bytes: 12 << 20,
        };
        let arena_c = Buf {
            ptr: 0x3000,
            bytes: 32 << 20,
        };

        let input = [arena_a, arena_a, own_b, arena_a, arena_c, own_b];
        let (unique, total_bytes) = dedup_buffers_by_key(input, |b| b.ptr, |b| b.bytes);

        assert_eq!(unique, vec![arena_a, own_b, arena_c]);
        assert_eq!(total_bytes, (32 + 12 + 32) << 20);

        let (empty, empty_bytes) = dedup_buffers_by_key(Vec::<Buf>::new(), |b| b.ptr, |b| b.bytes);
        assert!(empty.is_empty());
        assert_eq!(empty_bytes, 0);
    }

    #[test]
    fn headroom_cache_ttl_and_probe_return_consistent_values() {
        assert!(super::headroom_cache_fresh(10_000, 10_000));
        assert!(super::headroom_cache_fresh(10_000, 10_999));
        assert!(!super::headroom_cache_fresh(10_000, 11_000));
        assert!(super::headroom_cache_fresh(10_000, 9_500));
        let first = super::memory_headroom();
        assert!(
            first.is_some(),
            "Windows host should report memory headroom"
        );
        assert_eq!(super::available_physical_ram(), first.map(|(phys, _)| phys));
    }
}
