use super::counts::*;
use super::notes::*;
use super::types::*;
use super::*;

/// The bytes of the kept textures (`crate::hostmem`'s line), under the
/// handles' lock.
pub(crate) fn kept_bytes() -> u64 {
    with_mips(|m| m.store.kept_bytes)
}

/// The frame (plus one) last trimmed at a submission (#3035): repeated
/// submissions in one title frame skip the store look; the card query in
/// `Store::trim` was already once a frame, and keeping a texture enforces
/// the limit in `Store::release`.
static SUBMISSION_TRIMMED: AtomicU64 = AtomicU64::new(0);

/// The store's look at the card's memory once a submission
/// (`Host::mips_send`).
pub(crate) fn submission() {
    if SUBMISSION_TRIMMED.load(Relaxed) <= crate::frame::current() {
        trim_store_for_submission(&MIPS, &SUBMISSION_TRIMMED, crate::frame::current, |m| {
            m.store.trim()
        });
    }
}

/// Trims under the store lock, re-reading the frame there: a frame that
/// advanced while waiting for the lock is the one stamped (upstream #3035).
fn trim_store_for_submission<R: Default>(
    mips: &Mutex<Option<R>>,
    trimmed: &AtomicU64,
    frame: impl FnOnce() -> u64,
    trim: impl FnOnce(&mut R),
) {
    let mut mips = mips.lock_or_poison();
    let checked = frame().saturating_add(1);
    if trimmed.load(Relaxed) < checked {
        trim(mips.get_or_insert_with(Default::default));
        trimmed.store(checked, Relaxed);
    }
}

/// Drops every unused kept mip texture before a frame reset so VRAM returns
/// to `texheap` (and empty heaps to WDDM) before the title allocates new
/// render targets. Live textures shown by any handle are untouched.
pub(crate) fn drop_kept_for_reset() -> u64 {
    let frame = crate::frame::current();
    with_mips(|m| {
        let mut dropped = 0u64;
        while let Some(bytes) = m.store.drop_oldest(frame) {
            dropped = dropped.saturating_add(bytes);
        }
        dropped
    })
}

/// Diagnostics builds with `LARP_KEPT_CHECK=1` (read once): a change
/// answered from the store is still read and detiled as before, and the
/// hash of each piece it detiles is compared with the hash of what filled
/// the found texture there ([`Stored::hashes`], made at its fill and
/// carried through the card copies of the levels a change keeps). The
/// found texture is the one shown all the same.
pub(super) fn kept_check() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| luna_core::config::env_var_os("KEPT_CHECK").is_some_and(|v| v == "1"))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// How many differences [`compare`] says, each with its piece.
pub(super) const DIFFERENCES_SAID: u64 = 8;
pub(super) static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

/// The pieces a read for the check detiled (`hashes`) against what filled
/// the found texture: counted compared and different, the first few said.
pub(super) fn compare(check: &Check, handle: u64, hashes: &[((u32, u32), u64)]) {
    for &((level, slice), hash) in hashes {
        let Some(&(expected, kind, shifted)) =
            check.expected.as_ref().and_then(|e| e.get(&(level, slice)))
        else {
            add(CHECK_UNCOMPARED, 1);
            continue;
        };
        add(CHECK_COMPARED, 1);
        if expected == hash {
            continue;
        }
        add(CHECK_DIFFERENT, 1);
        let what = || {
            format!(
                "{:?}: level {level} slice {slice} read by handle {handle:#x} ({:?}, shifted {}) differs from what filled \
                 the found texture there (read by a handle {kind:?}, shifted {shifted})",
                check.name, check.kind, check.shifted
            )
        };
        if DIFFERENCES.fetch_add(1, Relaxed) < DIFFERENCES_SAID {
            tracing::debug!("kept mip textures: the check: {}", what());
        }
        premise(KEPT_DIFFERENT, what);
    }
}

#[cfg(test)]
mod submission_trim_tests {
    use super::trim_store_for_submission;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn mip_submissions_in_the_same_title_frame_skip_rechecking_the_store() {
        let mips = std::sync::Mutex::new(None::<u32>);
        let trimmed = AtomicU64::new(0);
        let mut checks = 0;
        for frame in [0, 0, 0, 1, 1, 3, 2, 3] {
            trim_store_for_submission(&mips, &trimmed, || frame, |_| checks += 1);
        }
        assert_eq!(checks, 3);
    }

    #[test]
    fn concurrent_mip_submissions_recheck_under_the_store_lock() {
        let mips = std::sync::Mutex::new(None::<u32>);
        let trimmed = AtomicU64::new(0);
        let frame = AtomicU64::new(0);
        let checks = AtomicU64::new(0);
        let ready = std::sync::Barrier::new(3);
        let wait = std::sync::Barrier::new(3);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    assert!(
                        trimmed.load(std::sync::atomic::Ordering::Relaxed)
                            <= frame.load(std::sync::atomic::Ordering::Relaxed)
                    );
                    ready.wait();
                    wait.wait();
                    trim_store_for_submission(
                        &mips,
                        &trimmed,
                        || frame.load(std::sync::atomic::Ordering::Relaxed),
                        |_| {
                            checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        },
                    );
                });
            }
            ready.wait();
            frame.store(1, std::sync::atomic::Ordering::Relaxed);
            wait.wait();
        });
        assert_eq!(checks.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(trimmed.load(std::sync::atomic::Ordering::Relaxed), 2);
    }
}

// ---------------------------------------------------------------------------
// Loaded handles.
