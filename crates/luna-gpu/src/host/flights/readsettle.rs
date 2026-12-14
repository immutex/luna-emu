use super::*;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..; 3, 9 and 11 unused);
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, another host copy).
pub(crate) static LATE_STATS: [std::sync::atomic::AtomicU64; 18] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
pub(crate) static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Diagnostics, since the last frame-rate line: the settles for title
/// memory read with the relay: settles, flights in the air
/// when each began, flights still in the air when each ended, microseconds
/// waited, microseconds of the relay's waits for fetches of card copies'
/// pieces that ended meanwhile, settles that left nothing in the air (the
/// card had nothing of ours queued when the submission went on preparing).
/// Then the settles made for the sweep ([`SWEEP_SETTLE_MS`]) and their
/// microseconds. Then, of the settling submissions' steps, those before
/// the first that the flights block (which could be done while waiting),
/// and all of them.
#[cfg(feature = "diagnostics")]
pub(crate) static READ_SETTLES: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Diagnostics, since the last frame-rate line: the first step of a
/// settling submission that the flights block, by kind: a fill of upload
/// memory whose bytes only one host copy's shaders may write (so a copy on
/// the card, behind the flights, would read them as the fill does after
/// the settle), another fill, a title buffer copy, a read of ours, a
/// refresh of a copy over bytes another copy's shaders write, a step of
/// ours that may write title memory; then the bytes that step reads, and
/// the bytes of the declared shader writes it meets.
#[cfg(feature = "diagnostics")]
pub(crate) static READ_FIRST: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnostics: [`READ_FIRST`] for `step`, the first that the flights
/// block.
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(
    step: &Step,
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
) {
    let (kind, from, len) = match *step {
        Step::Fill(_, src, len, _) => {
            let only = crate::shadow::find(src as u64, len as u64).is_some_and(|c| {
                let owner = std::sync::Arc::as_ptr(&c) as usize;
                by_copy
                    .iter()
                    .filter(|&&(_, a, b)| a < src + len && src < b)
                    .all(|&(o, _, _)| o == owner)
            });
            (if only { 0 } else { 1 }, src, len)
        }
        Step::Copy(_, src, len, _) => (2, src, len),
        Step::HostRead(src, len, _) => (3, src, len),
        Step::Refresh(_, at, len, _) => (4, at, len),
        Step::Exact(_, at, len, _) => (4, at, len),
        _ => (5, 0, 0),
    };
    READ_FIRST[kind].fetch_add(1, Ordering::Relaxed);
    READ_FIRST[6].fetch_add(len as u64, Ordering::Relaxed);
    let met: usize = written
        .iter()
        .filter(|r| r.0 < from + len && from < r.1)
        .map(|r| r.1 - r.0)
        .sum();
    READ_FIRST[7].fetch_add(met as u64, Ordering::Relaxed);
}

/// Diagnostics: a settle for title memory read under way ([`READ_SETTLES`]).
#[cfg(feature = "diagnostics")]
pub(crate) struct ReadSettle {
    pub(crate) started: std::time::Instant,
    pub(crate) fetching: u64,
}

#[cfg(feature = "diagnostics")]
impl ReadSettle {
    pub(crate) fn flying() -> u64 {
        line()
            .line
            .iter()
            .filter(|l| matches!(l, Late::Run(_)))
            .count() as u64
    }

    pub(crate) fn begin(runs: &[&HostList]) -> Self {
        READ_SETTLES[1].fetch_add(Self::flying(), Ordering::Relaxed);
        let (written, by_copy) = {
            let line = line();
            (line.written.clone(), line.by_copy.clone())
        };
        let (mut before, mut total) = (None, 0u64);
        for list in runs {
            for step in &list.deferred().copies {
                if before.is_none()
                    && blocked_by_steps(&written, &by_copy, std::iter::once(step)).is_some()
                {
                    before = Some(total);
                    read_first(step, &written, &by_copy);
                }
                total += 1;
            }
        }
        READ_SETTLES[8].fetch_add(before.unwrap_or(total), Ordering::Relaxed);
        READ_SETTLES[9].fetch_add(total, Ordering::Relaxed);
        ReadSettle {
            started: std::time::Instant::now(),
            fetching: RELAY_STATS[3].load(Ordering::Relaxed),
        }
    }

    pub(crate) fn end(self) {
        let left = Self::flying();
        READ_SETTLES[0].fetch_add(1, Ordering::Relaxed);
        READ_SETTLES[2].fetch_add(left, Ordering::Relaxed);
        READ_SETTLES[3].fetch_add(self.started.elapsed().as_micros() as u64, Ordering::Relaxed);
        READ_SETTLES[4].fetch_add(
            RELAY_STATS[3]
                .load(Ordering::Relaxed)
                .saturating_sub(self.fetching),
            Ordering::Relaxed,
        );
        READ_SETTLES[5].fetch_add(u64::from(left == 0), Ordering::Relaxed);
    }
}

/// With the present sent ahead ([`late`]): at least this many
/// milliseconds between the settles made so that the sweep finds nothing
/// in the air. Each settles every flight, with the card's work and the
/// copy-back still to wait for: one run (3.6 frames a second) made 0.2 a
/// frame, 15 ms a frame of waiting. A longer time keeps idle host objects
/// (copies of windows) that long before they are let go.
pub(crate) const SWEEP_SETTLE_MS: u64 = 5000;

/// What the flights in the air may write ([`Line`]'s `written` and
/// `by_copy`) as they were last changed, published as one immutable
/// snapshot ([`in_air_changed`], under the line's lock): the recording
/// threads ask at every constant view, clone the `Arc` under a brief
/// read, and scan it unlocked, instead of holding the lock per check.
#[allow(clippy::type_complexity)]
pub(crate) static IN_AIR: std::sync::LazyLock<
    std::sync::RwLock<std::sync::Arc<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)>>,
> = std::sync::LazyLock::new(|| {
    std::sync::RwLock::new(std::sync::Arc::new((Vec::new(), Vec::new())))
});

/// The line's `written` and `by_copy` are these now. Unchanged ranges
/// (a landing whose joins were already covered) publish nothing, so
/// readers keep the same snapshot Arc instead of a fresh clone pair.
pub(crate) fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let mut cur = IN_AIR.write_or_poison();
    if cur.0.as_slice() == written && cur.1.as_slice() == by_copy {
        return;
    }
    *cur = std::sync::Arc::new((written.to_vec(), by_copy.to_vec()));
}

#[cfg(test)]
mod in_air_tests {
    use super::*;

    #[test]
    fn in_air_changed_preserves_arc_on_equal_and_replaces_on_delta() {
        struct Restore(std::sync::Arc<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                *IN_AIR.write_or_poison() = std::sync::Arc::clone(&self.0);
            }
        }
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = LOCK.lock_or_poison();
        let _restore = Restore(std::sync::Arc::clone(&IN_AIR.read_or_poison()));

        let w = [(0x1000, 0x2000)];
        let c = [(0x3000, 0x4000, 7)];
        in_air_changed(&w, &c);
        let first = std::sync::Arc::clone(&IN_AIR.read_or_poison());
        assert_eq!(first.0.as_slice(), &w);
        assert_eq!(first.1.as_slice(), &c);

        // Identical slices keep the exact same Arc allocation.
        in_air_changed(&w, &c);
        let same = std::sync::Arc::clone(&IN_AIR.read_or_poison());
        assert!(std::sync::Arc::ptr_eq(&first, &same));

        // Changing `written` publishes a fresh Arc.
        let w2 = [(0x1000, 0x3000)];
        in_air_changed(&w2, &c);
        let next_w = std::sync::Arc::clone(&IN_AIR.read_or_poison());
        assert!(!std::sync::Arc::ptr_eq(&first, &next_w));
        assert_eq!(next_w.0.as_slice(), &w2);

        // Changing `by_copy` publishes a fresh Arc.
        let c2 = [(0x3000, 0x4000, 8)];
        in_air_changed(&w2, &c2);
        let next_c = std::sync::Arc::clone(&IN_AIR.read_or_poison());
        assert!(!std::sync::Arc::ptr_eq(&next_w, &next_c));
        assert_eq!(next_c.1.as_slice(), &c2);
    }
}
