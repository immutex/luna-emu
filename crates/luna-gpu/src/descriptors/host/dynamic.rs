use super::freerun::*;
use super::*;

/// Whether the `failures`-th dynamic-slot refusal is worth a warning line:
/// the first, and every 1024th after — exhaustion that persists stays
/// visible in the log without a line per refused take.
pub(super) fn dynamic_refusal_due(failures: u64) -> bool {
    failures == 1 || failures.is_multiple_of(1024)
}

impl super::HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        let _zone = luna_tracy::zone_fine!("tables: take dynamic slots");
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock_or_poison();
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        let found = if enough {
            find_run(taken, self.dynamic as usize, *next as usize, n)
        } else {
            None
        };
        let Some(first) = found else {
            if enough {
                self.too_long
                    .fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            // Said at the first and then at every 1024th, with the count:
            // each is a draw or dispatch left out.
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let failures = REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if dynamic_refusal_due(failures) {
                tracing::warn!(
                    n,
                    failures,
                    free = self.free.load(std::sync::atomic::Ordering::Relaxed),
                    "dynamic descriptor slots: no free run, what asked for it is not made"
                );
            }
            VIEW_HEAP_USAGE.record_singles_refused();
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::DynamicNs,
            started.elapsed().as_nanos() as u64,
        );
        mark_taken(taken, first, n);
        self.free
            .fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        let free_now = self.free.load(std::sync::atomic::Ordering::Relaxed);
        VIEW_HEAP_USAGE.record_singles_used(self.dynamic.saturating_sub(free_now));
        #[cfg(feature = "diagnostics")]
        drawstat::free_left(free_now);
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.dynamic_base + first as u32)
    }
}
