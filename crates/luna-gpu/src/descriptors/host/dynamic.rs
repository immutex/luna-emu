use super::freerun::*;
use super::*;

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
            free_run(taken, *next as usize, n)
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
            let refused = REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if refused.is_multiple_of(1024) {
                tracing::warn!(
                    n,
                    refused = refused + 1,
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
        taken[first..first + n].fill(true);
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
