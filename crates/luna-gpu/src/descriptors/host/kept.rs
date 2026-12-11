use super::*;

impl super::HostHeap {
    /// Replaces static title slots whose view-table entry has been forgotten
    /// (`descriptor::forget`) with a valid null view and retires their pinned
    /// `ID3D12Resource` COM references so released textures/buffers and freed
    /// alias-pool heaps can be reclaimed from VRAM.
    pub(crate) fn sweep_stale_kept(
        &self,
        heap_start: u64,
        step: u64,
        generations: &[u32],
    ) -> usize {
        if self.sampler {
            return 0;
        }
        let mut cleared = 0usize;
        for index in 0..self.count {
            let made = self.made[index as usize].load(std::sync::atomic::Ordering::Relaxed);
            if !is_stale_table_made(made, generations) {
                continue;
            }
            let _guard = self.made_locks[self.stripes.at(index)].0.lock_or_poison();
            if self.made[index as usize].load(std::sync::atomic::Ordering::Relaxed) != made {
                continue;
            }
            // The null of the slot's own view's kind: a texture UAV's
            // dimension and channel class, a texture SRV's dimension, a
            // buffer view's raw or typed class, not always a 2D SRV.
            let sig = self.view_null_sig[index as usize].load(std::sync::atomic::Ordering::Relaxed);
            write_null(null_desc_of_sig(sig), self.cpu(index));
            self.set_shift(index, 0);
            self.set_view_address(index, 0);
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, 0);
            self.made[index as usize].store(0, std::sync::atomic::Ordering::Relaxed);
            self.null_kind[index as usize]
                .store(null_kind_of_sig(sig), std::sync::atomic::Ordering::Relaxed);
            self.keep(index, None);
            self.note_buffer(index, None);
            crate::texevents::not_shown(heap_start + u64::from(index) * step);
            cleared += 1;
        }
        cleared
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    pub(crate) fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, index, "kept by the slot");
        }
        if index >= self.dynamic_base && resource.is_some() {
            self.dynamic_kept
                .store(true, std::sync::atomic::Ordering::Release);
        }
        if let Some(slot) = self.kept.get(index as usize) {
            let old = std::mem::replace(&mut *slot.lock_or_poison(), resource);
            // A running submission may still read the old resource through
            // this slot.
            if let Some(old) = old {
                crate::host::retire(old);
            }
        }
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    pub(crate) fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        use windows::core::Interface;
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot");
        if index >= self.dynamic_base {
            self.dynamic_kept
                .store(true, std::sync::atomic::Ordering::Release);
        }
        if let Some(slot) = self.kept.get(index as usize) {
            let mut kept = slot.lock_or_poison();
            if kept
                .as_ref()
                .is_some_and(|k| k.as_raw() == resource.as_raw())
            {
                return;
            }
            let old = kept.replace(resource.clone());
            drop(kept);
            // As in `keep`.
            if let Some(old) = old {
                crate::host::retire(old);
            }
        }
    }
}
