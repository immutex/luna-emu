use super::maker::*;
use super::stores::*;
use super::*;

impl super::HostHeap {
    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        let kept = if self.dynamic_kept.load(std::sync::atomic::Ordering::Acquire) {
            self.kept.as_slice()
        } else {
            &[]
        };
        let given_count = std::cell::Cell::new(0u32);
        let old = give_back(
            &self.next,
            kept,
            self.dynamic_base,
            self.dynamic,
            at,
            n,
            |given| {
                given_count.set(given);
                self.free
                    .fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            },
        );
        if given_count.get() > 0 {
            // `too_long` (the shortest run that found no free slots) is
            // reset only where a run of that length is free again:
            // resetting it on every give-back made alternating
            // release/failing-search patterns rescan the whole ring
            // under the lock each time.
            let tl = self.too_long.load(std::sync::atomic::Ordering::Relaxed);
            if tl != u32::MAX {
                let guard = self.next.lock_or_poison();
                if super::freerun::has_free_run(&guard.1, self.dynamic as usize, tl as usize) {
                    self.too_long
                        .store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        for old in old {
            crate::host::retire(old);
        }
    }

    /// Why slot `index` reads nothing although made from a placed texture
    /// view or a buffer view, or that its buffer view is structured and
    /// read raw (`crate::nullviews`; 0: it does not, or holds no such view).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, index: u32) -> u8 {
        self.null_why
            .get(index as usize)
            .map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, index: u32, why: u8) {
        if let Some(w) = self.null_why.get(index as usize) {
            w.store(why, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.set_shift(index, 0);
        self.set_view_address(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    pub(crate) fn held_by_lists(&self, index: u32) -> bool {
        index >= self.count
    }

    /// Makes slot `index` (a single slot of a list) from `view`, a null view if the host cannot: the host resource it
    /// shows, for the list to hold.
    pub(crate) fn make_held(&self, index: u32, view: &View) -> Option<ID3D12Resource> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        // A sampler's record in a view heap is never made (`sampler_in_views`):
        // the null-view path below covers it.
        let kept = if !self.sampler && sampler_in_views(view, "a slot made for a list") {
            None
        } else {
            make(view, self.cpu(index))
        };
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        self.set_view_address(index, view_title_address(view));
        let kept = kept.map(|k| k.0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, crate::nullviews::last());
        #[cfg(feature = "diagnostics")]
        if let Some(Some(resource)) = &kept {
            crate::host::shown_after_let_go(resource, index, "held by a list");
        }
        kept.flatten()
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        null_for(view, self.cpu(index));
        self.set_shift(index, 0);
        self.set_view_address(index, view_title_address(view));
    }
}
