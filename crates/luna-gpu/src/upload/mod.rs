//! CPU-to-GPU upload, staging, and dirty-page tracking subsystem.

pub mod heapfeed;
pub(crate) mod ownedslab;
pub mod pieces;
pub(crate) mod staging;
pub(crate) mod watch;

/// Zero-allocation RAII guard for a submission-wide `watch::ask_once` window.
/// Dropping the guard always invokes `watch::ask_once_end()` if still active.
pub(crate) struct DirtyWindow(bool);

impl DirtyWindow {
    #[inline]
    pub(crate) fn inactive() -> Self {
        Self(false)
    }

    #[inline]
    pub(crate) fn open(&mut self, ranges: &[(usize, usize)]) {
        watch::ask_once(ranges);
        self.0 = true;
    }

    #[inline]
    pub(crate) fn close(mut self) {
        if self.0 {
            self.0 = false;
            watch::ask_once_end();
        }
    }
}

impl Drop for DirtyWindow {
    fn drop(&mut self) {
        if self.0 {
            self.0 = false;
            watch::ask_once_end();
        }
    }
}
