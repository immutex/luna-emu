//! Unified CPU-to-GPU upload, staging, and dirty-page tracking subsystem.
//!
//! Absorbs `staging`, `ownedslab`, `pieces`, `heapfeed`, and `watch` behind
//! explicit, testable seams:
//! - [`CopySink`]: outbound copy submission seam (production D3D12 copy queue
//!   and deterministic [`FakeCopySink`] for tests).
//! - [`DirtyPageTracker`] + RAII [`DirtyWindow`]: dirty-page window lifecycle
//!   guarantees `ask_once_end` always runs on scope exit or panic, backed by
//!   [`Win32WatchTracker`] in production and [`BitmapDirtyTracker`] in tests.
//! - [`UploadBroker`]: high-level upload batching coordinator with contiguous
//!   region coalescing.

pub mod heapfeed;
pub(crate) mod ownedslab;
pub mod pieces;
pub(crate) mod staging;
pub(crate) mod watch;

use std::sync::Mutex;

#[cfg(test)]
use crate::host::CopyClass;

/// One logical buffer-to-buffer copy operation handed to a [`CopySink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyOp {
    pub dst_id: usize,
    pub dst_offset: u64,
    pub src_id: usize,
    pub src_offset: u64,
    pub len: u64,
    pub class: usize,
}

impl CopyOp {
    /// Returns true if `next` immediately follows `self` in both source and
    /// destination buffers with the same copy class.
    #[inline]
    pub fn can_coalesce_with(&self, next: &CopyOp) -> bool {
        self.dst_id == next.dst_id
            && self.src_id == next.src_id
            && self.class == next.class
            && self.dst_offset.checked_add(self.len) == Some(next.dst_offset)
            && self.src_offset.checked_add(self.len) == Some(next.src_offset)
    }
}

/// Outbound seam for recording and flushing batched CPU-to-GPU buffer copies.
pub trait CopySink: Send + Sync {
    fn record_copy(&self, op: CopyOp);
    fn flush(&self);
}

/// Deterministic in-memory [`CopySink`] adapter for unit tests.
#[derive(Default)]
pub struct FakeCopySink {
    ops: Mutex<Vec<CopyOp>>,
    flushes: std::sync::atomic::AtomicU64,
}

impl FakeCopySink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn recorded(&self) -> Vec<CopyOp> {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn flush_count(&self) -> u64 {
        self.flushes.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl CopySink for FakeCopySink {
    fn record_copy(&self, op: CopyOp) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(op);
    }

    fn flush(&self) {
        self.flushes.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// RAII guard representing an open submission-wide dirty-page observation
/// window. Dropping the guard always closes the window (even on early return
/// or unwind).
pub struct DirtyWindow {
    on_close: Option<Box<dyn FnOnce() + Send>>,
}

impl DirtyWindow {
    /// Opens a submission-wide Win32 write-watch window over `ranges` and
    /// closes it automatically via `watch::ask_once_end()` when dropped.
    pub(crate) fn open_win32(ranges: &[(usize, usize)]) -> Self {
        watch::ask_once(ranges);
        Self {
            on_close: Some(Box::new(|| {
                watch::ask_once_end();
            })),
        }
    }

    /// Creates a custom RAII window backed by `on_close` (used by test trackers).
    pub fn with_close(on_close: impl FnOnce() + Send + 'static) -> Self {
        Self { on_close: Some(Box::new(on_close)) }
    }

    /// Explicitly closes the window early; subsequent drop becomes a no-op.
    pub fn close(mut self) {
        if let Some(close) = self.on_close.take() {
            close();
        }
    }
}

impl Drop for DirtyWindow {
    fn drop(&mut self) {
        if let Some(close) = self.on_close.take() {
            close();
        }
    }
}

/// Outbound seam abstracting dirty-page detection (`GetWriteWatch`/VEH on
/// Windows, or an in-memory page bitmap in tests).
pub trait DirtyPageTracker: Send + Sync {
    fn open_window(&self, ranges: &[(usize, usize)]) -> DirtyWindow;
    fn is_range_dirty(&self, start: usize, end: usize) -> bool;
}

/// Production [`DirtyPageTracker`] backed by `upload::watch`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32WatchTracker;

impl DirtyPageTracker for Win32WatchTracker {
    fn open_window(&self, ranges: &[(usize, usize)]) -> DirtyWindow {
        DirtyWindow::open_win32(ranges)
    }

    fn is_range_dirty(&self, start: usize, end: usize) -> bool {
        watch::asked_any(start, end, |_, _| true).unwrap_or(true)
    }
}

/// Deterministic in-memory 4 KiB page-bitmap [`DirtyPageTracker`] for tests.
#[derive(Default)]
pub struct BitmapDirtyTracker {
    dirty_pages: Mutex<std::collections::BTreeSet<usize>>,
    active_windows: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl BitmapDirtyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark_dirty(&self, addr: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = addr >> 12;
        let last = addr.saturating_add(len - 1) >> 12;
        let mut set = self.dirty_pages.lock().unwrap_or_else(|e| e.into_inner());
        for page in first..=last {
            set.insert(page);
        }
    }

    pub fn active_window_count(&self) -> usize {
        self.active_windows.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl DirtyPageTracker for BitmapDirtyTracker {
    fn open_window(&self, _ranges: &[(usize, usize)]) -> DirtyWindow {
        let counter = std::sync::Arc::clone(&self.active_windows);
        counter.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        DirtyWindow::with_close(move || {
            counter.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        })
    }

    fn is_range_dirty(&self, start: usize, end: usize) -> bool {
        if end <= start {
            return false;
        }
        let first = start >> 12;
        let last = (end - 1) >> 12;
        let set = self.dirty_pages.lock().unwrap_or_else(|e| e.into_inner());
        set.range(first..=last).next().is_some()
    }
}

/// High-level upload batching broker that coalesces contiguous copy operations
/// before dispatching them to a [`CopySink`].
pub struct UploadBroker<S: CopySink> {
    sink: S,
}

impl<S: CopySink> UploadBroker<S> {
    pub fn new(sink: S) -> Self {
        Self { sink }
    }

    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// Coalesces adjacent contiguous copies and dispatches the minimal batch
    /// to the underlying [`CopySink`], returning the number of emitted copies.
    pub fn submit_coalesced(&self, ops: &[CopyOp]) -> usize {
        if ops.is_empty() {
            return 0;
        }
        let mut emitted = 0usize;
        let mut cur = ops[0];
        for &next in &ops[1..] {
            if cur.can_coalesce_with(&next) {
                cur.len += next.len;
            } else {
                self.sink.record_copy(cur);
                emitted += 1;
                cur = next;
            }
        }
        self.sink.record_copy(cur);
        emitted += 1;
        self.sink.flush();
        emitted
    }
}

/// Converts a [`CopyClass`] enum into its numeric class tag for [`CopyOp`].
#[cfg(test)]
#[inline]
pub(crate) const fn class_tag(class: CopyClass) -> usize {
    class as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_broker_coalesces_adjacent_contiguous_copies() {
        let broker = UploadBroker::new(FakeCopySink::new());
        let ops = [
            CopyOp { dst_id: 1, dst_offset: 0, src_id: 10, src_offset: 64, len: 128, class: class_tag(CopyClass::Heap) },
            CopyOp { dst_id: 1, dst_offset: 128, src_id: 10, src_offset: 192, len: 256, class: class_tag(CopyClass::Heap) },
            CopyOp { dst_id: 1, dst_offset: 512, src_id: 10, src_offset: 512, len: 64, class: class_tag(CopyClass::Heap) },
        ];
        let emitted = broker.submit_coalesced(&ops);
        assert_eq!(emitted, 2);
        assert_eq!(broker.sink().flush_count(), 1);
        let recorded = broker.sink().recorded();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].dst_offset, 0);
        assert_eq!(recorded[0].src_offset, 64);
        assert_eq!(recorded[0].len, 384);
        assert_eq!(recorded[1].dst_offset, 512);
        assert_eq!(recorded[1].len, 64);
    }

    #[test]
    fn bitmap_dirty_tracker_tracks_pages_and_closes_raii_window() {
        let tracker = BitmapDirtyTracker::new();
        tracker.mark_dirty(0x2000, 0x1500);
        assert!(!tracker.is_range_dirty(0x0000, 0x2000));
        assert!(tracker.is_range_dirty(0x2000, 0x2100));
        assert!(tracker.is_range_dirty(0x3000, 0x3500));
        assert!(!tracker.is_range_dirty(0x4000, 0x5000));

        assert_eq!(tracker.active_window_count(), 0);
        {
            let _win = tracker.open_window(&[(0x2000, 0x4000)]);
            assert_eq!(tracker.active_window_count(), 1);
        }
        assert_eq!(tracker.active_window_count(), 0);
    }
}
