use super::execute::*;
use super::factory::*;
use super::queue::*;
#[cfg(feature = "diagnostics")]
use super::workers::*;
use super::*;

impl super::queue::Scheduler {
    pub(super) fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock_or_poison()
    }
}

/// Keeps BCPack requests' decoded bytes in `dir` (a folder of the cache)
/// across runs ([`store`]).
pub fn use_cache(dir: std::path::PathBuf) {
    store::open(dir);
}

/// Requests waiting for a worker and running, over every queue.
#[cfg(feature = "diagnostics")]
pub(super) fn depth_now() -> (usize, usize) {
    let Some(scheduler) = scheduler() else {
        return (0, 0);
    };
    let lanes = scheduler.lock();
    lanes
        .lanes
        .values()
        .fold((0, 0), |(w, r), l| (w + l.reads.len(), r + l.running.len()))
}

/// A worker: runs the next read of the most deserving queue.
pub(super) fn work(scheduler: &'static Scheduler) {
    #[cfg(windows)]
    // SAFETY: pseudo-handle is valid for the current thread; keep decompression below title threads.
    unsafe {
        windows_sys::Win32::System::Threading::SetThreadPriority(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
        );
    }
    let mut lanes = scheduler.lock();
    loop {
        let Some(mut job) = lanes.start() else {
            lanes = scheduler
                .work
                .wait(lanes)
                .unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        stats::started(job.queued);
        // A panic in execute must not wedge the scheduler: staging release,
        // mip landing and `finish` below are the job's completion accounting,
        // and skipping them leaks staging and strands the lane's queue.
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            execute(&job.request, job.into.as_ref())
        })) {
            Ok(result) => result,
            Err(_) => {
                tracing::error!("dstorage: a read panicked; completing it as failed");
                Err(INVALID_DATA)
            }
        };
        // Release source staging budget before synchronous mip landing so another
        // queued read can enter staging without waiting on GPU upload scheduling.
        if matches!(job.into, Some(Destination::Buffer(_))) && job.staging > 0 {
            let mut lanes = scheduler.lock();
            lanes.release_staging(&mut job);
            if std::mem::take(&mut lanes.starved) {
                scheduler.work.notify_all();
            }
        }
        // A read into a mip handle's transient buffer: its bytes are in
        // (or failed), and the buffer it completes is detiled and its copy
        // queued here, before the status entry after it is written
        // (`Lanes::finish`): a view the title writes after the status never
        // names a level whose copy is not queued. Its hold on the buffer's
        // memory goes with it.
        if let Some(into) = job.into.take() {
            luna_gpu::mips::landed(into, result.is_ok());
        }
        stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
        // Release the file handle before taking the scheduler lock and before
        // `Lanes::finish` publishes status completion.
        job.request.release_file();
        lanes = scheduler.lock();
        lanes.finish(&job, result.map(drop));
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}
