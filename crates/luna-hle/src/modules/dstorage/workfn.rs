use super::command::*;
use super::queue::*;
use super::request::*;
use super::workers::*;

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Plain file reads have a bounce buffer too;
/// zlib before BCPack also holds the inflated source alongside the input.
pub(super) fn staging_bytes(request: &Request) -> u64 {
    let file = request.options & MEMORY_SOURCE == 0;
    let two_stages = request.options & ZLIB != 0 && request.options & BCPACK != 0;
    u64::from(file) * u64::from(request.source_size)
        + u64::from(two_stages) * u64::from(request.intermediate_size)
}

/// Notifies `luna_gpu::mips` that an unrun read's transient mip buffer failed
/// so its buffer and open mip-change counter are released, and writes
/// `E_ABORT` to an unrun status entry. Must be called without holding
/// the scheduler lock.
pub(super) fn drop_unrun(command: Command) {
    match command {
        Command::Read(_, Some(into)) => luna_gpu::mips::landed(into, false),
        Command::Status(status) => abort_status(&status),
        Command::Read(_, None) => {}
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
pub(super) fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut dropped = Vec::new();
    let mut dropped_requests = Vec::new();
    let mut aborted: Vec<Status> = Vec::new();
    let mut lanes = scheduler.lock();
    let Lanes {
        lanes: queues,
        destinations,
        ..
    } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    for command in lane.unsubmitted.drain(..) {
        match command {
            Command::Read(r, into) => {
                destinations.remove(r.address_destination());
                dropped_requests.push(r);
                if let Some(into) = into {
                    dropped.push(into);
                }
            }
            Command::Status(status) => aborted.push(status),
        }
    }
    for (_, r, _, into) in lane.reads.drain(..) {
        destinations.remove(r.address_destination());
        dropped_requests.push(r);
        if let Some(into) = into {
            dropped.push(into);
        }
    }
    aborted.extend(lane.statuses.drain(..).map(|(_, status)| status));
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
    drop(lanes);
    drop(dropped_requests);
    for into in dropped {
        luna_gpu::mips::landed(into, false);
    }
    for status in &aborted {
        abort_status(status);
    }
}
