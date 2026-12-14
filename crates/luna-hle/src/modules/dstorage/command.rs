use super::factory::*;
use super::queue::*;
use super::request::*;
use super::status::*;
use super::workers::*;
use super::workfn::*;
use super::*;

// Request options.
/// Inflate zlib (RFC 1950) data.
pub(super) const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
pub(super) const BCPACK: u64 = 0xf << 1;
/// The destination is physical pages: the title's streaming pager's pool
/// named its pages so, and it does not run (`luna_gpu::pager`), so every
/// read names its destination by address. A request with it fails, said
/// once ([`execute`]).
pub(super) const PAGE_DESTINATION: u64 = 1 << 21;
pub(super) const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

pub(super) enum Command {
    /// A read, with where its address destination lies, asked at its
    /// enqueue (`luna_gpu::mips::destination`; none for page
    /// destinations): from then on the request names that memory, and one
    /// in a mip handle's transient buffer holds the buffer's memory until
    /// the request has run (`luna_gpu::mips::landed`) or is dropped
    /// unrun (a queue closed).
    Read(QueuedRequest, Option<Destination>),
    Status(Status),
}

/// A status entry to write, holding a reference on its array.
pub(super) struct Status {
    pub(super) array: Array,
    pub(super) index: u32,
    /// When the title submitted it.
    pub(super) submitted: Stamp,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    pub(super) fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

/// Writes `E_ABORT` to a status entry that will never be flushed
/// (its queue closed, or never started): a poller must see the
/// abort, not wait on `E_PENDING` forever.
pub(super) fn abort_status(status: &Status) {
    status.entry().store(E_ABORT, Ordering::Release);
}

pub(super) extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let into = request
        .address_destination()
        .map(|(at, len)| luna_gpu::mips::destination(at, len));
    queue(this, Command::Read(QueuedRequest::new(request), into));
}

pub(super) extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
            submitted: Stamp::now(),
        }),
    );
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by sub_1428CB7D0; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn` 0x1400E88F0) makes their destinations: first
/// `xmem_pager_flush` 0x140F2C470 maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame` 0x1455AA6A0,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`
/// 0x14221BA60 leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
pub(super) fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        drop_unrun(command);
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let has_unsubmitted = {
            let Lanes {
                lanes: queues,
                destinations,
                ..
            } = &mut *lanes;
            let Some(lane) = queues.get_mut(&id).filter(|l| !l.closed) else {
                drop(lanes);
                drop_unrun(command);
                return; // closed: dropped (a status releases its array; mip reads land failed)
            };
            // One slot stays free, as the console's count of empty slots says.
            if lane.entries() + 1 < lane.capacity.max(2) {
                if let Command::Read(r, _) = &command {
                    destinations.add(r.address_destination());
                }
                lane.unsubmitted.push(command);
                return;
            }
            !lane.unsubmitted.is_empty()
        };
        // Full with commands the title has not submitted: nothing would
        // ever make room. They go now.
        if has_unsubmitted {
            lanes.submit(id);
            scheduler.work.notify_all();
            continue;
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) extern "system" fn submit(this: QueueRef) {
    let _zone = luna_tracy::zone!("dstorage: the title submits");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::trace!(commands = pending, "dstorage: submit");
    lanes.submit(id);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
pub(super) extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}
