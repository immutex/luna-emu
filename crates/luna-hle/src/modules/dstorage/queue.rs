use super::command::*;
use super::factory::*;
use super::request::*;
use super::workfn::*;
use super::*;

/// A queue object: its lane in the scheduler.
pub(super) struct Queue {
    pub(super) id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

pub(super) type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
pub(super) struct Scheduler {
    pub(super) lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    pub(super) work: Condvar,
    /// A request finished (for full queues and `close`).
    pub(super) finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
pub(super) const PRIORITY_CLASSES: usize = 4;
pub(super) const COST: [u64; PRIORITY_CLASSES] = [1000, 100, 10, 1];
/// The console's default staging buffer.
pub(super) const STAGING: u64 = 32 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start` pauses bypasses so in-flight staging drains.
pub(super) const MAX_HOL_BYPASS: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct BlockedWinner {
    pub(super) lane: u64,
    pub(super) seq: u64,
    pub(super) bypasses: usize,
}

pub(super) struct Lanes {
    pub(super) lanes: HashMap<u64, Lane>,
    pub(super) destinations: destinations::Destinations,
    pub(super) next_id: u64,
    /// Submission order over all queues.
    pub(super) next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    pub(super) staged: u64,
    pub(super) staging: u64,
    /// A start waited for staging space since the last finish.
    pub(super) starved: bool,
    /// Blocked minimum-virtual-time winner and its bypass count for HoL fairness.
    pub(super) blocked: Option<BlockedWinner>,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    pub(super) clock: [u64; PRIORITY_CLASSES],
    pub(super) now: u64,
    pub(super) lane_now: [u64; PRIORITY_CLASSES],
}

/// A queue's requests in the scheduler.
pub(super) struct Lane {
    pub(super) class: usize,
    pub(super) capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    pub(super) clock: u64,
    /// Enqueued, not yet submitted.
    pub(super) unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started (with when they
    /// were submitted, and their destination: [`Command::Read`]), status
    /// entries not written, reads running, and failures not yet reported.
    pub(super) reads: VecDeque<(u64, QueuedRequest, Stamp, Option<Destination>)>,
    pub(super) statuses: VecDeque<(u64, Status)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    pub(super) running: BTreeMap<u64, Option<(usize, usize)>>,
    pub(super) failures: BTreeMap<u64, HRESULT>,
    pub(super) closed: bool,
}

// SAFETY: requests point into title memory and our own objects; file sources
// and status arrays count their references atomically, and title buffers stay
// valid until the title has seen them complete.
unsafe impl Send for Lane {}

/// A read a worker runs.
pub(super) struct Job {
    pub(super) lane: u64,
    pub(super) seq: u64,
    pub(super) request: QueuedRequest,
    /// Its destination ([`Command::Read`]), taken when it has run.
    pub(super) into: Option<Destination>,
    pub(super) staging: u64,
    pub(super) queued: Stamp,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}
