use super::sent::*;
use super::*;

/// One thing in the line of what waits for the card, in order. (A few
/// dozen in the line at most: the flights' size is not worth a box.)
#[allow(clippy::large_enum_variant)]
pub(crate) enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what,
    /// bytes, and the value of the flight's host queue fence from which the
    /// card has run everything before the write ([`Sent`]'s `writes`).
    Write(usize, crate::queue::Written, usize, u64),
    /// A fence signalled behind the flights before it.
    Signal(crate::fence::FenceRef, u64),
}

pub(crate) struct Line {
    pub(crate) line: Vec<Late>,
    /// The title memory the flights' shaders and read-backs may write
    /// (address, end), in order and joined.
    pub(crate) written: Vec<(usize, usize)>,
    /// `written` by owner (`Shadow` pointer, or `0` for read-backs), joined
    /// per owner so an aliased `Shadow` refresh sees writes of other copies.
    pub(crate) by_copy: Vec<(usize, usize, usize)>,
    /// Host lists in the flights.
    pub(crate) lists: usize,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    pub(crate) settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    pub(crate) poke: bool,
    /// Host lists of landed flights, with when they landed: reset and given
    /// back by the lander ([`lander`]), on no thread a settle or the frame
    /// waits for. Only the relay adds to it, once the card has run them.
    pub(crate) landed: Vec<(std::time::Instant, Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`late`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    pub(crate) in_hand: Vec<(usize, crate::queue::Written, usize)>,
}

// Bottom-of-pipe writes still in flight or being landed (labels, fence
// values: `Late::Write`) do not hold back a submission whose CPU-side
// reads touch them: 18-34 such writes are in the air each frame, and if
// one sits inside a range refreshed every submission (the frame heap,
// say) nearly every submission would wait; where they lie has not been
// looked at in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

impl Line {
    pub(crate) const fn new() -> Self {
        Self {
            line: Vec::new(),
            written: Vec::new(),
            by_copy: Vec::new(),
            lists: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            in_hand: Vec::new(),
        }
    }

    pub(crate) fn push_signal(&mut self, fence: crate::object::This, value: u64) -> bool {
        if self.line.is_empty() && !self.settling {
            return false;
        }
        self.line
            .push(Late::Signal(crate::fence::FenceRef::retain(fence), value));
        true
    }
}

pub(crate) fn settle_late_signal(fence: crate::fence::FenceRef, value: u64) {
    // A delivery, not the title's own signal: out-of-order flights from
    // two queues must not regress the completed value (`fence::set_monotonic`).
    crate::fence::set_monotonic(fence.as_this(), value);
}

pub(crate) static LINE: Mutex<Line> = Mutex::new(Line::new());
/// Told when a flight joins [`LINE`] or it is poked.
pub(crate) static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

pub(crate) fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock_or_poison()
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
pub(crate) const WHY_VALUE: usize = 4;
pub(crate) const WHY_STALE: usize = 5;
pub(crate) const WHY_READ: usize = 6;
pub(crate) const WHY_RUN: usize = 7;
pub(crate) const WHY_MOST: usize = 8;
pub(crate) const WHY_FENCE: usize = 10;
