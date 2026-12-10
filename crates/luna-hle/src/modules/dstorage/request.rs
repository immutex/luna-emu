use super::command::*;
use super::workers::*;
use super::*;

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Request {
    pub(super) options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    pub(super) destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    pub(super) _page_offset: u64,
    pub(super) destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    pub(super) source: *const c_void,
    pub(super) offset: u64,
    pub(super) source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    pub(super) intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    pub(super) tag: u64,
    pub(super) name: *const c_char,
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    pub(super) fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0)
            .then_some((self.destination as usize, self.destination_size as usize))
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in `[at, at + len)` by address: the streaming
/// allocator's question before it hands a released block out again
/// (`luna_gpu::pager` `install`).
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    let Some(scheduler) = scheduler() else {
        return false;
    };
    scheduler.lock().destinations.meets(at, len)
}
