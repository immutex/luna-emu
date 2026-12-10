use super::*;

/// Whether a queue's submissions go to the card without a wait for each:
/// always but in the timing run (`LARP_GPU_TIMING`, [`timing_on`]), which
/// waits for every list on its own, in a build without diagnostics too.
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in one run a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// So a queue's submission is sent and joins a line of "flights"
/// ([`Flight`]); the thread goes on to the next one while the card runs.
/// A thread of its own ([`relay_worker`]) lands flights as soon as the
/// card has run them, in the order they were sent and without the
/// submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. Where the title, or our own preparing, can observe what
/// the flights do, [`Host::settle`] waits until that thread has landed
/// what is in the air. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a read-back or
///    map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]); a read that runs no code of ours waits only
///    until the flights that declared that memory have landed, not for
///    everything in the air (the walls of the first room were found drawn
///    in every run with this and in fewer than half without it);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, the title wrote a page of it since it was last
///    copied, and the bytes the title changed cannot be put in beside the
///    flights' writes ([`stale_under_flights`], below);
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the flights hold [`LATE_MOST`] host lists: it waits until there are
///    fewer, not until there are none.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind the fence signal right after the list that ends at the
/// write (the flight's own signal for a write no wait had named when it
/// was recorded), which is the order the wait asks for.
///
/// With every settle done on the thread that holds the submission lock
/// (wait for everything in the air, copy back with the card standing, only
/// then go on preparing) the frame stayed a relay: the card worked about
/// 242 ms of it and one thread prepared, waited and copied back for about
/// 220. What makes landing on another thread safe is in
/// `crate::shadow`'s notes on the relay (ranges counted per flight; a merge that never
/// stores into memory the card may be writing; sends to card copies
/// numbered) and here: flights land in the order of [`LINE`] by one
/// thread, so a later flight's results never reach title memory before an
/// earlier flight's; the compare on the card stores the hash it made, so
/// each flight's compare flags exactly what changed since the compare
/// before it, however late the pieces are fetched; the fetch goes to the
/// queue under [`QUEUE_ORDER`], which says which sends of title bytes the
/// card had received when it ran.
///
/// Where the title wrote a page that lies in a range a flight's shaders
/// may write, the bytes the title changed are found (the page as it is now
/// against what the copy held when the flight was prepared) and put into
/// the copy, and only those: what the flight's shaders write beside them
/// stays (`Shadow::merge_under_writes`). The flights are settled for it
/// only where that cannot be done: memory that is not write-watched, or a
/// copy in the card's memory with more changed runs than a submission
/// should send up one by one. Settling there instead settled the flights
/// five times a frame of twelve in one run, each time with the card's work
/// still to wait for: 172 ms a frame of waiting were left of 200. What
/// differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
///
/// The present is no point where flights are settled either. The copy to
/// the back buffer is sent as a flight of its own (`Host::execute_own`, a
/// list of its own for each present in the air) and the swap chain is told
/// to present behind it; the queue's call returns, and the card finishes
/// the frame while the title records the next one. What is left out with
/// it: the look whether the presented frame is black (diagnostics; it
/// reads the frame back at once). A frame that is saved or listed is
/// presented the old way. Once every second and a half a submission
/// settles the flights all the same, for the sweep that lets idle host
/// objects go (it needs nothing in the air).
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    !timing_on()
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`late`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
pub(crate) static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`late`]): who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
pub(crate) static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`late`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
pub(crate) static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Set and read with [`QUEUE_ORDER`] held.
pub(crate) struct FetchMark {
    pub(crate) fence: ID3D12Fence,
    pub(crate) value: u64,
    pub(crate) told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}
pub(crate) static RELAY_FETCH: Mutex<Option<FetchMark>> = Mutex::new(None);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`late`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
pub(crate) static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
pub(crate) static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}
