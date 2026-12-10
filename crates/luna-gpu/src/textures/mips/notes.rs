use super::*;

/// The premises ([`premise`]): a handle not known (not of a handle's
/// shape, or never handed out); used after its release; a view or object
/// of another description than the handle's; bytes landing past a
/// buffer, at a handle, or twice in a buffer (requests that overlap); a
/// buffer never completed; a level's place in the layout disagreeing with a read
/// or a loaded texture's bytes; a read or issue with no change open; a
/// handle of one kind used as the other; an object at a loaded handle in a
/// layout that writes; a loaded handle's object mapped; a texture view or
/// object in the streaming arena; a CPU reader's texture with an object; a
/// level not read back; pages the system would not take back; of the kept
/// textures (module comment): a mip texture with no name; a name found
/// with another description; a read of a change answered from the store; a
/// piece detiled again that differs from what filled the found texture; no
/// budget reported for the card.
pub(super) const UNKNOWN: usize = 0;
pub(super) const STALE: usize = 1;
pub(super) const OTHER_DESC: usize = 2;
pub(super) const OUTSIDE: usize = 3;
pub(super) const UNLANDED: usize = 4;
pub(super) const PLACE: usize = 5;
pub(super) const NO_CHANGE: usize = 6;
pub(super) const OTHER_KIND: usize = 7;
pub(super) const LAYOUT: usize = 8;
pub(super) const MAPPED: usize = 9;
pub(super) const ARENA: usize = 10;
pub(super) const READ_OBJECT: usize = 11;
pub(super) const NOT_READ: usize = 12;
pub(super) const NOT_GIVEN: usize = 13;
pub(super) const KEPT_UNNAMED: usize = 14;
pub(super) const KEPT_OTHER_DESC: usize = 15;
pub(super) const KEPT_READ: usize = 16;
pub(super) const KEPT_DIFFERENT: usize = 17;
pub(super) const KEPT_NO_BUDGET: usize = 18;
pub(super) const PREMISES: usize = 19;
pub(super) const PREMISE_NAMES: [&str; PREMISES] = [
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
];
/// Since the start, in every build.
pub(super) static WRONG: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];

/// A premise of the design found wrong: counted, said once per kind (with
/// `what`), in every build.
pub(super) fn premise(kind: usize, what: impl FnOnce() -> String) {
    if WRONG[kind].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "mip handles: a premise is wrong: {}: {} (said once; counted in the line \"mip handles: premises\")",
            PREMISE_NAMES[kind],
            what()
        );
    }
}

thread_local! {
    /// The loaded textures handed out on this thread since its last place
    /// ended ([`placed_pages`]): handle, memory, bytes.
    pub(super) static NOTES: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}
