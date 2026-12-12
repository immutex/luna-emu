//! Direct shadow lookup for the buffer views made at draw time
//! (`find_in_list` callers). The per-list weak memo that used to sit
//! here (`LARP_COPY_MEMO`, opt-in and unmeasured) was removed; the
//! direct find below is the path it fell back to when off.

/// The host copy of the title memory `[address, address + len)`.
pub(crate) fn find_in_list(
    address: u64,
    len: u64,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    crate::shadow::find(address, len)
}
