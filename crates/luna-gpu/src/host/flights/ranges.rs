/// The most host lists in the air before the submitting thread waits for
/// fewer (128 stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, in three runs;
/// 256 still stalled heavy 213-list gameplay frames at 1.2 frames in flight,
/// hitting 0.74 ms p90 / 4.78 ms p99 / 8.53 ms max in `most` while dynamic
/// single slots peaked at 12.4% and staged slots at 8.0%; 512 lets ~2.4
/// heavy frames overlap comfortably within `IDLE_MOST = 1024`): their dynamic
/// descriptor slots, upload memory and scratch chunks are held until then.
pub(crate) const LATE_MOST: usize = 512;

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
pub(crate) type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
pub(crate) type Closed = (
    std::sync::Arc<crate::shadow::Shadow>,
    Vec<(usize, usize)>,
    std::sync::Arc<crate::shadow::Shadow>,
);

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
pub(crate) fn closed_in_line(
    closed: &[Closed],
) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed.iter().flat_map(|(_, ranges, from)| {
        ranges
            .iter()
            .map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b))
    })
}

/// Adds ranges not already present, retaining a borrowed slice when no
/// new range is needed. The callback receives each duplicate in input order.
pub(crate) fn merge_release_ranges(
    into: &mut std::borrow::Cow<'_, [(usize, usize)]>,
    ranges: &[(usize, usize)],
    mut duplicate: impl FnMut((usize, usize)),
) {
    for &range in ranges {
        if into.contains(&range) {
            duplicate(range);
        } else {
            into.to_mut().push(range);
        }
    }
}
