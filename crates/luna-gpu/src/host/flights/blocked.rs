use super::line::*;
use super::planned::*;
use super::readsettle::*;
use super::relaymark::*;
use super::*;

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
pub(crate) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` of `copy` overlaps an in-flight write belonging to
/// another host copy or to a read-back (`owner == 0`).
pub(crate) fn touches_other(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    copy: usize,
    from: usize,
    to: usize,
) -> bool {
    if !touches(written, from, to) {
        return false;
    }
    // `by_copy` is joined per owner (sorted by owner, then from): walk
    // owner groups and binary-search within each instead of scanning
    // every range.
    let mut at = 0;
    while at < by_copy.len() {
        let owner = by_copy[at].0;
        let end = by_copy.partition_point(|e| e.0 <= owner);
        if owner != copy {
            let lo = at + by_copy[at..end].partition_point(|e| e.2 <= from);
            if lo < end && by_copy[lo].1 < to {
                return true;
            }
        }
        at = end;
    }
    false
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
pub(crate) fn join_ranges(
    ranges: &mut Vec<(usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize)>,
) {
    // `ranges` is already joined (sorted, disjoint); only the appended
    // tail needs sorting, then the two streams merge in order.
    let joined_len = ranges.len();
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges[joined_len..].sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let (head, tail) = ranges.split_at(joined_len);
    let (mut hi, mut ti) = (0, 0);
    while hi < head.len() || ti < tail.len() {
        let next = match (head.get(hi), tail.get(ti)) {
            (Some(h), Some(t)) if t.0 < h.0 => {
                ti += 1;
                *t
            }
            (Some(h), _) => {
                hi += 1;
                *h
            }
            (None, Some(t)) => {
                ti += 1;
                *t
            }
            (None, None) => break,
        };
        match out.last_mut() {
            Some(last) if next.0 <= last.1 => last.1 = last.1.max(next.1),
            _ => out.push(next),
        }
    }
    *ranges = out;
}

/// `(owner, from, to)` ranges joined per `owner` where they overlap or touch.
pub(crate) fn join_copy_ranges(
    ranges: &mut Vec<(usize, usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    // As `join_ranges`: the joined prefix merges with the sorted tail.
    let joined_len = ranges.len();
    ranges.extend(more.into_iter().filter(|r| r.1 < r.2));
    ranges[joined_len..].sort_unstable();
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(ranges.len());
    let (head, tail) = ranges.split_at(joined_len);
    let (mut hi, mut ti) = (0, 0);
    while hi < head.len() || ti < tail.len() {
        let next = match (head.get(hi), tail.get(ti)) {
            (Some(h), Some(t)) if t.0 < h.0 || (t.0 == h.0 && t.1 < h.1) => {
                ti += 1;
                *t
            }
            (Some(h), _) => {
                hi += 1;
                *h
            }
            (None, Some(t)) => {
                ti += 1;
                *t
            }
            (None, None) => break,
        };
        match out.last_mut() {
            Some(last) if last.0 == next.0 && next.1 <= last.2 => last.2 = last.2.max(next.2),
            _ => out.push(next),
        }
    }
    *ranges = out;
}

/// Whether anything is in the air.
pub(crate) fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures, or
/// another host copy over the same bytes) and runs steps of ours that may
/// read or write it anywhere; what the flights write is not there yet.
pub(crate) fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let _zone = luna_tracy::zone!("late_blocked");
    let (written, by_copy) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), line.by_copy.clone())
    };
    blocked_by(&written, &by_copy, runs, true)
}

/// [`blocked_by`] over one slice of steps against `written` (joined) and
/// `by_copy` (per owner): `(reason,
/// read_stat)`, with `WHY_RUN` taking precedence over an earlier `WHY_READ`.
/// Merges #191 (aliased refreshes, read-backs, late writes) and #207
/// (`Step::HostRead`, run-first ordering).
pub(crate) fn blocked_by_steps<'a>(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    steps: impl IntoIterator<Item = &'a Step>,
) -> Option<(usize, Option<usize>)> {
    if written.is_empty() {
        return None;
    }
    let any_written = |from: usize, to: usize| touches(written, from, to);
    let mut read_stat: Option<Option<usize>> = None;
    for step in steps {
        match step {
            &Step::Copy(dst, src, len, _) => {
                // Done on the card in queue order ([`copy_late`]).
                if planned(step) {
                    continue;
                }
                if read_stat.is_none()
                    && (any_written(src, src + len) || any_written(dst, dst + len))
                {
                    read_stat = Some(Some(15));
                }
            }
            &Step::Fill(_, src, len, _) => {
                // Done on the card in the list's prelude ([`fill_late`]).
                if read_stat.is_none() && !planned(step) && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            &Step::HostRead(src, len, _) => {
                if read_stat.is_none() && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            Step::Refresh(shadow, address, len, _) => {
                if read_stat.is_none() && !planned(step) {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            // A refresh of exactly a range reads title memory as a refresh does.
            Step::Exact(shadow, address, len, _) => {
                if read_stat.is_none() {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            Step::Run(_) => return Some((WHY_RUN, None)),
            Step::GpuWrite(..) | Step::Host(_) => {}
        }
    }
    read_stat.map(|stat| (WHY_READ, stat))
}

/// [`late_blocked`] against `written` (joined) and `by_copy` (per owner);
/// `count` whether the kind of read is
/// counted for the frame line.
pub(crate) fn blocked_by(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    runs: &[&HostList],
    count: bool,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let mut read_stat: Option<Option<usize>> = None;
    for list in runs {
        let deferred = list.deferred();
        if let Some((why, stat)) = blocked_by_steps(written, by_copy, &deferred.copies) {
            if why == WHY_RUN {
                return Some(WHY_RUN);
            }
            if read_stat.is_none() {
                read_stat = Some(stat);
            }
        }
    }
    if let Some(stat) = read_stat {
        if count && let Some(slot) = stat {
            LATE_STATS[slot].fetch_add(1, Ordering::Relaxed);
        }
        return Some(WHY_READ);
    }
    None
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
pub(crate) fn stale_under_flights(runs: &[&HostList]) -> bool {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            // A range brought up to date exactly by the engine's size
            // (`Step::Exact`) leaves what shaders may be writing alone just
            // as a plain refresh does.
            let refreshed = match step {
                Step::Refresh(shadow, address, len, _) => Some((shadow, address, len)),
                Step::Exact(shadow, address, len, _) => Some((shadow, address, len)),
                _ => None,
            };
            if let Some((shadow, address, len)) = refreshed
                && shadow.writes_pending()
            {
                match spans.iter_mut().find(|s| Arc::ptr_eq(&s.0, shadow)) {
                    Some(s) => (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len)),
                    None => spans.push((shadow.clone(), *address, *address + *len)),
                }
            }
        }
    }
    // The title's bytes are put in beside the flights' writes; a settle is
    // still due where that could not be done. At most this many changed
    // runs go up to copies in the card's memory, each a copy of its own
    // there.
    let mut runs_left = 512;
    spans
        .iter()
        .any(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left))
}

#[cfg(test)]
mod blocked_tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize) -> Step {
        Step::Copy(dst, src, len, crate::host::StepFrom::CopyRegion)
    }

    fn fill(src: usize, len: usize) -> Step {
        Step::Fill(0, src, len, crate::host::StepFrom::FillTable)
    }

    /// `written`: one flight-written range [0x1000, 0x2000).
    const W: &[(usize, usize)] = &[(0x1000, 0x2000)];

    #[test]
    fn nothing_written_blocks_nothing_even_a_run() {
        let steps = vec![copy(0x1000, 0x1000, 0x100)];
        assert_eq!(blocked_by_steps(&[], &[], &steps), None);
        let steps = vec![Step::Run(Box::new(|| {}))];
        assert_eq!(blocked_by_steps(&[], &[], &steps), None);
        assert!(!touches(W, 0x2000, 0x1000)); // empty range
        assert!(!touches(W, 0x2000, 0x3000)); // just past
        assert!(!touches(W, 0x0000, 0x1000)); // just before
        assert!(touches(W, 0x1FFF, 0x2000));
    }

    #[test]
    fn a_copy_meeting_written_source_or_destination_is_a_read_block() {
        // Source meets the flight's writes.
        let steps = vec![copy(0x8000, 0x1800, 0x100)];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_READ, Some(15))));
        // Destination meets them (the copy would land title bytes the
        // flight overwrites, read off title memory).
        let steps = vec![copy(0x1800, 0x8000, 0x100)];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_READ, Some(15))));
        // Neither side meets them: no block.
        let steps = vec![copy(0x8000, 0x9000, 0x100)];
        assert_eq!(blocked_by_steps(W, &[], &steps), None);
        // Zero-length copy at the boundary meets nothing.
        let steps = vec![copy(0x1000, 0x1000, 0)];
        assert_eq!(blocked_by_steps(W, &[], &steps), None);
    }

    #[test]
    fn fill_and_host_read_meeting_written_bytes_are_read_blocks() {
        let steps = vec![fill(0x1800, 0x100)];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_READ, Some(16))));
        let steps = vec![Step::HostRead(0x1800, 0x100, Box::new(|| {}))];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_READ, Some(16))));
        let steps = vec![fill(0x8000, 0x100)];
        assert_eq!(blocked_by_steps(W, &[], &steps), None);
    }

    #[test]
    fn the_first_reading_step_names_the_reason() {
        // Fill (16) ahead of copy (15): the fill's reason stands.
        let steps = vec![fill(0x1800, 0x100), copy(0x1800, 0x8000, 0x100)];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_READ, Some(16))));
        // Copy (15) ahead of fill (16): the copy's reason stands.
        let steps = vec![copy(0x1800, 0x8000, 0x100), fill(0x1800, 0x100)];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_READ, Some(15))));
    }

    #[test]
    fn a_run_step_outranks_an_earlier_read_block() {
        // The precedence the settle elision depends on: a `Run` may write
        // title memory anywhere, so WHY_RUN wins whatever came before it.
        let steps = vec![copy(0x1800, 0x8000, 0x100), Step::Run(Box::new(|| {}))];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_RUN, None)));
        let steps = vec![Step::Run(Box::new(|| {}))];
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_RUN, None)));
        // Non-reading host work alone does not block.
        let steps = vec![Step::Host(Box::new(|| {}))];
        assert_eq!(blocked_by_steps(W, &[], &steps), None);
    }

    #[test]
    fn touches_other_needs_another_owners_overlap_under_written() {
        // `by_copy` as `join_copy_ranges` leaves it: by owner, then from.
        let by_copy = [
            (0usize, 0x8000, 0x9000),
            (7, 0x1000, 0x2000),
            (9, 0x4000, 0x5000),
        ];
        // Own writes only: a refresh of copy 7 over them is not blocked.
        assert!(!touches_other(W, &by_copy, 7, 0x1000, 0x2000));
        // Another copy's writes under the refresh's range (the union in
        // `written` covers it, said by copy 9's own range here).
        let written = [(0x1000, 0x2000), (0x4000, 0x5000)];
        assert!(touches_other(&written, &by_copy, 7, 0x4500, 0x4600));
        // A read-back's writes (owner 0) block every copy.
        let written = [(0x8000, 0x9000)];
        assert!(touches_other(&written, &by_copy, 7, 0x8100, 0x8200));
        assert!(!touches_other(&written, &by_copy, 0, 0x8100, 0x8200));
        // by_copy overlap alone, nothing in `written` there: not blocked.
        assert!(!touches_other(W, &by_copy, 7, 0x8300, 0x8400));
        // Written overlap alone, no by_copy entry there: not blocked.
        assert!(!touches_other(W, &[], 7, 0x1800, 0x1900));
    }

    #[test]
    fn a_planned_copy_is_not_a_read_block() {
        // Insert this step into the thread's plan (as `plan_card_order`
        // would for a card copy): its overlap no longer blocks.
        let steps = vec![copy(0x8000, 0x1800, 0x100)];
        let at = &steps[0] as *const Step as usize;
        PLANNED.with(|p| {
            p.borrow_mut().insert(at, Planned::Wait(0, 0x1800, 0x1900));
        });
        let verdict = blocked_by_steps(W, &[], &steps);
        PLANNED.with(|p| p.borrow_mut().clear());
        assert_eq!(verdict, None);
        // Without the plan entry the same step blocks (control).
        assert_eq!(blocked_by_steps(W, &[], &steps), Some((WHY_READ, Some(15))));
    }

    #[test]
    fn joins_merge_overlapping_and_touching_ranges_only() {
        let mut ranges: Vec<(usize, usize)> = vec![(0x3000, 0x4000)];
        join_ranges(
            &mut ranges,
            [(0x1000, 0x2000), (0x2000, 0x2800), (0x9000, 0x9000)],
        );
        assert_eq!(ranges, vec![(0x1000, 0x2800), (0x3000, 0x4000)]);

        let mut by_copy: Vec<(usize, usize, usize)> = vec![(7, 0x1000, 0x2000)];
        join_copy_ranges(
            &mut by_copy,
            [
                (7, 0x2000, 0x2400),
                (9, 0x1800, 0x2800),
                (7, 0x9000, 0x9000),
            ],
        );
        assert_eq!(by_copy, vec![(7, 0x1000, 0x2400), (9, 0x1800, 0x2800)]);
    }
}
