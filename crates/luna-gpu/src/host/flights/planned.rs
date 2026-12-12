use super::blocked::*;
use super::lateflags::*;
use super::line::*;
use super::*;

/// A copy between host copies on the card, ahead of a submission's lists:
/// from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes. Ahead
/// of all the lists, as the title buffer copies done on the CPU and the
/// refreshes are (their bytes go up before the lists).
pub(crate) struct CardCopy {
    pub(crate) src: std::sync::Arc<crate::shadow::Shadow>,
    pub(crate) from: u64,
    pub(crate) dst: std::sync::Arc<crate::shadow::Shadow>,
    pub(crate) to: u64,
    pub(crate) len: u64,
}

/// What a submission does on the card for a step instead of settling
/// ([`copy_late`], [`refresh_late`]), by the step's address.
pub(crate) enum Planned {
    /// A title buffer copy: from this copy into that one; its source
    /// (address, bytes); and other copies that hold destination bytes the
    /// submission refreshes, with the destination bytes each holds
    /// (address, end), copied into from the source too.
    Copy(
        std::sync::Arc<crate::shadow::Shadow>,
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ),
    /// A refresh: these ranges (address, end) from these copies after it.
    Refresh(Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>),
    /// A fill of upload memory ([`fill_late`]): from this copy (at this
    /// offset) into this scratch chunk (at that offset); its list in the
    /// submission and the title bytes it reads (from, to).
    Fill(
        std::sync::Arc<crate::shadow::Shadow>,
        ID3D12Resource,
        u64,
        u64,
        usize,
        usize,
        usize,
    ),
    /// A fill of upload memory ([`fill_late`]) that is done on the CPU as
    /// before, once the flights that write `[from, to)` have landed: they
    /// are waited for before the steps of its list (the list's index in
    /// the submission, from, to), not before the submission's.
    Wait(usize, usize, usize),
}

thread_local! {
    /// The card copies of the submission the thread prepares, sent in a
    /// list of their own right behind the send-up of host copies' changes
    /// and ahead of the submission's lists ([`Host::card_before`]).
    pub(crate) static CARD_COPIES: std::cell::RefCell<Vec<CardCopy>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The submitting thread's plan for the submission it prepares.
    pub(crate) static PLANNED: std::cell::RefCell<FastMap<usize, Planned>> =
        std::cell::RefCell::new(FastMap::default());
}

/// Whether the submission's plan takes `step` to the card.
pub(crate) fn planned(step: &Step) -> bool {
    PLANNED.with(|p| {
        let p = p.borrow();
        !p.is_empty() && p.contains_key(&(step as *const Step as usize))
    })
}

/// Since the last frame-rate line: title buffer copies done on the card
/// ([`copy_late`]), and their bytes; such copies left to the settle;
/// refreshes followed by card copies ([`refresh_late`]), and the bytes;
/// such refreshes left to the settle; steps taken off the plan after the
/// asking ([`recheck_plan`]), and the waits that made (microseconds); card
/// copies of a title buffer copy's bytes into other copies over its
/// destination; refreshes so followed of copies not in the card's memory.
pub(crate) static CARD_ORDER: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Since the last frame-rate line, [`recheck_plan`]: steps taken off the
/// plan by kind (a title buffer copy, a refresh, a fill) and why their
/// source counted as written under the flights' writes (`Shadow::stale_why`:
/// the memory not write-watched, the asking not covering it, a page of it
/// written since the copy took it), at `kind * 3 + why`.
pub(crate) static RECHECK: [std::sync::atomic::AtomicU64; 9] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Clones the host copy named by step `step_idx` of `runs[list]`, only when
/// [`plan_card_order`] actually adds a card-planned copy or refresh for it.
pub(crate) fn clone_step_shadow(
    runs: &[&HostList],
    list: usize,
    step_idx: usize,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let deferred = runs.get(list)?.deferred();
    match deferred.copies.get(step_idx)? {
        Step::Refresh(shadow, ..) | Step::Exact(shadow, ..) | Step::GpuWrite(shadow, ..) => {
            Some(shadow.clone())
        }
        _ => None,
    }
}

/// Before a submission sent ahead is checked against the flights: which of
/// its steps the card can do in queue order instead ([`copy_late`],
/// [`refresh_late`]); and, with [`fill_late`], counts its fills that meet
/// a flight's writes now.
pub(crate) fn plan_card_order(runs: &[&HostList]) {
    let _zone = luna_tracy::zone!("plan_card_order");
    use std::sync::Arc;
    PLANNED.with(|p| p.borrow_mut().clear());
    CARD_COPIES.with(|c| c.borrow_mut().clear());
    if !(copy_late() || refresh_late() || fill_late()) {
        return;
    }
    // The card copies go in a list of the card's own work.
    let card = CARD_WORK.lock_or_poison().is_some();
    let snap = air_snapshot();
    if snap.0.is_empty() {
        return;
    }
    let (written, by_copy) = (&snap.0, &snap.1);
    let owners: Vec<(usize, Arc<crate::shadow::Shadow>)> = {
        let line = line();
        let mut owners: Vec<(usize, Arc<crate::shadow::Shadow>)> = Vec::new();
        for item in &line.line {
            if let Late::Run(flight) = item {
                // (Closed ranges count as the copy's they came from.)
                for shadow in flight
                    .back
                    .iter()
                    .map(|(s, _)| s)
                    .chain(flight.closed.iter().map(|(_, _, from)| from))
                {
                    let key = Arc::as_ptr(shadow) as usize;
                    if !owners.iter().any(|o| o.0 == key) {
                        owners.push((key, shadow.clone()));
                    }
                }
            }
        }
        owners
    };
    let any_written = |from: usize, to: usize| touches(&written, from, to);
    // The steps, one list after another: (list, step index, step address, kind,
    // the title bytes it touches, the copy pointer it names). Kinds: 0 copy
    // (and its source second), 1 fill, 2 refresh, 3 other reads, 4 shader
    // writes, 5 a step that may write title memory anywhere.
    struct Item {
        list: usize,
        step_idx: usize,
        at: usize,
        kind: u8,
        from: usize,
        to: usize,
        src: usize,
        shadow_ptr: usize,
    }
    let mut items: Vec<Item> = Vec::new();
    for (i, list) in runs.iter().enumerate() {
        for (step_idx, step) in list.deferred().copies.iter().enumerate() {
            let at = step as *const Step as usize;
            let item = |kind, from, len, src, shadow_ptr| Item {
                list: i,
                step_idx,
                at,
                kind,
                from,
                to: from + len,
                src,
                shadow_ptr,
            };
            items.push(match step {
                &Step::Copy(dst, src, len, _) => item(0, dst, len, src, 0),
                &Step::Fill(dst, src, len, _) => item(1, src, len, dst, 0),
                Step::Refresh(shadow, address, len, _) => {
                    item(2, *address, *len, 0, Arc::as_ptr(shadow) as usize)
                }
                Step::Exact(shadow, address, len, _) => {
                    item(3, *address, *len, 0, Arc::as_ptr(shadow) as usize)
                }
                &Step::HostRead(src, len, _) => item(3, src, len, 0, 0),
                Step::GpuWrite(shadow, address, len) => {
                    item(4, *address, *len, 0, Arc::as_ptr(shadow) as usize)
                }
                Step::Run(_) => item(5, 0, 0, 0, 0),
                Step::Host(_) => continue,
            });
        }
    }
    // The ranges each copy's shaders write in this submission (`GpuWrite`
    // steps), by copy, as (list, from, to): asked for each fill and each
    // refresh below, where a search of all the steps cost 1.9% of the
    // submitting thread (a run's profile, `plan_card_order`'s `any`).
    let mut gpu_writes: FastMap<usize, Vec<(usize, usize, usize)>> = FastMap::default();
    for t in items.iter().filter(|t| t.kind == 4 && t.shadow_ptr != 0) {
        gpu_writes
            .entry(t.shadow_ptr)
            .or_default()
            .push((t.list, t.from, t.to));
    }
    let shaders_write = |copy: usize, before_list: usize, from: usize, to: usize| {
        gpu_writes.get(&copy).is_some_and(|w| {
            w.iter()
                .any(|&(l, a, b)| l < before_list && a < to && from < b)
        })
    };
    // A step that may write title memory anywhere settles the submission
    // whatever is planned.
    if items.iter().any(|t| t.kind == 5) {
        return;
    }
    if fill_late() {
        let met = items
            .iter()
            .filter(|t| t.kind == 1 && any_written(t.from, t.to))
            .count();
        FILL_LATE[3].fetch_add(met as u64, Ordering::Relaxed);
    }
    let one_owner = |from: usize, to: usize| -> Option<usize> {
        let mut owners = by_copy
            .iter()
            .filter(|&&(_, a, b)| a < to && from < b)
            .map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    };
    // (Not the fed heap: the layer puts no copy of its own into it.)
    let usable = |c: &crate::shadow::Shadow, from: usize, len: usize| {
        !c.writes_stay() && c.offset_in(from as u64).is_some() && c.left(from as u64) >= len as u64
    };
    let key = |c: &Arc<crate::shadow::Shadow>| Arc::as_ptr(c) as usize;
    // Reuse `PLANNED`'s allocation (cleared at the top of `plan_card_order`).
    let mut plan: FastMap<usize, Planned> = PLANNED.with(|p| std::mem::take(&mut *p.borrow_mut()));
    // The buffers the card copies read and write: one list does them all,
    // and a buffer is not both (each stays in one state there).
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    fn take(reads: &mut Vec<usize>, writes: &mut Vec<usize>, from: &[usize], to: usize) -> bool {
        if from.iter().any(|f| writes.contains(f) || *f == to) || reads.contains(&to) {
            return false;
        }
        reads.extend(from.iter().copied());
        writes.push(to);
        true
    }
    for (n, t) in items.iter().enumerate() {
        match t.kind {
            1 if fill_late() => {
                let (src, len, dst) = (t.from, t.to - t.from, t.src);
                if !any_written(src, src + len) {
                    continue;
                }
                if let Some(owner) = one_owner(src, src + len)
                    && let Some(shadow) = crate::shadow::find(src as u64, len as u64)
                    && key(&shadow) == owner
                    && usable(&shadow, src, len)
                    && let Some(from) = shadow.offset_in(src as u64)
                    && let Some((chunk, at)) = runs[t.list].fill_chunk(dst, len)
                    // The prelude runs after the submission's lists before
                    // this one: none of them may write the bytes (the fill
                    // on the CPU takes them as they were before all lists).
                    && !shaders_write(owner, t.list, src, src + len)
                {
                    plan.insert(
                        t.at,
                        Planned::Fill(shadow, chunk, at, from, t.list, src, src + len),
                    );
                } else {
                    plan.insert(t.at, Planned::Wait(t.list, src, src + len));
                }
            }
            0 if copy_late() && card => {
                let (dst, src, len) = (t.from, t.src, t.to - t.from);
                if !any_written(src, src + len) && !any_written(dst, dst + len) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    if touches(&written, dst, dst + len) {
                        return Err("flights write its destination");
                    }
                    let source = crate::shadow::find(src as u64, len as u64)
                        .ok_or("no host copy of its source")?;
                    let dest = crate::shadow::find(dst as u64, len as u64)
                        .ok_or("no host copy of its destination")?;
                    if !usable(&source, src, len)
                        || !usable(&dest, dst, len)
                        || key(&source) == key(&dest)
                    {
                        return Err("the fed heap's copy, too short, or the same copy");
                    }
                    if by_copy
                        .iter()
                        .any(|&(o, a, b)| a < src + len && src < b && o != key(&source))
                    {
                        return Err("another copy's shaders write its source");
                    }
                    // The other steps over the destination's bytes. One before
                    // the copy that reads them reads title memory as it was
                    // before the copy, as on the CPU (title memory is not
                    // written now). A refresh after it of another copy that
                    // holds them gets them from the source on the card too
                    // (the copy on the CPU would have put them into title
                    // memory before that refresh read it); anything else
                    // after it that reads them, and anything that writes
                    // them, keeps the settle.
                    let mut extra: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                    for (m, u) in items.iter().enumerate() {
                        if m == n {
                            continue;
                        }
                        if m > n
                            && u.kind == 0
                            && u.src < dst + len
                            && dst < u.src + (u.to - u.from)
                        {
                            return Err("another title buffer copy after it reads its destination");
                        }
                        if !(u.from < dst + len && dst < u.to) {
                            continue;
                        }
                        match (u.kind, u.shadow_ptr) {
                            (2 | 4, c_ptr) if c_ptr != 0 && c_ptr == key(&dest) => {}
                            // (Not a fill the plan may take to the card: that
                            // reads a copy's buffer after the card copies.)
                            (1, _) if m < n && !(fill_late() && any_written(u.from, u.to)) => {}
                            (2 | 3, _) if m < n => {}
                            (2, c_ptr) if c_ptr != 0 => {
                                if c_ptr == key(&source) {
                                    return Err("its source's copy holds its destination's bytes");
                                }
                                if extra.iter().any(|e| key(&e.0) == c_ptr) {
                                    continue;
                                }
                                let Some(c) = clone_step_shadow(runs, u.list, u.step_idx) else {
                                    return Err(
                                        "another step of the submission touches its destination",
                                    );
                                };
                                // All the destination's bytes the copy holds.
                                let (start, n) = c.span();
                                let (a, b) = (
                                    dst.max(start as usize),
                                    (dst + len).min((start + n) as usize),
                                );
                                if a >= b || !usable(&c, a, b - a) {
                                    return Err(
                                        "another copy over its destination is the fed heap's, or too short",
                                    );
                                }
                                extra.push((c, a, b));
                            }
                            (4, _) => {
                                return Err(
                                    "another copy's shaders write its destination in this submission",
                                );
                            }
                            (0, _) => {
                                return Err("another title buffer copy writes its destination");
                            }
                            (1, _) => return Err("a fill after it reads its destination"),
                            (3, _) => {
                                return Err(
                                    "a texture, a read on the CPU or an exact refresh after it reads its destination",
                                );
                            }
                            _ => {
                                return Err(
                                    "another step of the submission touches its destination",
                                );
                            }
                        }
                    }
                    // One list does the card copies: the source is read
                    // there, each destination written, none both.
                    let tos: Vec<usize> = std::iter::once(key(&dest))
                        .chain(extra.iter().map(|e| key(&e.0)))
                        .collect();
                    if tos
                        .iter()
                        .any(|&to| to == key(&source) || reads.contains(&to))
                        || writes.contains(&key(&source))
                    {
                        return Err("its copies meet another card copy of the list");
                    }
                    for &to in &tos {
                        take(&mut reads, &mut writes, &[key(&source)], to);
                    }
                    Ok(Planned::Copy(source, dest, src, len, extra))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_copy(
                    runs[t.list],
                    dst,
                    src,
                    len,
                    &by_copy,
                    why.as_ref().err().copied(),
                );
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            2 if refresh_late() && card => {
                if t.shadow_ptr == 0 {
                    continue;
                }
                let (from, to) = (t.from, t.to);
                let mine = t.shadow_ptr;
                if !touches_other(&written, &by_copy, mine, from, to) {
                    continue;
                }
                let Some(copy) = clone_step_shadow(runs, t.list, t.step_idx) else {
                    continue;
                };
                let why: Result<Planned, &str> = (|| {
                    // Any host copy: in the card's memory (the CPU's side
                    // stays as the refresh leaves it), or one the card reads
                    // where the CPU writes it (a window in the PC's memory or
                    // mapped from the card's): either way the bytes are
                    // closed to its refreshes until this flight lands, so the
                    // CPU writes nothing there that the card copy wrote.
                    let mut pieces = Vec::new();
                    let mut sources = Vec::new();
                    for &(o, a, b) in by_copy
                        .iter()
                        .filter(|&&(o, a, b)| o != mine && a < to && from < b)
                    {
                        let (a, b) = (a.max(from), b.min(to));
                        if o == 0 {
                            return Err("a read-back writes those bytes");
                        }
                        if by_copy.iter().any(|&(p, c, d)| p != o && c < b && a < d) {
                            return Err("two copies' shaders write the same bytes");
                        }
                        let source = owners
                            .iter()
                            .find(|w| w.0 == o)
                            .map(|w| w.1.clone())
                            .ok_or("the writing flight is being landed")?;
                        if !usable(&source, a, b - a) || !usable(&copy, a, b - a) {
                            return Err("the fed heap's copy, or too short");
                        }
                        if shaders_write(mine, usize::MAX, a, b) {
                            return Err("its own shaders write those bytes in this submission");
                        }
                        sources.push(o);
                        pieces.push((source, a, b));
                    }
                    if !take(&mut reads, &mut writes, &sources, mine) {
                        return Err("its copies meet another card copy of the list");
                    }
                    Ok(Planned::Refresh(pieces))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_refresh(&copy, from, to, &by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[5].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            _ => {}
        }
    }
    PLANNED.with(|p| *p.borrow_mut() = plan);
}

#[cfg(test)]
mod planned_tests {
    use super::*;

    fn sample_steps() -> Vec<Step> {
        vec![
            Step::Copy(0x8000, 0x1000, 0x100, crate::host::StepFrom::CopyRegion),
            Step::Fill(0, 0x1000, 0x100, crate::host::StepFrom::FillTable),
            Step::HostRead(0x1000, 0x100, Box::new(|| {})),
            Step::Host(Box::new(|| {})),
        ]
    }

    #[test]
    fn planned_only_where_the_plan_says_so() {
        let steps = sample_steps();
        // Empty plan: nothing is planned, whatever the step kind.
        PLANNED.with(|p| p.borrow_mut().clear());
        for step in &steps {
            assert!(!planned(step));
        }
        // Plan the copy and the fill only (by their addresses, as
        // `plan_card_order` keys them): the others stay unplanned, and a
        // step at a different address is not planned by their entries.
        let (copy_at, fill_at) = (
            &steps[0] as *const Step as usize,
            &steps[1] as *const Step as usize,
        );
        PLANNED.with(|p| {
            let mut p = p.borrow_mut();
            p.insert(copy_at, Planned::Wait(0, 0x1000, 0x1100));
            p.insert(fill_at, Planned::Wait(1, 0x1000, 0x1100));
        });
        assert!(planned(&steps[0]));
        assert!(planned(&steps[1]));
        assert!(!planned(&steps[2]));
        assert!(!planned(&steps[3]));
        // The same kind at another address (another list's step) is not
        // planned by these entries.
        let other = sample_steps();
        assert!(!planned(&other[0]));
        PLANNED.with(|p| p.borrow_mut().clear());
        assert!(!planned(&steps[0]));
    }
}
