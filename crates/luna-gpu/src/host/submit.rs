use super::*;

/// Subresource mask of a texture for precise discard-split analysis: exact
/// bitmask for subresources `0..64`, or conservative [`Self::Whole`] when the
/// range is `WHOLE`, exceeds 64 subresources, or fails shape/bounds validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SubSet {
    Whole,
    Bits(u64),
}

impl SubSet {
    pub(super) fn from_range(shape: [u32; 3], sub: [u32; 6]) -> Self {
        if sub == crate::barriers::WHOLE {
            return Self::Whole;
        }
        let Some(total) = crate::resource::subresource_total(shape) else {
            return Self::Whole;
        };
        if total == 0 {
            return Self::Whole;
        }
        let [mips, slices, planes] = shape;
        if sub[1] == 0 {
            let idx = sub[0];
            if idx >= total || idx >= 64 {
                Self::Whole
            } else {
                Self::Bits(1u64 << idx)
            }
        } else {
            let mip_end = sub[0].saturating_add(sub[1]).min(mips);
            let slice_end = sub[2].saturating_add(sub[3]).min(slices);
            let plane_end = sub[4].saturating_add(sub[5]).min(planes);
            if sub[0] >= mip_end || sub[2] >= slice_end || sub[4] >= plane_end {
                return Self::Whole;
            }
            let plane_stride = mips.saturating_mul(slices);
            let mut bits = 0u64;
            for p in sub[4]..plane_end {
                for s in sub[2]..slice_end {
                    for m in sub[0]..mip_end {
                        let idx = m
                            .saturating_add(s.saturating_mul(mips))
                            .saturating_add(p.saturating_mul(plane_stride));
                        if idx >= total || idx >= 64 {
                            return Self::Whole;
                        }
                        bits |= 1u64 << idx;
                    }
                }
            }
            if bits == 0 {
                Self::Whole
            } else {
                Self::Bits(bits)
            }
        }
    }

    fn union(&mut self, other: Self) {
        *self = match (*self, other) {
            (Self::Whole, _) | (_, Self::Whole) => Self::Whole,
            (Self::Bits(a), Self::Bits(b)) => Self::Bits(a | b),
        };
    }

    fn overlaps(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Whole, _) | (_, Self::Whole) => true,
            (Self::Bits(a), Self::Bits(b)) => (a & b) != 0,
        }
    }
}

/// Inserts or unions `(key, set)` in a per-run scope list.
pub(super) fn push_scope_set(list: &mut Vec<(usize, SubSet)>, key: usize, set: SubSet) {
    if let Some((_, existing)) = list.iter_mut().find(|(k, _)| *k == key) {
        existing.union(set);
    } else {
        list.push((key, set));
    }
}

/// Per-run scope facts recorded during submission preparation for [`group_ends`].
struct RunScope {
    /// `lists.len()` before this run's sync/prelude/list.
    start: usize,
    /// `lists.len()` after this run.
    end: usize,
    /// True if `list.list` itself was pushed (not skipped/released).
    pushed_list: bool,
    /// True if this run ends at a bottom-of-pipe write.
    ends_at_write: bool,
    /// Conservative fallback: `list.discarded()` set without a tracked entry.
    discard_any: bool,
    /// Alias-pool heap footprints discarded to `UNDEFINED` in this run.
    discard_pools: Vec<std::sync::Arc<crate::resource::PoolSpan>>,
    /// Alias-pool heap footprints entered from `UNDEFINED` with `SYNC_NONE` in this run.
    entered_pools: Vec<std::sync::Arc<crate::resource::PoolSpan>>,
    /// Union of `(texture_key, subresources)` discarded to `UNDEFINED` in this run.
    discards: Vec<(usize, SubSet)>,
    /// Union of `(texture_key, subresources)` accessed in this run (barriers + `touched_whole`).
    accesses: Vec<(usize, SubSet)>,
}

/// A boundary inside a submission's `lists` slice.
///
/// Scope-only splits (discard / copyback-behind) start a new
/// `ExecuteCommandLists` call without signalling the queue fence (`signal: false`).
/// Bottom-of-pipe write splits (`ends_at_write`) signal the queue fence so
/// [`late_tails`] can stamp each write with the mark behind its group (`signal: true`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GroupEnd {
    pub(super) at: usize,
    pub(super) signal: bool,
}

/// Submission group boundaries and each run's signal-group index, from the
/// per-run scope facts recorded in `submit`. A pending discard to `UNDEFINED`
/// (`SyncAfter = NONE`) forces a new `ExecuteCommandLists` scope only before
/// a later run (or `copyback::behind`) that actually accesses a conflicting
/// `(texture, subresource)`, enters a pooled texture unsynchronized after a
/// pooled discard, or follows a conservative `discard_any` fallback. An
/// `ends_at_write` split (when `late`) signals the queue fence and also
/// flushes pending discards for free.
fn group_ends(
    runs: &[RunScope],
    late: bool,
    behind: Option<(usize, &[usize])>,
    final_len: usize,
) -> (Vec<GroupEnd>, Vec<usize>) {
    let mut ends: Vec<GroupEnd> = Vec::new();
    let mut groups_of = Vec::with_capacity(runs.len());
    let mut signal_group = 0usize;
    let mut pending: FastMap<usize, SubSet> = FastMap::default();
    let mut pending_any = false;
    let mut pending_pools: Vec<std::sync::Arc<crate::resource::PoolSpan>> = Vec::new();

    for run in runs {
        let pool_conflicts = !pending_pools.is_empty()
            && !run.entered_pools.is_empty()
            && run
                .entered_pools
                .iter()
                .any(|e| pending_pools.iter().any(|d| d.overlaps(e)));
        let conflicts = run.pushed_list
            && (pending_any
                || pool_conflicts
                || run
                    .accesses
                    .iter()
                    .any(|(k, s)| pending.get(k).is_some_and(|d| d.overlaps(s))));
        if conflicts
            && run.start > 0
            && run.start < final_len
            && ends.last().map(|e| e.at) != Some(run.start)
        {
            crate::queues::note_split(0);
            ends.push(GroupEnd {
                at: run.start,
                signal: false,
            });
            pending.clear();
            pending_any = false;
            pending_pools.clear();
        }
        groups_of.push(signal_group);
        if run.pushed_list {
            for &(k, s) in &run.discards {
                pending
                    .entry(k)
                    .and_modify(|existing| existing.union(s))
                    .or_insert(s);
            }
            pending_any |= run.discard_any;
            for span in &run.discard_pools {
                if !pending_pools
                    .iter()
                    .any(|s| std::sync::Arc::ptr_eq(s, span))
                {
                    pending_pools.push(std::sync::Arc::clone(span));
                }
            }
        }
        if late && run.ends_at_write && run.end > 0 && run.end < final_len {
            if ends.last().map(|e| e.at) == Some(run.end) {
                if let Some(last) = ends.last_mut()
                    && !last.signal
                {
                    last.signal = true;
                    signal_group += 1;
                }
            } else {
                crate::queues::note_split(2);
                ends.push(GroupEnd {
                    at: run.end,
                    signal: true,
                });
                signal_group += 1;
            }
            pending.clear();
            pending_any = false;
            pending_pools.clear();
        }
    }

    // The copyback-behind list brackets the textures it copies back into:
    // split before it only when it touches a texture still pending discard.
    if let Some((at, behind_tex)) = behind {
        let behind_conflicts = !behind_tex.is_empty()
            && (pending_any || behind_tex.iter().any(|k| pending.contains_key(k)));
        if behind_conflicts && at > 0 && at < final_len && ends.last().map(|e| e.at) != Some(at) {
            crate::queues::note_split(1);
            ends.push(GroupEnd { at, signal: false });
        }
    }
    (ends, groups_of)
}

/// `lists` split at `ends` (each below its length, rising).
fn at_ends<'a>(
    lists: &'a [Option<ID3D12CommandList>],
    ends: &[GroupEnd],
) -> Vec<&'a [Option<ID3D12CommandList>]> {
    let mut groups = Vec::new();
    let mut start = 0;
    for &end in ends {
        if end.at > start && end.at <= lists.len() {
            groups.push(&lists[start..end.at]);
            start = end.at;
        }
    }
    if start < lists.len() {
        groups.push(&lists[start..]);
    }
    if groups.is_empty() {
        groups.push(lists);
    }
    groups
}

/// A late submission's tails, gathered after its groups were sent: the
/// card-closed ranges each list declared, the copy-back spans its writes
/// below the pipe mark, and its bottom-of-pipe writes, each write with the
/// mark behind `list`'s group (`marks.get(group).unwrap_or(fence)`, the
/// last signal when the group has none in `marks`).
type LateWritten = (usize, crate::queue::Written, usize, u64);

fn late_tails(
    runs: &[&HostList],
    groups_of: &[usize],
    marks: &[u64],
    fence: u64,
) -> (Vec<Closed>, Vec<(usize, usize)>, Vec<LateWritten>) {
    let mut closed: Vec<Closed> = Vec::new();
    let mut backs: Vec<(usize, usize)> = Vec::new();
    let mut writes: Vec<LateWritten> = Vec::new();
    for (&list, &group) in runs.iter().zip(groups_of) {
        if list.sparse_flags.load(Ordering::Relaxed) & LIST_SPARSE_CARD_CLOSED != 0 {
            for (copy, address, len, from) in list.card_closed.lock_or_poison().iter() {
                let range = (*address, *address + *len);
                match closed.iter_mut().find(|(c, _, f)| {
                    std::sync::Arc::ptr_eq(c, copy) && std::sync::Arc::ptr_eq(f, from)
                }) {
                    Some((_, ranges, _)) => {
                        if !ranges.contains(&range) {
                            ranges.push(range);
                        }
                    }
                    None => closed.push((copy.clone(), vec![range], from.clone())),
                }
            }
        }
        // Each write counts from the signal behind its list's group.
        if list.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_BACKS_WRITES != 0 {
            let mark = marks.get(group).copied().unwrap_or(fence);
            let deferred = list.deferred();
            for &(_, at, [row, rows, pitch]) in &deferred.backs {
                if row > 0 && rows > 0 {
                    let span = rows
                        .saturating_sub(1)
                        .saturating_mul(pitch)
                        .saturating_add(row);
                    backs.push((at, at.saturating_add(span)));
                }
            }
            for &(at, what, bytes) in &deferred.writes {
                writes.push((at, what, bytes, mark));
            }
        }
    }
    (closed, backs, writes)
}

/// The run each timed window belongs to, for the diagnostics timing path:
/// `starts` are the windows' first list indices and `firsts` each run's
/// first list index (rising). A window starting at a run start maps to
/// that run; one starting at an interior group boundary (a discard or
/// copyback-behind split inside a run) maps to none: its commands are
/// already the containing run's, timed when that run's own window runs.
#[cfg(any(feature = "diagnostics", test))]
fn window_runs(starts: &[usize], firsts: &[usize]) -> Vec<Option<usize>> {
    starts
        .iter()
        .map(|&start| firsts.binary_search(&start).ok())
        .collect()
}

/// Sends `lists` by `send` (execute and signal behind them) and, only
/// on success, stores the fence value signalled behind them: the value
/// after `submitted[queue]`. The submission value is burned before
/// `send` runs, so a failed send still consumes it (fence values are
/// never reused) while `signalled[queue]` keeps its old value.
fn send_range<T>(
    submitted: &mut [u64; 2],
    queue: usize,
    signalled: &[std::sync::atomic::AtomicU64; 2],
    lists: &[T],
    send: impl FnOnce(&[T], u64) -> windows::core::Result<()>,
) -> windows::core::Result<u64> {
    let value = submitted[queue] + 1;
    submitted[queue] = value;
    send(lists, value)?;
    signalled[queue].store(value, Ordering::Release);
    Ok(value)
}

/// Executes `lists` split at `ends` plus the tail under a single caller-held
/// queue lock: scope-only boundaries (`signal == false`, discard/copyback
/// splits) call `send(group, None)` with no fence signal; signalled boundaries
/// (`signal == true`, `ends_at_write`) and the tail call `send(group, Some(v))`
/// via [`send_range`]. Returns `(marks, signalled_spans, last)` where `marks`
/// are the fence values behind the `signal == true` groups in order.
fn send_groups_in_hold<T>(
    submitted: &mut [u64; 2],
    queue: usize,
    signalled: &[std::sync::atomic::AtomicU64; 2],
    lists: &[T],
    ends: &[GroupEnd],
    mut send: impl FnMut(&[T], Option<u64>) -> windows::core::Result<()>,
) -> windows::core::Result<(Vec<u64>, Vec<(usize, usize, u64)>, u64)> {
    let mut marks = Vec::new();
    let mut trails = Vec::new();
    let mut start = 0;
    for &end in ends {
        let group = &lists[start..end.at];
        if end.signal {
            let mark = send_range(submitted, queue, signalled, group, |g, v| send(g, Some(v)))?;
            marks.push(mark);
            if end.at > start {
                trails.push((start, end.at, mark));
            }
        } else if !group.is_empty() {
            send(group, None)?;
        }
        start = end.at;
    }
    let last = send_range(submitted, queue, signalled, &lists[start..], |g, v| {
        send(g, Some(v))
    })?;
    Ok((marks, trails, last))
}

impl Host {
    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        let _ = self.submit(runs, false, false, crate::queues::GRAPHICS, [0; 2]);
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// other queue has run what is signalled on its fence up to `value` (a
    /// value signalled already): a wait on the queue, unless it was told
    /// to wait for that much before. Counted for `why` (a `WHY_` place of
    /// `crate::queues`) if a wait was put on the queue. Taken under the
    /// lock of [`Host::waited`], so that whatever any thread sends to the
    /// queue after it returns is behind the wait.
    pub(super) fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        let mut waited = self.waited.lock_or_poison();
        // SAFETY: a plain query.
        if value <= waited[queue]
            || unsafe { self.fences[crate::queues::other(queue)].GetCompletedValue() } >= value
        {
            return false;
        }
        // SAFETY: our queue and the other queue's fence, at a value whose
        // signal is on that queue.
        if let Err(e) = self.with_queue(queue, |q| unsafe {
            q.Wait(&self.fences[crate::queues::other(queue)], value)
        }) {
            fail(format_args!(
                "a host queue could not be told to wait for the other ({e})"
            ));
        }
        waited[queue] = value;
        crate::queues::waited(queue, why);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_OTHER);
        // For the card's clock: the queue stands at this wait once what
        // was sent to it so far has run, until the other reaches `value`.
        if let Some(clock) = self.card_clock() {
            let mut state = clock.state.lock_or_poison();
            let before = state.sent[queue];
            state.waits[queue].push_back((before, value));
            drop(state);
            clock.waits[queue].notify_one();
        }
        true
    }

    /// What host queue `queue`'s clock reads now, the clock its lists'
    /// timestamps are taken from, and its ticks a second.
    pub(crate) fn queue_clock(&self, queue: usize) -> Option<(u64, u64)> {
        let (mut card, mut ours) = (0, 0);
        // SAFETY: plain queries of our queue.
        unsafe {
            self.queues[queue]
                .GetClockCalibration(&mut card, &mut ours)
                .ok()?;
            Some((card, self.queues[queue].GetTimestampFrequency().ok()?))
        }
    }

    /// Records a PIX `SetMarker` onto the host command queue for `kind`.
    pub(crate) fn queue_pix_set_marker(&self, kind: u32, name: &str) {
        let queue = crate::queues::for_kind(kind);
        let _guard = self.pix_queue_events[queue].lock_or_poison();
        crate::pix::with_utf16_nul(name, |wide| {
            // SAFETY: valid host queue; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                self.queues[queue].SetMarker(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
    }

    pub(super) fn queue_begin_event_raw(host_queue: &ID3D12CommandQueue, name: &str) {
        crate::pix::with_utf16_nul(name, |wide| {
            // SAFETY: valid host queue; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                host_queue.BeginEvent(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
    }

    pub(super) fn queue_end_event_raw(host_queue: &ID3D12CommandQueue) {
        // SAFETY: valid host queue with a matching open BeginEvent on this host queue.
        unsafe { host_queue.EndEvent() };
    }

    /// Records a PIX `BeginEvent` onto the host command queue for `kind`,
    /// tracking the scope (or rejected overflow depth) under `owner` in
    /// [`crate::pix::QueueEventStack`].
    pub(crate) fn queue_pix_begin_event(
        &self,
        kind: u32,
        owner: u64,
        name: &str,
    ) -> crate::pix::BeginOutcome {
        let queue = crate::queues::for_kind(kind);
        let host_queue = &self.queues[queue];
        let mut stack = self.pix_queue_events[queue].lock_or_poison();
        stack.begin(owner, name, |n| Self::queue_begin_event_raw(host_queue, n))
    }

    /// Closes the newest open PIX `BeginEvent` owned by `owner` on the host
    /// command queue for `kind`, consuming any rejected overflow depth before
    /// unwinding tracked host scopes.
    pub(crate) fn queue_pix_end_event(&self, kind: u32, owner: u64) {
        let queue = crate::queues::for_kind(kind);
        let host_queue = &self.queues[queue];
        let mut stack = self.pix_queue_events[queue].lock_or_poison();
        stack.end(
            owner,
            |n| Self::queue_begin_event_raw(host_queue, n),
            || Self::queue_end_event_raw(host_queue),
        );
    }

    /// Clears overflow state and closes every open PIX `BeginEvent` owned by a
    /// dropped title queue `owner` on the host command queue for `kind`,
    /// keeping other queues' scopes intact.
    pub(crate) fn queue_pix_drop_owner(&self, kind: u32, owner: u64) {
        let queue = crate::queues::for_kind(kind);
        let host_queue = &self.queues[queue];
        let mut stack = self.pix_queue_events[queue].lock_or_poison();
        stack.drop_owner(
            owner,
            |n| Self::queue_begin_event_raw(host_queue, n),
            || Self::queue_end_event_raw(host_queue),
        );
    }

    /// Signals host queue `queue`'s fence behind what was sent to it: the
    /// value (`submitted` is the submission lock's).
    pub(super) fn signal(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
    ) -> windows::core::Result<u64> {
        let empty: &[Option<ID3D12CommandList>] = &[];
        send_range(submitted, queue, &self.signalled, empty, |_, value| {
            // SAFETY: our queue and its fence.
            self.with_queue(queue, |q| unsafe { q.Signal(&self.fences[queue], value) })
        })
    }

    /// Sends a submission's `lists` to host queue `queue` and signals its
    /// fence behind them: the value. Counted as sent beside the other
    /// queue's work where that queue has work the card may still run that
    /// this one was not told to wait for (diagnostics).
    pub(super) fn send_lists(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<u64> {
        // (None where every list of the submission was left out: then only
        // the signal is sent.) Execute and its Signal go out under one
        // graphics-queue hold (the lock's purpose, #5673: no pacer Present
        // between them), as `run_own` already does.
        if !lists.is_empty() {
            crate::cardzones::sending(self, queue);
        }
        // SAFETY: closed lists and our queue.
        let mut clock_val = None;
        let value = send_range(submitted, queue, &self.signalled, lists, |lists, value| {
            self.with_queue(queue, |q| unsafe {
                if !lists.is_empty() {
                    q.ExecuteCommandLists(lists);
                }
                q.Signal(&self.fences[queue], value)?;
                clock_val = self.signal_card_clock_locked(queue, q);
                Ok(())
            })
        })?;
        self.finish_card_sent(queue, clock_val);
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock_or_poison()[queue];
            // SAFETY: a plain query.
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(
                queue,
                self.signalled[other].load(Ordering::Acquire) > waited.max(done),
            );
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        crate::host::trail_sent(queue, lists.len(), value);
        Ok(value)
    }

    /// [`Host::send_lists`] in groups under a single graphics-queue lock hold:
    /// any deferred internal graphics `prefix` lists (executed ahead of
    /// `copy_wait` so texture uploads overlap PCIe copy-queue DMA), an optional
    /// `copy_wait` (`q.Wait(&self.copy_fence, copy_wait)`), then `lists` up to
    /// each of `ends` (places in `lists`, rising, each below its length), then
    /// the tail with its final fence signal. Scope-only splits (`signal ==
    /// false`, discard/copyback-behind) start a fresh `ExecuteCommandLists`
    /// scope without signalling the fence; signalled splits (`signal == true`,
    /// `ends_at_write`) signal the fence so [`late_tails`] can stamp
    /// bottom-of-pipe writes (`late_met`).
    pub(super) fn send_groups(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        prefix: &[Option<ID3D12CommandList>],
        copy_wait: Option<u64>,
        lists: &[Option<ID3D12CommandList>],
        ends: &[GroupEnd],
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        if copy_wait.is_some() {
            COPY_WAITS[1].fetch_add(1, Ordering::Relaxed);
            crate::cardzones::behind(queue, crate::cardzones::WAIT_COPY);
        }
        if !prefix.is_empty() || !lists.is_empty() || !ends.is_empty() {
            crate::cardzones::sending(self, queue);
        }
        enum HoldErr {
            CopyWait(windows::core::Error),
            Send(windows::core::Error),
        }
        let sent = self.with_queue(queue, |q| {
            if !prefix.is_empty() {
                // SAFETY: every element is a closed direct command list on GRAPHICS
                // (deferred only when `queue == GRAPHICS`).
                unsafe { q.ExecuteCommandLists(prefix) };
            }
            if let Some(copy_val) = copy_wait {
                // SAFETY: our queue and the copy queue's fence, at a value whose
                // signal is already on the copy queue (`take_copy_wait`).
                unsafe { q.Wait(&self.copy_fence, copy_val) }.map_err(HoldErr::CopyWait)?;
            }
            // SAFETY: closed lists and our queue, all under one graphics-queue
            // hold (#5673: no pacer Present between copy wait, ExecuteCommandLists,
            // and their Signal).
            let done = send_groups_in_hold(
                submitted,
                queue,
                &self.signalled,
                lists,
                ends,
                |group, mark| unsafe {
                    if !group.is_empty() {
                        q.ExecuteCommandLists(group);
                    }
                    if let Some(mark) = mark {
                        q.Signal(&self.fences[queue], mark)?;
                    }
                    Ok(())
                },
            )
            .map_err(HoldErr::Send)?;
            let clock_val = self.signal_card_clock_locked(queue, q);
            Ok((done, clock_val))
        });
        let ((marks, trails, last), clock_val) = match sent {
            Ok(done) => done,
            Err(HoldErr::CopyWait(e)) => fail(format_args!(
                "a host queue could not be told to wait for the copy queue ({e})"
            )),
            Err(HoldErr::Send(e)) => return Err(e),
        };
        self.finish_card_sent(queue, clock_val);
        for (start, end, mark) in trails {
            crate::host::trail_group(queue, start, end, mark);
        }
        for _ in &marks {
            crate::queues::marked(queue);
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock_or_poison()[queue];
            // SAFETY: a plain query.
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(
                queue,
                self.signalled[other].load(Ordering::Acquire) > waited.max(done),
            );
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        crate::host::trail_sent(queue, lists.len(), last);
        Ok((marks, last))
    }

    /// Whether host queue `of` still has work signalled above `floor` that
    /// the card has not completed, checked without taking the `waited` or line locks.
    pub(super) fn has_flights(&self, of: usize, floor: u64) -> bool {
        let latest = self.signalled[of].load(Ordering::Acquire);
        if latest <= floor {
            return false;
        }
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        latest > floor.max(done)
    }

    /// The flights of host queue `of` the card may still be running whose
    /// fence value is above `floor`, oldest first, each with what it
    /// touches (`None`: not known), given to `f` under the line's lock,
    /// with the value of `of`'s fence the other queue was told to wait for
    /// so far ([`Host::order`]). `None` if there are none.
    pub(super) fn flights<R>(
        &self,
        of: usize,
        floor: u64,
        f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R,
    ) -> Option<R> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        let waited = self.waited.lock_or_poison()[crate::queues::other(of)];
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        let floor = floor.max(done);
        if latest <= floor {
            return None;
        }
        let line = line();
        let flights: Vec<(u64, Option<&Touch>)> = line
            .line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) if flight.queue == of && flight.fence > floor => {
                    Some((flight.fence, flight.touch_ref()))
                }
                _ => None,
            })
            .collect();
        if flights.is_empty() {
            return None;
        }
        Some(f(&flights, waited))
    }

    /// Before a send of the layer's to the graphics queue (title bytes,
    /// textures, tile mappings, copies on the card): behind every compute
    /// flight in the air, as what the title's shaders read through views
    /// picked from a heap is not tracked. Counted as a send if `touches`
    /// says a flight names what it writes, else as could not tell, by the
    /// send's `kind` (a `SEND_` place of `crate::queues`). The send is
    /// marked for the compute queue's lists ([`Host::sends_signal`]).
    pub(crate) fn graphics_send(
        &self,
        kind: usize,
        touches: impl Fn(&crate::host::flights::Touch) -> bool,
    ) {
        self.sends_made.store(true, Ordering::Relaxed);
        let decided = self.flights(crate::queues::COMPUTE, 0, |flights, waited| {
            let live: Vec<_> = flights.iter().filter(|f| f.0 > waited).collect();
            let latest = live.last()?.0;
            Some((latest, live.iter().any(|(_, t)| t.is_none_or(&touches))))
        });
        if let Some(Some((latest, named))) = decided {
            let why = if named {
                crate::queues::WHY_SEND
            } else {
                crate::queues::WHY_UNTOLD
            };
            if self.order(crate::queues::GRAPHICS, latest, why) && !named {
                crate::queues::untold_send(kind);
            }
        }
    }

    /// Whether internal graphics-queue texture `prefix_lists` can safely be
    /// fused into `send_groups`'s single `graphics_queue_lock` hold (ahead of
    /// `copy_wait` and title lists) instead of taking a separate lock +
    /// card-clock signal in `flush_graphics_prefix`: true for late `GRAPHICS`
    /// submissions when async compute is idle and no readback-owned buffer
    /// uploads are in `prefix_lists` (so `prefix_lists` touches only textures,
    /// disjoint from `sparse::send` and `card_before`).
    pub(super) fn should_defer_prefix(
        late: bool,
        queue: usize,
        compute_signalled: u64,
        has_readback_owned: bool,
    ) -> bool {
        late && Self::should_defer_sends_signal(queue, compute_signalled) && !has_readback_owned
    }

    /// Whether `sends_signal` can safely defer publishing `sends_at` to
    /// `send_groups`'s tail signal: true only on `GRAPHICS` when the compute
    /// queue has never been signalled (so no concurrent compute work exists
    /// that would need to overlap the upcoming graphics submission).
    pub(super) fn should_defer_sends_signal(queue: usize, compute_signalled: u64) -> bool {
        queue == crate::queues::GRAPHICS && compute_signalled == 0
    }

    /// After a submission's sends to the graphics queue (if it made any):
    /// the graphics queue's fence is signalled behind them, and the value is
    /// what every compute queue submission from here on goes behind
    /// ([`Host::compute_lists`]), whatever ran on the graphics queue after
    /// it. When `queue == GRAPHICS` and async compute has never run
    /// (`signalled[COMPUTE] == 0`), returns `true` so the caller publishes
    /// `sends_at` from `send_groups`'s tail signal instead of burning a
    /// separate `graphics_queue_lock` + `q.Signal` every submission.
    pub(super) fn sends_signal(&self, submitted: &mut [u64; 2], queue: usize, late: bool) -> bool {
        if !self.sends_made.swap(false, Ordering::Relaxed) || !late {
            return false;
        }
        if Self::should_defer_sends_signal(
            queue,
            self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
        ) {
            return true;
        }
        match self.signal(submitted, crate::queues::GRAPHICS) {
            Ok(value) => self.sends_at.store(value, Ordering::Release),
            Err(e) => fail(format_args!(
                "the sends to the graphics queue could not be followed by a signal ({e})"
            )),
        }
        false
    }

    /// Tile mappings of reserved buffers (`crate::sparse`) go to the
    /// graphics queue ahead of the submission's lists: `send` puts them on
    /// the queue it is given. Unmaps and new geometry mappings go behind
    /// prior copy-queue work ([`Host::behind_copies`]): a copy to a different
    /// tile of the same reserved buffer still conflicts with the mapping update.
    /// Unmaps also go behind compute flights ([`Host::graphics_send`]).
    /// Every send is marked, so that every compute submission
    /// from here on goes behind it ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(
        &self,
        update: crate::sparse::TileUpdate,
        send: impl FnOnce(&ID3D12CommandQueue),
    ) {
        use crate::sparse::TileUpdate;
        if matches!(update, TileUpdate::Unmap | TileUpdate::MapGeometry) {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        if matches!(update, TileUpdate::Unmap) {
            self.graphics_send(crate::queues::SEND_TILES, |_| false);
        } else {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        crate::submitzones::host(|| self.with_queue(crate::queues::GRAPHICS, send));
    }

    /// A send mapped or unmapped chunks of the pieces' buffers on the graphics queue
    /// (`crate::sparse::send`, under the submission lock): a fence of
    /// their own is signalled behind them there, for the copy queue
    /// ([`Host::copies_behind_tiles`]). The queues' own fences are left to
    /// the submissions.
    pub(crate) fn geometry_tiles_sent(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed) + 1;
        // SAFETY: our queue and a fence of ours.
        if let Err(e) = self.with_queue(crate::queues::GRAPHICS, |q| unsafe {
            q.Signal(&self.tiles_fence, value)
        }) {
            fail(format_args!(
                "the tile mappings' fence could not be signalled on the graphics queue ({e})"
            ));
        }
        self.tiles_sent.store(value, Ordering::Relaxed);
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has applied every mapping and unmapping of the pieces' buffers
    /// sent to it so far: a wait on the copy queue for the mappings' fence,
    /// unless it waits for that much already or the fence has reached it.
    /// Under the submission lock, as the sends are. No queue waits for
    /// what is sent after its own wait: the fence's signal is on the
    /// graphics queue before this wait is on the copy queue, and a host
    /// queue's wait for the copy queue ([`Host::behind_copies`]) is for a
    /// signal the copy queue got before or gets behind this.
    pub(super) fn copies_behind_tiles(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value <= self.tiles_waited.load(Ordering::Relaxed) {
            return;
        }
        self.tiles_waited.store(value, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and a fence of ours, at a value whose signal is
        // on the graphics queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, value) } {
            fail(format_args!(
                "the copy queue could not be told to wait for the tile mappings ({e})"
            ));
        }
        crate::pieces::copies_waited();
    }

    /// The title's waits put a submission to host queue `queue` behind the
    /// flights `after` names (per host queue, [`Host::execute_late`]): the
    /// other queue's fence value its work is behind by the title's waits,
    /// this one's or an earlier one's on the same queue. What is above it
    /// on the other queue the title left unordered against this submission.
    pub(super) fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let other = after[crate::queues::other(queue)];
        self.ordered[queue]
            .fetch_max(other, Ordering::AcqRel)
            .max(other)
    }

    /// Before a graphics queue submission's lists (what they touch `g`) go
    /// to the card: behind each compute flight in the air they share
    /// something with ([`meet`]), behind every compute flight if the
    /// layer takes a texture a flight may read through a view picked from
    /// a heap to a copy layout ([`untold`]), and behind a compute flight
    /// whose copy back takes a texture to a copy layout that the lists may
    /// reach so ([`bracketed`]). `floor` is the compute queue's fence value
    /// the title's waits put them behind ([`Host::title_ordered`]).
    pub(super) fn graphics_lists(&self, g: &Touch, floor: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let Some((shared, untold)) = self.flights(COMPUTE, floor, |flights, waited| {
            across(GRAPHICS, g, flights, waited, floor)
        }) else {
            return;
        };
        self.order(GRAPHICS, shared, crate::queues::WHY_SHARED);
        if let Some((latest, found)) = untold {
            let waited = self.order(GRAPHICS, latest, crate::queues::WHY_UNTOLD);
            crate::queues::untold_textures(GRAPHICS, found, waited);
        }
    }

    /// Before a compute queue submission's lists (what they touch `c`) go
    /// to the card: behind what they need of the graphics queue, and no
    /// more. One wait, for the furthest of
    /// - `title`, the graphics queue's fence value behind the list that
    ///   ends at the bottom-of-pipe write that met the title's value waits
    ///   before them (the flight's own if the write did not end its list);
    /// - with `setup` (a title list with a wait for earlier work), all sent
    ///   to the graphics queue so far;
    /// - the layer's last sends ([`Host::sends_signal`]): its own, or an
    ///   earlier submission's;
    /// - each graphics flight in the air they share something with
    ///   ([`meet`]), every one if the layer takes a texture a flight may
    ///   read through a view picked from a heap to a copy layout
    ///   ([`untold`]), and one whose copy back takes a texture to a copy
    ///   layout that the lists may reach so ([`bracketed`]);
    ///
    /// counted for the reason that asked the furthest (the title's first on
    /// a tie, then a setup list's, the sends', what both touch). `floor` is
    /// the graphics queue's fence value the title's waits put them behind
    /// ([`Host::title_ordered`]). With `c` `None` (the caller saw no
    /// graphics flights above `floor` with [`Host::has_flights`], so no
    /// [`Touch`] was built) the flights are not consulted: the need ladder
    /// above is the same, `found` stays `[0; 2]`, and the single
    /// [`Host::order`] call is the same.
    pub(super) fn compute_lists(&self, c: Option<&Touch>, title: u64, floor: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(
                self.signalled[GRAPHICS].load(Ordering::Acquire),
                crate::queues::WHY_SETUP,
            );
        }
        raise(
            self.sends_at.load(Ordering::Acquire),
            crate::queues::WHY_SEND,
        );
        let mut found = [0; 2];
        if let Some(c) = c
            && let Some((shared, untold)) = self.flights(GRAPHICS, floor, |flights, waited| {
                across(COMPUTE, c, flights, waited, floor)
            })
        {
            raise(shared, crate::queues::WHY_SHARED);
            if let Some((latest, textures)) = untold {
                raise(latest, crate::queues::WHY_UNTOLD);
                found = textures;
            }
        }
        let (value, why) = need;
        let waited = self.order(COMPUTE, value, why) && why == crate::queues::WHY_UNTOLD;
        if found != [0; 2] {
            crate::queues::untold_textures(COMPUTE, found, waited);
        }
    }

    /// A compute queue submission's lists go behind the relay's last fetch
    /// of card copies' pieces on the graphics queue ([`RELAY_FETCH`]), if
    /// the card has not run it: a wait on the relay's own fence. Called
    /// with [`QUEUE_ORDER`] held up to the lists' `ExecuteCommandLists`, so
    /// that a fetch is either behind them (it waits for every compute flight
    /// sent before it) or ahead of them. (Not in the card's clock's waits:
    /// the compute queue counts as running while it stands there.)
    pub(super) fn behind_fetch(&self) {
        let mark = {
            let mut mark = RELAY_FETCH.lock_or_poison();
            match mark.as_mut() {
                Some(m) if m.told < m.value => {
                    m.told = m.value;
                    Some((m.fence.clone(), m.value))
                }
                _ => None,
            }
        };
        let Some((fence, value)) = mark else { return };
        // SAFETY: a plain query.
        if unsafe { fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the relay's fence, at a value whose signal
        // is on the graphics queue.
        if let Err(e) = unsafe { self.queues[crate::queues::COMPUTE].Wait(&fence, value) } {
            fail(format_args!(
                "the compute queue could not be told to wait for the relay's fetch ({e})"
            ));
        }
        crate::queues::waited(crate::queues::COMPUTE, crate::queues::WHY_FETCH);
        crate::cardzones::behind(crate::queues::COMPUTE, crate::cardzones::WAIT_FETCH);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` on host queue `queue`
    /// (`crate::queues`), behind the flights whose fence values `after`
    /// names per host queue (the title's value waits before them met by
    /// those flights' bottom-of-pipe writes), and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        after: [u64; 2],
    ) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        // The profiler's zones of what is done here around the submission.
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Join);
        late_threads();
        let n_lists = order.len();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, true, false, queue, after)
        };
        let Some((submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let most = {
            let mut line = line();
            let Line {
                line: items,
                written,
                by_copy,
                lists: flying,
                ..
            } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
            *flying += order.len();
            items.push(Late::Run(Flight {
                number: sent.number,
                queue: sent.queue,
                fence: sent.fence,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                closed: sent.closed,
                backs: sent.backs,
                touch: sent.touch,
                layers: sent.layers,
                sent_at: sent.sent_at,
            }));
            items.extend(
                sent.writes
                    .into_iter()
                    .map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)),
            );
            *flying >= LATE_MOST
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        crate::submitzones::to(crate::submitzones::Place::Most);
        if most {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < LATE_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        // (The lists of landed flights are reset by the lander, which each
        // landing wakes: not here, on the thread the frame waits for, nor
        // on the relay, whose landings every settle waits for.)
        drop(submitted);
        if queue == crate::queues::GRAPHICS {
            crate::dlssfg::graphics_submitted(self, n_lists);
        }
    }

    /// Runs `f` with host command queue `queue`, holding
    /// `graphics_queue_lock` when `queue == crate::queues::GRAPHICS` so
    /// concurrent frame-generation `Present` / `run_own` calls on the pacer
    /// thread cannot race against graphics queue submissions or signals
    /// inside the display driver (#5673: `nvwgf2umx` crashes #4785/#2568).
    /// A leaf lock: never held across CPU preparation, and nothing inside
    /// `f` takes another lock.
    #[inline]
    pub(super) fn with_queue<R>(
        &self,
        queue: usize,
        f: impl FnOnce(&ID3D12CommandQueue) -> R,
    ) -> R {
        with_graphics_lock_for(&self.graphics_queue_lock, queue, || f(&self.queues[queue]))
    }

    /// Presents `swap_chain` while holding `graphics_queue_lock` so the
    /// frame-generation pacer thread cannot race `IDXGISwapChain::Present`
    /// against concurrent `ExecuteCommandLists`/`Signal` on
    /// `queues[GRAPHICS]`.
    pub(crate) fn present_swap_chain(
        &self,
        swap_chain: &IDXGISwapChain3,
    ) -> windows::core::HRESULT {
        with_graphics_lock_for(&self.graphics_queue_lock, crate::queues::GRAPHICS, || {
            // SAFETY: a valid swap chain created on `self.queues[GRAPHICS]`.
            unsafe { swap_chain.Present(0, present_flags()) }
        })
    }

    /// Signals a fresh fence value on `queues[GRAPHICS]` and waits up to 2 s
    /// for completion (bounded so a removed device never deadlocks). Used
    /// after `slfg::resizing()` turns DLSS-G OFF before `ResizeBuffers` so any
    /// in-flight Streamline work referencing old back buffers finishes first.
    pub(super) fn drain_graphics_queue(&self) {
        let value = {
            let mut submitted = self.submitted.lock_or_poison();
            match self.signal(&mut submitted, crate::queues::GRAPHICS) {
                Ok(v) => v,
                Err(_) => return,
            }
        };
        let fence = &self.fences[crate::queues::GRAPHICS];
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        // SAFETY: plain query on our graphics fence for a value we just signalled.
        while unsafe { fence.GetCompletedValue() } < value && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    /// Runs `list` (a frame-generation composite/copy list from `crate::dlssfg`)
    /// on the graphics queue, signals `fence` with `value`, signals the card
    /// clock, and calls `swap_chain.Present(0, present_flags())` under ONE
    /// single `graphics_queue_lock` hold. Eliminates the second lock acquisition
    /// per FG frame (3 fewer lock acquires/frame at 4x FG) and guarantees title
    /// draw submissions cannot wedge between the FG backbuffer copy and its
    /// `Present`.
    pub(crate) fn run_own_and_present(
        &self,
        list: &ID3D12GraphicsCommandList,
        fence: &ID3D12Fence,
        value: u64,
        swap_chain: &IDXGISwapChain3,
        time_pacer_present: bool,
    ) -> windows::core::Result<windows::core::HRESULT> {
        let cmd: ID3D12CommandList = list.cast()?;
        // SAFETY: a closed list, our graphics queue, the caller's fence, and a
        // swap chain created on `self.queues[GRAPHICS]`. `present_part` is
        // lock-free (`AtomicU64`), keeping `graphics_queue_lock` a leaf lock.
        let (hr, clock_val) = self.with_queue(crate::queues::GRAPHICS, |queue| unsafe {
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(fence, value)?;
            let clock_val = self.signal_card_clock_locked(crate::queues::GRAPHICS, queue);
            let _timed = time_pacer_present.then(|| {
                crate::framewaits::present_part(crate::framewaits::PresentPart::PacerPresent)
            });
            let hr = swap_chain.Present(0, present_flags());
            Ok::<_, windows::core::Error>((hr, clock_val))
        })?;
        self.finish_card_sent(crate::queues::GRAPHICS, clock_val);
        Ok(hr)
    }

    /// Runs `list`, a closed list of frame generation's
    /// (`crate::dlssfg`), on the graphics queue, behind everything sent to
    /// it so far, and signals `fence` with `value` behind it. The list
    /// reads the texture the title presents and textures of the caller's
    /// own, and writes those and the swap chain's buffer: nothing a flight
    /// lands, so it is no flight and nothing settles for it.
    pub(crate) fn run_own(
        &self,
        list: &ID3D12GraphicsCommandList,
        fence: &ID3D12Fence,
        value: u64,
    ) -> windows::core::Result<()> {
        // SAFETY: a closed list, our queue and the caller's fence.
        let clock_val = self.with_queue(crate::queues::GRAPHICS, |queue| unsafe {
            queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            queue.Signal(fence, value)?;
            Ok::<_, windows::core::Error>(
                self.signal_card_clock_locked(crate::queues::GRAPHICS, queue),
            )
        })?;
        self.finish_card_sent(crate::queues::GRAPHICS, clock_val);
        Ok(())
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late`]): not waited for, settled with the
    /// others. `textures` are the title textures the copy or plane draws
    /// read (and bracket if needed), so any active compute flight touching
    /// them finishes before the present copy runs. The caller keeps the
    /// list and does not reset it before the submission whose number comes
    /// back has finished ([`FINISHED`]).
    pub(super) fn execute_own(
        &self,
        list: &HostList,
        textures: impl IntoIterator<Item = usize>,
    ) -> u64 {
        late_threads();
        self.sweep(true);
        let active = enter_submit_guard();
        let mut submitted = self.submitted.lock_or_poison();
        let was_working = working(true);
        submitting(1, 1);
        let number = active.advance_started();
        crate::queues::submitted(crate::queues::GRAPHICS);
        crate::textures::send::object_send(self, number, None);
        let from = submitted[crate::queues::GRAPHICS];
        let mut touch = Touch {
            from,
            ..Touch::default()
        };
        if self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire) > 0 {
            for key in textures {
                touch.textures.insert(
                    key,
                    TexUse {
                        write: false,
                        bracket: true,
                    },
                );
            }
            self.graphics_lists(&touch, 0);
        }
        let fence = crate::submitzones::host(|| {
            self.send_lists(
                &mut submitted,
                crate::queues::GRAPHICS,
                &[Some(list.list_base.clone())],
            )
        });
        let fence = match fence {
            Ok(fence) => fence,
            Err(e) => fail(format_args!(
                "the present's copy could not be sent and followed by a signal ({e})"
            )),
        };
        let layers = crate::cardzones::layers_sent(1, crate::queues::GRAPHICS);
        let sent_at = crate::cardzones::sent_at();
        submitting(0, 0);
        working(was_working);
        {
            let mut line = line();
            line.lists += 1;
            line.line.push(Late::Run(Flight {
                number,
                queue: crate::queues::GRAPHICS,
                fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: None,
                back: Vec::new(),
                closed: Vec::new(),
                backs: Vec::new(),
                touch: Some(FlightTouch::Ready(Box::new(touch))),
                layers,
                sent_at,
            }));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Runs [`sweep`] outside `self.submitted.lock()` before a submission starts:
    /// immediately when no flights are in the air, or after [`SWEEP_SETTLE_MS`]
    /// while flights stay in the air.
    pub(super) fn sweep(&self, late: bool) {
        tick();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        // When flights stay in the air beyond `SWEEP_SETTLE_MS`, run sweep
        // without draining the GPU pipeline: stage::sweep and shadow::let_go_idle
        // guard in-flight resources via IDLE_FRAMES, refcounts, and deferred
        // retirement (`retire_release`).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static SWEEPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let now = now_ms();
        if should_sweep_before_submit(behind, now, SWEPT.load(Ordering::Relaxed))
            && let Some(_guard) = try_enter_sweep(&SWEEPING)
        {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
    }

    /// Waits until the thread that lands flights ([`relay_worker`]) has
    /// landed everything in the air ([`late`]) and nothing is being landed.
    /// Every point that settled the flights comes here, so each still sees
    /// title memory, fences and bottom-of-pipe values as after a settle.
    /// The caller holds the submission lock (the landing thread never
    /// takes it); `why` one of the `WHY_` places. Nothing happens if
    /// nothing flies.
    pub(super) fn settle(&self, why: usize) {
        if !late() {
            return;
        }
        let _zone = luna_tracy::zone!("settle: every flight landed", "why {why}");
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
        relay_wait(why, |line| line.line.is_empty() && !line.settling);
    }

    /// What [`Host::submit`]'s lists touch, kept with their flight: built
    /// now ([`FlightTouch::Ready`]) and put behind the other queue's
    /// flights they share with, or deferred ([`FlightTouch::Pending`], the
    /// `noted` going with it) where no such flight is in the air. Branch
    /// order as in `submit`: an `own` submission always builds it; a
    /// graphics submission builds and orders it only behind compute
    /// flights in the air (with none, nothing is called); a compute one
    /// likewise behind graphics flights, else orders with no touch at all
    /// ([`Host::compute_lists`] with `None`). `from` is `queue`'s fence
    /// value signalled last before the lists, `after_graphics` the
    /// graphics queue's fence value behind the lists
    /// (`after[crate::queues::GRAPHICS]`), `floor` from
    /// [`Host::title_ordered`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn flight_touch(
        &self,
        runs: &[&HostList],
        card: Option<&CardPlan>,
        noted: PreludeNotes,
        from: u64,
        queue: usize,
        own: bool,
        floor: u64,
        after_graphics: u64,
        setup: bool,
    ) -> FlightTouch {
        if own {
            let t = Box::new(Touch::of(runs, card, &noted, from));
            if queue == crate::queues::GRAPHICS {
                self.graphics_lists(&t, floor);
            } else {
                self.compute_lists(Some(&t), after_graphics, floor, setup);
            }
            FlightTouch::Ready(t)
        } else if queue == crate::queues::GRAPHICS {
            if self.has_flights(crate::queues::COMPUTE, floor) {
                let t = Box::new(Touch::of(runs, card, &noted, from));
                self.graphics_lists(&t, floor);
                FlightTouch::Ready(t)
            } else {
                FlightTouch::Pending {
                    noted,
                    from,
                    built: std::sync::OnceLock::new(),
                }
            }
        } else if self.has_flights(crate::queues::GRAPHICS, floor) {
            let t = Box::new(Touch::of(runs, card, &noted, from));
            self.compute_lists(Some(&t), after_graphics, floor, setup);
            FlightTouch::Ready(t)
        } else {
            self.compute_lists(None, after_graphics, floor, setup);
            FlightTouch::Pending {
                noted,
                from,
                built: std::sync::OnceLock::new(),
            }
        }
    }

    /// One write-watch asking for everything `submit` refreshes
    /// (`crate::watch::ask_once`): per copy, the span of its refreshed
    /// ranges, and the sources of steps done on the card. Called at the
    /// same point of `submit`, under the submission lock (`_submitted` is
    /// that lock's array, held by the caller throughout): the
    /// `ASK_SCRATCH` borrow spans the whole body, settles included, as it
    /// did inline. Returns the opened window and the time its settles
    /// took, for `submit`'s `settled`.
    pub(super) fn ask_dirty_window(
        &self,
        runs: &[&HostList],
        late: bool,
        behind: bool,
        _submitted: &mut [u64; 2],
    ) -> (crate::upload::DirtyWindow, std::time::Duration) {
        crate::submitzones::to(crate::submitzones::Place::AskOnce);
        crate::vmcalls::set(crate::vmcalls::Phase::AskOnce);
        // One write-watch asking for everything the submission refreshes
        // (`crate::watch::ask_once`): per copy, the span of its refreshed
        // ranges.
        let mut dirty_window = crate::upload::DirtyWindow::inactive();
        let mut settled = std::time::Duration::ZERO;
        thread_local! {
            static ASK_SCRATCH: std::cell::RefCell<(FastMap<usize, (usize, usize)>, Vec<(usize, usize)>)> =
                std::cell::RefCell::new((FastMap::default(), Vec::new()));
        }
        ASK_SCRATCH.with(|cell| {
            let (spans, ranges) = &mut *cell.borrow_mut();
            spans.reuse();
            ranges.reuse();
            for list in runs {
                for step in &list.deferred().copies {
                    if let Step::Refresh(shadow, address, len, _) = step
                        && !shadow.unwatched()
                    {
                        let span = spans
                            .entry(std::sync::Arc::as_ptr(shadow) as usize)
                            .or_insert((*address, *address + *len));
                        *span = (span.0.min(*address), span.1.max(*address + *len));
                    }
                }
            }
            // The sources of steps done on the card ([`copy_late`],
            // [`refresh_late`]): whether the title wrote them under the
            // flights' writes is told by this asking.
            let mut add_span =
                |shadow: &std::sync::Arc<crate::shadow::Shadow>, a: usize, b: usize| {
                    if shadow.unwatched() {
                        return;
                    }
                    let span = spans
                        .entry(std::sync::Arc::as_ptr(shadow) as usize)
                        .or_insert((a, b));
                    *span = (span.0.min(a), span.1.max(b));
                };
            PLANNED.with(|p| {
                for planned in p.borrow().values() {
                    match planned {
                        Planned::Copy(source, _, src, len, _) => {
                            add_span(source, *src, *src + *len)
                        }
                        Planned::Refresh(pieces) => {
                            for (w, a, b) in pieces {
                                add_span(w, *a, *b);
                            }
                        }
                        Planned::Fill(shadow, _, _, _, _, from, to) => add_span(shadow, *from, *to),
                        Planned::Wait(..) => {}
                    }
                }
            });
            ranges.extend(spans.values().copied());
            dirty_window.open(ranges);
            // Steps planned for the card whose source the title wrote under
            // the flights' writes: off the plan, and if that blocks the
            // submission now, the wait it would have had before its steps
            // (only for the flights that write what it reads), and the
            // asking again (the landing wrote title memory).
            if late && recheck_plan() && late_blocked(runs) == Some(WHY_READ) {
                let settling = std::time::Instant::now();
                {
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                    relay_wait(WHY_READ, |line| {
                        blocked_by(&line.written, &line.by_copy, runs, false).is_none()
                    });
                }
                let waited = settling.elapsed();
                CARD_ORDER[7].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                settled += waited;
                dirty_window.open(ranges);
            }
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if behind && stale_under_flights(runs) {
                let settling = std::time::Instant::now();
                self.settle(WHY_STALE);
                settled += settling.elapsed();
                dirty_window.open(ranges);
            }
        });
        (dirty_window, settled)
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent to host
    /// queue `queue` (the graphics queue without `late`), behind the flights
    /// `after` names, and what is to be done once they have run comes back
    /// with the submission lock still held.
    pub(super) fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        late: bool,
        own: bool,
        queue: usize,
        after: [u64; 2],
    ) -> Option<(std::sync::MutexGuard<'a, [u64; 2]>, Sent)> {
        let queue = if late { queue } else { crate::queues::GRAPHICS };
        // Diagnostics, with the fed heap's check: the lists' host queue,
        // for its lines (`crate::heapfeed::Reads::check`).
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Submitting::to(queue);
        // The profiler's zones of the stages from here to the return.
        let _zones = crate::submitzones::submission();
        // Heap-pass gate, once per batch and before every submit lock: a
        // list that recorded the strides root while this frame's pass was
        // still mirroring stamped itself; the pass must finish before
        // any of them executes, and execution is still ahead of us.
        let heap_stamp = runs.iter().map(|list| list.heap_stamp()).max().unwrap_or(0);
        crate::draw::wait_heap_stamp(heap_stamp);
        crate::submitzones::to(crate::submitzones::Place::Sweep);
        self.sweep(late);
        crate::submitzones::to(crate::submitzones::Place::Lock);
        let active = enter_submit_guard();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // Diagnostics: the phases of the submission (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Begin);
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock_or_poison();
        #[cfg(feature = "diagnostics")]
        let locked = std::time::Instant::now();
        crate::submitzones::to(crate::submitzones::Place::Plan);
        let was_working = working(true);
        submitting(1, runs.len());
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        if late {
            plan_card_order(runs);
        } else {
            PLANNED.with(|p| p.borrow_mut().clear());
        }
        crate::submitzones::to(crate::submitzones::Place::Blocked);
        if !late {
            self.settle(WHY_SYNC);
        } else if let Some(why) = late_blocked(runs) {
            if why == WHY_READ {
                #[cfg(feature = "diagnostics")]
                let read_settle = ReadSettle::begin(runs);
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, &line.by_copy, runs, false).is_none()
                });
                #[cfg(feature = "diagnostics")]
                read_settle.end();
            } else {
                self.settle(why);
            }
        }
        crate::submitzones::to(crate::submitzones::Place::Begin);
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        // The title's freed view slots whose lists have finished go back to its pool.
        crate::slotfree::send();
        let this_submission = active.advance_started();
        // The graphics queue's work of this submission (its sends, and its
        // lists if they run there) goes behind a compute flight the title's
        // value waits before it wait for. Otherwise it waits for compute
        // flights only where a send or the lists touch what they touch
        // ([`Host::graphics_send`], [`Host::graphics_lists`]). Compute
        // lists go behind the graphics queue's work they need, and no more
        // ([`Host::compute_lists`]).
        if queue == crate::queues::GRAPHICS {
            self.order(
                crate::queues::GRAPHICS,
                after[crate::queues::COMPUTE],
                crate::queues::WHY_TITLE,
            );
        }
        let floor = self.title_ordered(queue, after);
        crate::queues::submitted(queue);
        // A title list with a wait for earlier work (its setup lists): the
        // submission goes behind everything submitted before it on both
        // host queues (on the compute queue at [`Host::compute_lists`]); on
        // its own queue the wait is the list's, recorded anew where the
        // list was submitted before with no reset ([`Host::sync_list`]).
        let setup = runs.iter().any(|r| r.repeat().syncs);
        for r in runs {
            let repeat = r.repeat();
            if repeat.again {
                crate::queues::repeated(queue, repeat.syncs, repeat.worked);
            }
        }
        if setup && queue == crate::queues::GRAPHICS {
            self.order(
                crate::queues::GRAPHICS,
                submitted[crate::queues::COMPUTE],
                crate::queues::WHY_SETUP,
            );
        }
        // Reuse the submitting thread's per-submission scratch containers
        // across submissions; Drop clears all COM/Arc refs on every exit path.
        #[derive(Default)]
        struct SubmitScratch {
            prefix_lists: Vec<Option<ID3D12CommandList>>,
            lists: Vec<Option<ID3D12CommandList>>,
            firsts: Vec<usize>,
            discarded_keys: FastSet<usize>,
            run_scopes: Vec<RunScope>,
            behind_textures: Vec<usize>,
        }
        thread_local! {
            static SUBMIT_SCRATCH: std::cell::RefCell<SubmitScratch> =
                std::cell::RefCell::new(SubmitScratch::default());
        }
        struct SubmitScratchGuard(SubmitScratch);
        impl Drop for SubmitScratchGuard {
            fn drop(&mut self) {
                self.0.prefix_lists.clear();
                self.0.lists.clear();
                self.0.firsts.clear();
                self.0.discarded_keys.clear();
                self.0.run_scopes.clear();
                self.0.behind_textures.clear();
                SUBMIT_SCRATCH.with(|s| *s.borrow_mut() = std::mem::take(&mut self.0));
            }
        }
        let mut scratch =
            SubmitScratchGuard(SUBMIT_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut())));
        let SubmitScratch {
            prefix_lists,
            lists,
            firsts,
            discarded_keys,
            run_scopes,
            behind_textures,
        } = &mut scratch.0;
        // Uploads into title texture objects at the title's events
        // (`crate::texevents`, the video planes): on the queue ahead of
        // every list of this submission.
        crate::textures::send::object_send(self, this_submission, Some(prefix_lists));
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let (lock, before) = (
            (locked - called).as_micros() as u64,
            (started - locked).as_micros() as u64,
        );
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        lists.reserve(2 * runs.len());
        firsts.reserve(runs.len());
        // Reuse the submitting thread's `Batch` capacity across submissions.
        thread_local! {
            static BATCH_POOL: std::cell::RefCell<Batch> = std::cell::RefCell::new(Batch::default());
        }
        let mut batch = BATCH_POOL.with(|b| std::mem::take(&mut *b.borrow_mut()));
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (one run showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        let (dirty_window, ask_settled) = self.ask_dirty_window(runs, late, behind, &mut submitted);
        settled += ask_settled;
        crate::vmcalls::set(crate::vmcalls::Phase::Refresh);
        let mut noted = PreludeNotes::default();
        // Per run: precise discard/access scope facts for `group_ends`.
        // Fast path: when no run in the batch discarded a texture, skip all
        // discard/access collection (zero locks, zero allocations).
        let any_discarded = runs.iter().any(|l| l.discarded());
        let mut seen_discard_pool = false;
        run_scopes.reserve(runs.len());
        let mut behind_at: Option<usize> = None;
        let any_waits =
            PLANNED.with(|p| p.borrow().values().any(|v| matches!(v, Planned::Wait(..))));
        // The planned waits grouped by list, only allocated when waits exist
        // (99%+ of submissions have none, avoiding ~230 empty Vec headers/frame).
        let mut waits_by_list: Vec<Vec<(usize, usize)>> = Vec::new();
        if any_waits {
            waits_by_list.resize_with(runs.len(), Vec::new);
            PLANNED.with(|p| {
                for v in p.borrow().values() {
                    if let &Planned::Wait(l, a, b) = v
                        && l < waits_by_list.len()
                    {
                        waits_by_list[l].push((a, b));
                    }
                }
            });
        }
        for (i, list) in runs.iter().enumerate() {
            crate::submitzones::to(crate::submitzones::Place::Steps);
            // Fills of this list to be done on the CPU once the flights
            // that write their bytes have landed ([`fill_late`]): waited
            // for here, with no list's steps under way.
            if any_waits {
                let waits = &waits_by_list[i];
                if !waits.is_empty() {
                    let met =
                        |line: &Line| waits.iter().any(|&(a, b)| touches(&line.written, a, b));
                    if met(&line()) {
                        let waiting = std::time::Instant::now();
                        {
                            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                            relay_wait(WHY_READ, |line| !met(line));
                        }
                        let waited = waiting.elapsed();
                        FILL_LATE[1].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                        settled += waited;
                    }
                }
            }
            let had_deferred = list.run_deferred(&mut batch);
            crate::submitzones::to(crate::submitzones::Place::Preludes);
            let run_start = lists.len();
            firsts.push(run_start);
            let repeat = list.repeat();
            if repeat.again
                && repeat.syncs
                && let Some(sync) = self.sync_list(this_submission)
            {
                lists.push(Some(sync));
            }
            if let Some(prelude) = list.prelude(&mut noted) {
                lists.push(Some(prelude));
            }
            crate::cardzones::layers_before(i, queue);
            // A list given back with nothing recorded since (that of a
            // title list submitted again with no reset) is not run: its
            // allocator may have been reset since.
            let mut pushed_list = false;
            let mut discard_any = false;
            let mut discard_pools = Vec::new();
            let mut discards = Vec::new();
            let mut accesses = Vec::new();
            if list.released() {
                crate::allocators::skipped();
            } else if !crate::pix::capturing()
                && !own
                && list.is_title()
                && !had_deferred
                && list.skippable_after_steps()
            {
                // Only skip empty title-owned command lists (never internal layer
                // lists such as present(), rt, capture, or passrec, which record
                // directly onto the host list without touching `deferred`). Kept
                // in `runs` for normal allocator reset.
                #[cfg(feature = "diagnostics")]
                crate::allocators::skipped_untouched();
                crate::cardzones::discard(list);
                crate::hudless::submitted(list.take_hudless());
            } else {
                // Its title barriers run, in this order: the layouts they
                // leave are the textures' from here.
                if any_discarded {
                    discard_any = list.layouts_submitted_with_scope(
                        discarded_keys,
                        &mut discards,
                        &mut discard_pools,
                        &mut accesses,
                    );
                } else {
                    list.layouts_submitted();
                }
                lists.push(Some(list.list_base.clone()));
                pushed_list = true;
                // Frame generation's colour without the interface: a copy this list recorded
                // before the title's interface composite is the frame's (`crate::hudless`).
                crate::hudless::submitted(list.take_hudless());
            }
            let entered_pools = if pushed_list && seen_discard_pool {
                list.entered_pooled_spans()
            } else {
                Vec::new()
            };
            if pushed_list {
                for &(k, _) in &discards {
                    discarded_keys.insert(k);
                }
                if !discard_pools.is_empty() {
                    seen_discard_pool = true;
                }
            }
            run_scopes.push(RunScope {
                start: run_start,
                end: lists.len(),
                pushed_list,
                ends_at_write: list.ends_at_write(),
                discard_any,
                discard_pools,
                entered_pools,
                discards,
                accesses,
            });
        }
        // Copies of the textures the title reads by raw address
        // (`crate::copyback`), behind the lists that wrote them; every
        // host texture's layouts are as the lists leave them.
        if !own
            && let Some(behind) = crate::copyback::behind(
                self,
                runs,
                this_submission,
                &mut noted.moves,
                behind_textures,
            )
        {
            // Behind the lists that wrote them: split before it only when it
            // touches a texture with a pending discard in `group_ends`.
            behind_at = Some(lists.len());
            lists.push(Some(behind));
        }
        crate::submitzones::to(crate::submitzones::Place::Flush);
        batch.flush();
        batch.refreshes.reuse();
        batch.index.reuse();
        BATCH_POOL.with(|b| *b.borrow_mut() = batch);
        crate::submitzones::to(crate::submitzones::Place::Snapshots);
        dirty_window.close();
        crate::vmcalls::set(crate::vmcalls::Phase::Snapshot);
        // The snapshots of the ranges shaders may write, left for now
        // (`crate::shadow::take_snapshots`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(
                crate::copystat::C::SnapshotUs,
                snapshots.elapsed().as_micros() as u64,
            );
        }
        crate::vmcalls::set(crate::vmcalls::Phase::CardBefore);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late;
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(WHY_MOST);
            settled += settling.elapsed();
        }
        // Buffer objects (`crate::bufobj`, diagnostics): flush any object a list
        // used under an open write lock BEFORE kicking off the copy queue so
        // `small_and_heap_send` (and the non-batched copy paths) can submit and
        // signal all buffer/piece/heap uploads ahead of `texture_send`,
        // overlapping copy-queue PCIe DMA with `texture_send`'s CPU & graphics
        // work instead of serializing graphics behind a late copy fence.
        thread_local! {
            static SENT_OBJECTS: std::cell::RefCell<Vec<*const crate::bufobj::Object>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        SENT_OBJECTS.with(|cell| {
            let mut sent_objects = cell.borrow_mut();
            sent_objects.clear();
            for l in runs.iter() {
                // Diagnostics: the list's uses of textures against the title's
                // barriers, in the order of submission.
                #[cfg(feature = "diagnostics")]
                crate::barriers::submitted(l);
                let used = l.take_open_uses();
                for object in used.iter().filter(|o| o.in_class()) {
                    let ptr = std::sync::Arc::as_ptr(object);
                    if sent_objects.contains(&ptr) {
                        continue;
                    }
                    sent_objects.push(ptr);
                    crate::bufobj::lock_event(object);
                    if matches!(
                        crate::shadow::object_written(object),
                        crate::bufobj::Closed::Sent
                    ) {
                        crate::bufobj::sent_at_submission(object.len as u64);
                    }
                }
                #[cfg(feature = "diagnostics")]
                if !used.is_empty() {
                    crate::bufobj::submitting(used);
                }
            }
        });
        #[cfg(feature = "diagnostics")]
        crate::bufobj::check::sweep();
        // Pieces, taken buffers, buffer objects, and the fed heap: kick off all
        // COPY-queue uploads and signal the copy fence BEFORE `texture_send` so
        // PCIe transfers run concurrently with `texture_send`, `sparse`,
        // `card_before`, and `Touch::of`. Any GRAPHICS-queue readback uploads
        // are returned and submitted after `texture_send` so mip/texture
        // uploads keep their original graphics-queue ordering.
        crate::submitzones::to(crate::submitzones::Place::SmallSend);
        let readback_owned = self.small_and_heap_send(this_submission);
        self.signal_copies();
        // Textures of the title's events (`crate::texevents`): their copies
        // ahead of this submission's lists, then the slots the events wrote.
        crate::submitzones::to(crate::submitzones::Place::MipsSend);
        crate::textures::send::texture_send(self, this_submission, Some(prefix_lists));
        // Readback objects stay on the GRAPHICS queue after `texture_send`,
        // preserving their original ordering relative to mip/texture uploads.
        let has_readback_owned = !readback_owned.is_empty();
        if has_readback_owned {
            crate::submitzones::to(crate::submitzones::Place::ReadbackSend);
            self.send_readback_owned(this_submission, readback_owned, Some(prefix_lists));
        }
        // Tile mappings of this submission's pool textures go out before
        // the prefix copies that may copy into them (`poolheap::send`
        // only queues `UpdateTileMappings` on the graphics queue).
        crate::poolheap::send(self);
        let defer_prefix = Self::should_defer_prefix(
            late,
            queue,
            self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
            has_readback_owned,
        );
        if !defer_prefix {
            self.flush_graphics_prefix(prefix_lists);
        }
        // Tile mappings of reserved buffers (`crate::sparse`): the memory of
        // what the lists of this submission and later ones use, on the
        // graphics queue ahead of them.
        crate::submitzones::to(crate::submitzones::Place::SparseSend);
        crate::sparse::send(self);
        crate::submitzones::to(crate::submitzones::Place::CardBefore);
        let back = declared_writes(runs);
        let card = self.card_before(&back, flown);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        let defer_sends_at = self.sends_signal(&mut submitted, queue, late);
        let prepared = std::time::Instant::now();
        // What the lists touch, kept with the flight for the other queue's
        // work while they may run; the lists behind the other queue's
        // flights they need. (Every signal of a host queue is made under the
        // submission lock: the next on `queue` is this submission's first.)
        let touch = if late {
            Some(self.flight_touch(
                runs,
                card.as_ref(),
                noted,
                submitted[queue],
                queue,
                own,
                floor,
                after[crate::queues::GRAPHICS],
                setup,
            ))
        } else {
            None
        };
        if late {
            crate::submitzones::to(crate::submitzones::Place::Execute);
            // A group that would end with the submission's last list
            // is the submission itself (retained inside `group_ends`).
            let (ends, groups_of) = group_ends(
                run_scopes,
                true,
                behind_at.map(|at| (at, behind_textures.as_slice())),
                lists.len(),
            );
            let signalled = crate::submitzones::host(|| {
                // The compute queue's lists and the relay's fetch go to the
                // queues one at a time ([`Host::behind_fetch`]).
                let _order = (queue == crate::queues::COMPUTE).then(|| {
                    let order = QUEUE_ORDER.lock_or_poison();
                    self.behind_fetch();
                    order
                });
                // Behind every copy the copy queue was sent so far, whichever
                // thread queued it: the lists may read what any of them
                // copies. Combined with all split groups and the tail signal
                // under a single graphics-queue lock hold.
                let copy_wait = self.take_copy_wait(queue);
                self.send_groups(&mut submitted, queue, prefix_lists, copy_wait, lists, &ends)
            });
            crate::submitzones::to(crate::submitzones::Place::After);
            let (marks, fence) = match signalled {
                Ok(sent) => sent,
                Err(e) => fail(format_args!(
                    "a submission sent ahead could not be followed by a signal ({e})"
                )),
            };
            if defer_sends_at {
                self.sends_at.store(fence, Ordering::Release);
            }
            let (closed, backs, writes) = late_tails(runs, &groups_of, &marks, fence);
            SUBMISSION_US[0].fetch_add(
                (prepared - started).saturating_sub(settled).as_micros() as u64,
                Ordering::Relaxed,
            );
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock, before);
            let sent = Sent {
                number: this_submission,
                queue,
                fence,
                card,
                back,
                closed,
                backs,
                writes,
                touch,
                layers: crate::cardzones::layers_sent(runs.len(), queue),
                sent_at: crate::cardzones::sent_at(),
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`LARP_GPU_TIMING`),
        // split further at the group boundaries.
        let (ends, _groups_of) = group_ends(
            run_scopes,
            false,
            behind_at.map(|at| (at, behind_textures.as_slice())),
            lists.len(),
        );
        #[cfg(feature = "diagnostics")]
        let (groups, group_runs): (Vec<&[Option<ID3D12CommandList>]>, Vec<Option<usize>>) =
            if timing_on() {
                let mut bounds: Vec<usize> = firsts.clone();
                bounds.extend(ends.iter().map(|e| e.at));
                bounds.push(lists.len());
                bounds.sort_unstable();
                bounds.dedup();
                let starts: Vec<usize> = bounds
                    .windows(2)
                    .filter(|w| w[0] < w[1])
                    .map(|w| w[0])
                    .collect();
                let group_runs = window_runs(&starts, firsts);
                let groups = bounds
                    .windows(2)
                    .map(|w| &lists[w[0]..w[1]])
                    .filter(|g| !g.is_empty())
                    .collect();
                (groups, group_runs)
            } else if ends.is_empty() {
                (vec![&lists[..]], Vec::new())
            } else {
                (at_ends(lists, &ends), Vec::new())
            };
        #[cfg(not(feature = "diagnostics"))]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if ends.is_empty() {
            vec![&lists[..]]
        } else {
            at_ends(lists, &ends)
        };
        crate::submitzones::to(crate::submitzones::Place::Sync);
        submitting(2, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Card);
        // Behind every copy the copy queue was sent so far, as above.
        self.behind_copies(crate::queues::GRAPHICS);
        for (i, group) in groups.iter().enumerate() {
            let _zone = luna_tracy::zone!("synchronous submission: run and wait");
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                let waited = self
                    .send_lists(&mut submitted, crate::queues::GRAPHICS, group)
                    .and_then(|value| {
                        self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)
                    });
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _waiting =
                            crate::submitzones::within(crate::submitzones::Kind::Landings);
                        // A submission the card has not finished in 5 s is
                        // named with what it holds, then waited for as
                        // before: a title that waits on it gives up
                        // (the title's watchdog after about 30 s)
                        // and nothing said which lists were on the card.
                        #[cfg(feature = "diagnostics")]
                        if WaitForSingleObject(self.event, 5000)
                            == windows::Win32::Foundation::WAIT_TIMEOUT
                        {
                            let held = if timing_on() {
                                match group_runs.get(i).copied().flatten() {
                                    Some(run) => &runs[run..=run],
                                    None => runs,
                                }
                            } else {
                                runs
                            };
                            tracing::warn!(
                                lists = held.len(),
                                submission = this_submission,
                                "host submission: not finished after 5 s; its lists follow"
                            );
                            for (n, run) in held.iter().enumerate() {
                                let pipelines = run.pipelines.lock_or_poison().clone();
                                let notes = run.notes.lock_or_poison();
                                tracing::warn!(
                                    "  unfinished list {n}: {} commands, pipelines {pipelines:?}",
                                    notes.len()
                                );
                                // (all of them: the one the card stopped in may be the
                                // list's first, as vkd3d-proton's breadcrumbs showed)
                                for note in notes.iter().take(400) {
                                    tracing::warn!(
                                        "  unfinished list {n} command: {}",
                                        note.0.chars().take(6000).collect::<String>()
                                    );
                                }
                            }
                            wait_card(self.event, "a host submission");
                            tracing::warn!(
                                ms = started.elapsed().as_millis(),
                                submission = this_submission,
                                "host submission: finished after all"
                            );
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        {
                            let _waiting =
                                crate::submitzones::within(crate::submitzones::Kind::Landings);
                            wait_card(self.event, "a host submission");
                        }
                        stood(started);
                        working(true);
                    }
                    // Not sent, or sent and not waited for: what follows
                    // counts this submission finished, and what it retired
                    // is freed on that count, under lists that may run.
                    Err(e) => fail(format_args!(
                        "a synchronous submission could not be sent and waited for ({e})"
                    )),
                }
            }
            // With timing on, a group that starts a run is timed against
            // that run (groups split further at the group boundaries;
            // interior windows time nothing of their own, their commands
            // being the containing run's): every command's time on the
            // card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing_on()
                && let Some(run) = group_runs.get(i).copied().flatten()
            {
                // SAFETY: a plain query.
                let frequency =
                    unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }
                        .unwrap_or(1);
                let mut timed = 0.0;
                for (ms, op) in runs[run].slowest(frequency, usize::MAX) {
                    timed += ms;
                    crate::copystat::command_took(&op, ms);
                }
                // What the wait took past the timed commands.
                use crate::copystat::C;
                let outside = (started.elapsed().as_secs_f64() * 1e3 - timed).max(0.0);
                crate::copystat::add(C::TimedGroups, 1);
                crate::copystat::add(
                    if i == 0 {
                        C::TimedOutsideFirstUs
                    } else {
                        C::TimedOutsideUs
                    },
                    (outside * 1e3) as u64,
                );
                let notes = runs[run].notes.lock_or_poison().len();
                crate::copystat::add(
                    C::UntimedCommands,
                    notes.saturating_sub(STAMPS as usize - 1) as u64,
                );
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing_on()
                && let Some(run) = group_runs.get(i).copied().flatten()
                && started.elapsed() > std::time::Duration::from_millis(50)
            {
                // SAFETY: a plain query.
                let frequency =
                    unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }
                        .unwrap_or(1);
                let commands = runs[run].notes.lock_or_poison().len();
                tracing::debug!(
                    ms = started.elapsed().as_millis(),
                    commands,
                    "host lists: a slow one (timing run)"
                );
                for (ms, op) in runs[run].slowest(frequency, 6) {
                    tracing::debug!("  slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        crate::cardzones::layers_unread();
        FINISHED.store(this_submission, Ordering::SeqCst);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock_or_poison().clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock_or_poison().clone())
                .collect();
            tracing::warn!(
                ms = gpu.as_millis(),
                lists = runs.len(),
                ?pipelines,
                "host submission: slow, over 250 ms"
            );
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            // Flights sent ahead were settled before this submission was
            // sent: the card stood in one of these lists.
            for (n, run) in runs.iter().enumerate() {
                let pipelines = run.pipelines.lock_or_poison().clone();
                tracing::error!(
                    "the submission at the removal, list {n} of {}: pipelines {pipelines:?}",
                    runs.len()
                );
            }
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Back);
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted);
        }
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock, before);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if crate::host::late() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock_or_poison());
        }
        // What waited for this submission goes once the submission lock is
        // let go (the drops need no lock of ours, and no other submission
        // need wait for them), and still before the caller hears that the
        // submission is done.
        drop(submitted);
        bury(this_submission, false);
        working(was_working);
        None
    }

    /// With `LARP_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (the whole
    /// command in a diagnostics build, the program in one without; or, in
    /// lists that never started, the pipelines they bind).
    pub(super) fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            // vkd3d-proton has only the settings, as stubs: no data.
            return if dred_on() {
                "; no device-removed data from this D3D12".to_owned()
            } else {
                String::new()
            };
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let raw = fault.PageFaultVA;
                // What we name is matched against the address the GPU used:
                // Intel's runtime hands it back cut to 48 bits.
                let va = sign_extended_fault(raw).unwrap_or(raw);
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {raw:#x}"));
                if va != raw {
                    text.push_str(&format!(
                        " (read as {va:#x}: the runtime gave the address without its sign-extended top 16 bits)"
                    ));
                }
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                // Without the settings the runtime answers DXGI_ERROR_UNSUPPORTED
                // (0x887A0004), which reads like the removal's reason: it is not.
                Err(_) if !dred_on() => {
                    text.push_str(
                        "; no breadcrumbs: device-removed data is off (LARP_D3D12_DRED=1 records the command \
                         each list stopped at and the faulting address)",
                    );
                    return text;
                }
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            // No list in flight and no faulting address: the GPU was not
            // stopped in a command of ours. The removal came from outside the
            // lists (the driver itself, e.g. NVIDIA's shader heap filled, or
            // a reset), which a switch on what the lists do will not change.
            if progress.is_empty() && fault_va.is_none() {
                text.push_str(
                    "; no list was in flight and no page fault: the device was removed outside our command \
                     lists (on NVIDIA check the shader heap: larp.exe nv-profile)",
                );
            }
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock_or_poison();
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock_or_poison();
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(
                        id = m.ID.0,
                        severity = m.Severity.0,
                        "D3D12 debug layer: {text}"
                    );
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// This thread's own view heaps ([`TargetViews`]): the start of each,
    /// render target, depth, and unordered access.
    pub(super) fn target_views(
        &self,
    ) -> (
        D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        TARGET_VIEWS.with(|views| {
            let views = views.get_or_init(|| {
                let heap = |kind, count| {
                    // SAFETY: a plain creation on our device.
                    unsafe {
                        self.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(
                            &D3D12_DESCRIPTOR_HEAP_DESC {
                                Type: kind,
                                NumDescriptors: count,
                                ..Default::default()
                            },
                        )
                    }
                    .unwrap_or_else(|e| {
                        fail(format_args!("no heap for a thread's target views ({e})"))
                    })
                };
                TargetViews {
                    rtvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_SLOTS),
                    dsvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
                    uavs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1),
                }
            });
            // SAFETY: plain queries of live heaps.
            unsafe {
                (
                    views.rtvs.GetCPUDescriptorHandleForHeapStart(),
                    views.dsvs.GetCPUDescriptorHandleForHeapStart(),
                    views.uavs.GetCPUDescriptorHandleForHeapStart(),
                )
            }
        })
    }

    /// A host render target view of `resource` in this thread's render
    /// target slot `slot` (below [`TARGET_SLOTS`]), valid until it is
    /// recorded or this thread makes another view at that slot
    /// ([`TargetViews`]). The other results: whether the view is real
    /// (not a typed null view, `in_texture` below), and its format (the
    /// description's after any rewrite above, else the resource's own),
    /// so callers need no second `GetDesc`.
    pub(crate) fn rtv(
        &self,
        slot: u32,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> (D3D12_CPU_DESCRIPTOR_HANDLE, bool, u32) {
        // (A list binds no more targets than there are slots.)
        let slot = slot % TARGET_SLOTS;
        // A view of a mip or slice the host texture does not have is a
        // typed null view instead (`descriptor::host::in_texture`: a render
        // target view's description is laid out as an unordered access
        // view's): the host would draw into memory that is not the
        // texture's.
        // One description fetch serves every guard below.
        let tex_desc = resource.map(|t| {
            // SAFETY: a live resource.
            unsafe { t.GetDesc() }
        });
        let resource = match (resource, desc, &tex_desc) {
            (Some(_), Some(d), Some(td))
                if !crate::descriptor::host::in_texture(
                    td,
                    &crate::descriptor::host::view_words(d),
                    2,
                    true,
                ) =>
            {
                None
            }
            _ => resource,
        };
        // A host copy without the render-target permission refuses views
        // (and removes the device for them): a typed null view instead,
        // which `prepare_for`'s guard drops the draw for.
        let resource = match (resource, &tex_desc) {
            (Some(texture), Some(td)) => {
                let flags = td.Flags.0;
                let allowed = flags
                    & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        .0
                    != 0;
                if allowed {
                    Some(texture)
                } else {
                    static REFUSED: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    if REFUSED.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            flags,
                            "texture view: host copy is not a render target, view left null"
                        );
                    }
                    None
                }
            }
            _ => resource,
        };
        // A view format outside the copy's family is refused: on a typed
        // copy the view takes the copy's format (the `fits` shortcut in
        // `descriptors::host::stores`); on a typeless copy no typed
        // format names another family, so the view is null.
        let owned_desc: D3D12_RENDER_TARGET_VIEW_DESC;
        let mut resource = resource;
        let desc = match (resource, desc, &tex_desc) {
            (Some(_), Some(d), Some(td)) => {
                let own = td.Format.0 as u32;
                let view = d.Format.0 as u32;
                let family = crate::resource::family(own);
                if crate::resource::family(view) == family {
                    Some(d)
                } else if crate::resource::is_typeless(own) {
                    static REFUSED: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    if REFUSED.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            own,
                            view,
                            "texture view: render target format outside the typeless copy's family, view left null"
                        );
                    }
                    resource = None;
                    None
                } else {
                    owned_desc = D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(own as i32),
                        ..*d
                    };
                    Some(&owned_desc)
                }
            }
            _ => desc,
        };
        let real = resource.is_some();
        let format = desc.map_or_else(
            || tex_desc.map_or(0, |td| td.Format.0 as u32),
            |d| d.Format.0 as u32,
        );
        // SAFETY: a slot of this thread's heap and a live resource, or none
        // (a null view, its description dropped with it).
        unsafe {
            let mut handle = self.target_views().0;
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device.CreateRenderTargetView(
                resource,
                if real {
                    desc.map(|d| d as *const _)
                } else {
                    None
                },
                handle,
            );
            (handle, real, format)
        }
    }

    /// A host depth view of `resource` in this thread's depth slot, valid
    /// until it is recorded or this thread makes another depth view
    /// ([`TargetViews`]). The other results: whether the view is real (not
    /// a guarded-out null view), and the view's format. A depth view the
    /// host cannot make (no depth permission, a colour texture, a format
    /// outside the texture's depth family, a mip or slice it does not
    /// have) is made null instead: the host refuses such views and
    /// removes the device for the direct call
    /// (`crate::descriptor::host::stores`), and `prepare_for`'s depth
    /// guard drops the draws it would have fed.
    pub(crate) fn dsv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> (D3D12_CPU_DESCRIPTOR_HANDLE, bool, u32) {
        let mut view_format = 0u32;
        let resource = resource.filter(|texture| {
            // SAFETY: a live resource.
            let d = unsafe { texture.GetDesc() };
            let own = d.Format.0 as u32;
            view_format = desc.map_or(own, |x| x.Format.0 as u32);
            let (dimension, union) = match desc {
                None => (0, [0; 3]),
                Some(x) => {
                    let w = crate::descriptor::host::view_words(x);
                    (w[1], [w[3], w[4], w[5]])
                }
            };
            let slices = dsv_slices_ok(
                dimension,
                union,
                u32::from(d.MipLevels),
                u32::from(d.DepthOrArraySize),
            );
            let real = dsv_view_ok(d.Flags.0 as u32, own, view_format, slices);
            if !real {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if REFUSED.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        flags = d.Flags.0,
                        own,
                        view_format,
                        slices,
                        "texture view: host copy cannot take this depth view, left null"
                    );
                }
            }
            real
        });
        let real = resource.is_some();
        // SAFETY: this thread's depth slot, a live resource or none (a
        // null view, its description dropped with it).
        unsafe {
            let handle = self.target_views().1;
            self.device.CreateDepthStencilView(
                resource,
                if real {
                    desc.map(|d| d as *const _)
                } else {
                    None
                },
                handle,
            );
            (handle, real, view_format)
        }
    }

    /// This thread's own non-shader-visible unordered access slot, valid until
    /// another UAV clear on this thread overwrites it.
    pub(crate) fn uav_slot(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.target_views().2
    }
}

/// Whether the slices a depth view names exist on its texture: `union`
/// is the view description's union words. Dimensions: 1 Texture1D
/// (first, count), 2 Texture2D (its one slice), 3 Texture2DArray (mip,
/// first, count — the mip must also exist), 5 Texture2DMSArray and 7
/// TextureCubeArray (first, count), 6 TextureCube (face < 6); 4 (MS,
/// empty union) and 0 (no description) always fit. A count of 0 or
/// `u32::MAX` is left to the driver (the synthesized-description case
/// carries a 0 count).
fn dsv_slices_ok(dimension: u32, union: [u32; 3], mips: u32, depth_or_array: u32) -> bool {
    let depth = depth_or_array.max(1);
    let within = |first: u32, count: u32| {
        first < depth && (count == 0 || count == u32::MAX || first.saturating_add(count) <= depth)
    };
    match dimension {
        1 => within(union[0], union[1]),
        // Texture2D: its one slice.
        2 => within(union[0], 1),
        3 => union[0] < mips.max(1) && within(union[1], union[2]),
        5 | 7 => within(union[0], union[1]),
        6 => union[0] < 6,
        _ => true,
    }
}

/// Whether a depth view of format `view_format` may be made of a texture
/// of format `own` with resource `flags`, its slices fitting
/// (`slices_ok`): the `Host::dsv` guard in pure form (the host refuses —
/// and removes the device for — views without the depth permission, of
/// colour textures, and outside the texture's depth family).
fn dsv_view_ok(flags: u32, own: u32, view_format: u32, slices_ok: bool) -> bool {
    let family = crate::resource::family(own);
    flags & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32
        != 0
        && matches!(family, 19 | 39 | 44 | 53)
        && crate::resource::family(view_format) == family
        && slices_ok
}

/// Runs `f` holding `lock` when `queue` is the graphics queue, unlocked
/// otherwise (the compute queue is never raced by the pacer thread).
#[inline]
fn with_graphics_lock_for<R>(lock: &Mutex<()>, queue: usize, f: impl FnOnce() -> R) -> R {
    if queue == crate::queues::GRAPHICS {
        if crate::cardzones::times() {
            let waiting = std::time::Instant::now();
            let _guard = lock.lock_or_poison();
            crate::queues::note_lock_wait(waiting.elapsed().as_micros() as u64);
            return f();
        }
        let _guard = lock.lock_or_poison();
        f()
    } else {
        f()
    }
}

#[cfg(test)]
mod graphics_queue_lock_tests {
    use super::with_graphics_lock_for;
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn graphics_queue_lock_serializes_graphics_and_present_without_blocking_compute() {
        let lock = Arc::new(Mutex::new(()));
        let in_critical = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(3));

        // Thread 1 & Thread 2 contend on GRAPHICS (simulating Host::submit vs dlssfg::pacer Present/run_own).
        let mut handles = Vec::new();
        for _ in 0..2 {
            let lock = Arc::clone(&lock);
            let in_critical = Arc::clone(&in_critical);
            let overlap = Arc::clone(&overlap);
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                for _ in 0..2000 {
                    with_graphics_lock_for(&lock, crate::queues::GRAPHICS, || {
                        if in_critical.fetch_add(1, Ordering::AcqRel) != 0 {
                            overlap.fetch_add(1, Ordering::Relaxed);
                        }
                        std::hint::black_box(0usize);
                        in_critical.fetch_sub(1, Ordering::AcqRel);
                    });
                }
            }));
        }

        // Thread 3 runs on COMPUTE and must not contend on graphics_queue_lock even while held.
        let compute_done = Arc::new(AtomicUsize::new(0));
        {
            let lock = Arc::clone(&lock);
            let start = Arc::clone(&start);
            let compute_done = Arc::clone(&compute_done);
            handles.push(std::thread::spawn(move || {
                start.wait();
                for _ in 0..2000 {
                    with_graphics_lock_for(&lock, crate::queues::COMPUTE, || {
                        compute_done.fetch_add(1, Ordering::Relaxed);
                    });
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(overlap.load(Ordering::Relaxed), 0);
        assert_eq!(compute_done.load(Ordering::Relaxed), 2000);
    }
}

#[cfg(test)]
mod group_ends_tests {
    use super::{GroupEnd, RunScope, SubSet, group_ends, send_groups_in_hold, window_runs};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scope(start: usize, end: usize) -> RunScope {
        RunScope {
            start,
            end,
            pushed_list: end > start,
            ends_at_write: false,
            discard_any: false,
            discard_pools: Vec::new(),
            entered_pools: Vec::new(),
            discards: Vec::new(),
            accesses: Vec::new(),
        }
    }

    fn scope_end(at: usize) -> GroupEnd {
        GroupEnd { at, signal: false }
    }

    fn signal_end(at: usize) -> GroupEnd {
        GroupEnd { at, signal: true }
    }

    #[test]
    fn disjoint_textures_after_discard_stay_in_one_scope_and_conflicting_run_splits() {
        // Run 0 discards texture A; Run 1 accesses disjoint texture B (no split);
        // Run 2 accesses texture A -> forward pending-union splits before Run 2
        // without signalling the fence.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xB, SubSet::Whole));
        let mut r2 = scope(2, 3);
        r2.accesses.push((0xA, SubSet::Whole));
        let (ends, groups_of) = group_ends(&[r0, r1, r2], false, None, 3);
        assert_eq!(ends, [scope_end(2)]);
        assert_eq!(groups_of, [0, 0, 0]);
    }

    #[test]
    fn disjoint_vs_overlapping_subresources_split_precisely() {
        // Texture A has 4 mips (shape [4, 1, 1]). Run 0 discards mip 0.
        let mip0 = SubSet::from_range([4, 1, 1], [0, 0, 0, 0, 0, 0]);
        let mip1 = SubSet::from_range([4, 1, 1], [1, 0, 0, 0, 0, 0]);
        let mips01 = SubSet::from_range([4, 1, 1], [0, 2, 0, 1, 0, 1]);
        assert!(!mip0.overlaps(&mip1));
        assert!(mip0.overlaps(&mips01));

        // Disjoint subresource mip 1 in Run 1 -> no split.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, mip0));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xA, mip1));
        assert!(group_ends(&[r0, r1], false, None, 2).0.is_empty());

        // Overlapping box [0..2) in Run 1 -> scope-only split before Run 1.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, mip0));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xA, mips01));
        let (ends, groups_of) = group_ends(&[r0, r1], false, None, 2);
        assert_eq!(ends, [scope_end(1)]);
        assert_eq!(groups_of, [0, 0]);

        // Conservative fallbacks: WHOLE, zero shape, >64 subresource, empty box -> Whole.
        assert_eq!(
            SubSet::from_range([4, 1, 1], crate::barriers::WHOLE),
            SubSet::Whole
        );
        assert_eq!(SubSet::from_range([0, 1, 1], [0; 6]), SubSet::Whole);
        assert_eq!(
            SubSet::from_range([10, 10, 1], [70, 0, 0, 0, 0, 0]),
            SubSet::Whole
        );
        assert_eq!(
            SubSet::from_range([4, 1, 1], [5, 1, 0, 1, 0, 1]),
            SubSet::Whole
        );
    }

    #[test]
    fn discarded_last_run_makes_no_trailing_group() {
        let r0 = scope(0, 1);
        let mut r1 = scope(1, 2);
        r1.discards.push((0xA, SubSet::Whole));
        let (ends, groups_of) = group_ends(&[r0, r1], false, None, 2);
        assert!(ends.is_empty());
        assert_eq!(groups_of, [0, 0]);
    }

    #[test]
    fn conservative_discard_any_splits_before_next_pushed_run() {
        let mut r0 = scope(0, 1);
        r0.discard_any = true;
        let r1 = scope(1, 2);
        let (ends, groups_of) = group_ends(&[r0, r1], false, None, 2);
        assert_eq!(ends, [scope_end(1)]);
        assert_eq!(groups_of, [0, 0]);
    }

    #[test]
    fn ends_at_write_only_splits_when_late_and_clears_pending_discards() {
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        r0.ends_at_write = true;
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xA, SubSet::Whole));
        // Sync: no ends_at_write split, so discard conflict makes a scope-only split at 1.
        assert_eq!(group_ends(&[r0, r1], false, None, 2).0, [scope_end(1)]);

        // Late: ends_at_write at end of r1 flushes pending discard of A and signals,
        // so r2 accessing A gets no second split at 2 and lands in signal group 1.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        let mut r1 = scope(1, 2);
        r1.ends_at_write = true;
        let mut r2 = scope(2, 3);
        r2.accesses.push((0xA, SubSet::Whole));
        let (ends, groups_of) = group_ends(&[r0, r1, r2], true, None, 3);
        assert_eq!(ends, [signal_end(2)]);
        assert_eq!(groups_of, [0, 0, 1]);
    }

    #[test]
    fn mixed_discard_and_ends_at_write_align_signal_groups_with_marks() {
        // Run 0 discards A -> Run 1 accesses A (scope-only split at 1) and ends_at_write
        // (signalled split at 2) -> Run 2 discards B -> Run 3 accesses B (scope-only at 3).
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xA, SubSet::Whole));
        r1.ends_at_write = true;
        let mut r2 = scope(2, 3);
        r2.discards.push((0xB, SubSet::Whole));
        let mut r3 = scope(3, 4);
        r3.accesses.push((0xB, SubSet::Whole));
        let (ends, groups_of) = group_ends(&[r0, r1, r2, r3], true, None, 4);
        assert_eq!(ends, [scope_end(1), signal_end(2), scope_end(3)]);
        assert_eq!(groups_of, [0, 0, 1, 1]);

        let signalled = [AtomicU64::new(0), AtomicU64::new(0)];
        let mut submitted = [10u64, 0];
        let lists = [1u8, 2, 3, 4];
        let mut ops: Vec<(bool, Vec<u8>, Option<u64>)> = Vec::new();
        let (marks, trails, last) =
            send_groups_in_hold(&mut submitted, 0, &signalled, &lists, &ends, |g, v| {
                ops.push((v.is_some(), g.to_vec(), v));
                Ok(())
            })
            .unwrap();
        // Only ends_at_write (11) and tail (12) signalled; scope-only splits executed with no Signal.
        assert_eq!(marks, [11]);
        assert_eq!(trails, [(1, 2, 11)]);
        assert_eq!(last, 12);
        assert_eq!(submitted[0], 12);
        assert_eq!(signalled[0].load(Ordering::Relaxed), 12);
        assert_eq!(
            ops,
            vec![
                (false, vec![1], None),
                (true, vec![2], Some(11)),
                (false, vec![3], None),
                (true, vec![4], Some(12)),
            ]
        );
    }

    #[test]
    fn skipped_run_does_not_duplicate_ends_or_clear_pending_discard() {
        let mut r0 = scope(0, 2);
        r0.discards.push((0xA, SubSet::Whole));
        let r1 = scope(2, 2); // skipped: pushed_list == false
        let mut r2 = scope(2, 3);
        r2.accesses.push((0xA, SubSet::Whole));
        let (ends, groups_of) = group_ends(&[r0, r1, r2], false, None, 3);
        assert_eq!(ends, [scope_end(2)]);
        assert_eq!(groups_of, [0, 0, 0]);
    }

    #[test]
    fn prelude_of_next_run_lands_in_next_group() {
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        let mut r1 = scope(1, 3); // prelude at 1, list at 2
        r1.accesses.push((0xA, SubSet::Whole));
        let (ends, groups_of) = group_ends(&[r0, r1], false, None, 3);
        assert_eq!(ends, [scope_end(1)]);
        assert_eq!(groups_of, [0, 0]);
    }

    #[test]
    fn copyback_behind_splits_only_when_touching_pending_discard() {
        // Disjoint texture B in behind -> no split.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        let r1 = scope(1, 2);
        assert!(
            group_ends(&[r0, r1], false, Some((2, &[0xB])), 3)
                .0
                .is_empty()
        );
        // Conflicting texture A in behind -> scope-only split before behind_at.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        let r1 = scope(1, 2);
        let (ends, groups_of) = group_ends(&[r0, r1], false, Some((2, &[0xA])), 3);
        assert_eq!(ends, [scope_end(2)]);
        assert_eq!(groups_of, [0, 0]);
        // Already flushed by an earlier split -> behind does not split again.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xA, SubSet::Whole));
        let (ends, groups_of) = group_ends(&[r0, r1], false, Some((2, &[0xA])), 3);
        assert_eq!(ends, [scope_end(1)]);
        assert_eq!(groups_of, [0, 0]);
    }

    #[test]
    fn pooled_unsynced_reentry_splits_only_when_heap_tiles_overlap() {
        use crate::resource::PoolSpan;
        use std::sync::Arc;

        let span_a = Arc::new(PoolSpan::from_tiles(0x1000, &[10, 11, 12, 20]));
        let span_disjoint_same_heap = Arc::new(PoolSpan::from_tiles(0x1000, &[13, 14, 19, 21]));
        let span_other_heap = Arc::new(PoolSpan::from_tiles(0x2000, &[10, 11, 12]));
        let span_overlap = Arc::new(PoolSpan::from_placed(0x1000, 12 * 65536, 131072));
        assert!(!span_a.overlaps(&span_disjoint_same_heap));
        assert!(!span_a.overlaps(&span_other_heap));
        assert!(span_a.overlaps(&span_overlap));

        // Disjoint tiles in same heap -> no split.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        r0.discard_pools.push(Arc::clone(&span_a));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xB, SubSet::Whole));
        r1.entered_pools.push(Arc::clone(&span_disjoint_same_heap));
        assert!(group_ends(&[r0, r1], false, None, 2).0.is_empty());

        // Same tiles in a different heap -> no split.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        r0.discard_pools.push(Arc::clone(&span_a));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xB, SubSet::Whole));
        r1.entered_pools.push(Arc::clone(&span_other_heap));
        assert!(group_ends(&[r0, r1], false, None, 2).0.is_empty());

        // Overlapping tile 12 in same heap -> scope-only split before r1.
        let mut r0 = scope(0, 1);
        r0.discards.push((0xA, SubSet::Whole));
        r0.discard_pools.push(Arc::clone(&span_a));
        let mut r1 = scope(1, 2);
        r1.accesses.push((0xB, SubSet::Whole));
        r1.entered_pools.push(Arc::clone(&span_overlap));
        let (ends, groups_of) = group_ends(&[r0, r1], false, None, 2);
        assert_eq!(ends, [scope_end(1)]);
        assert_eq!(groups_of, [0, 0]);
    }

    #[test]
    fn timed_windows_map_to_the_runs_they_start() {
        // Runs start at lists 0, 3, 7; window starts include an interior
        // boundary (5, splitting run 1) and a past-the-end start (9):
        // only run starts map, the rest to none (never out of bounds).
        assert_eq!(
            window_runs(&[0, 3, 5, 7, 9], &[0, 3, 7]),
            [Some(0), Some(1), None, Some(2), None]
        );
        assert_eq!(window_runs(&[], &[0]), [] as [Option<usize>; 0]);
        assert_eq!(window_runs(&[2], &[]), [None]);
    }
}

#[cfg(test)]
mod send_range_tests {
    use super::send_range;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn injected() -> windows::core::Error {
        windows::core::Error::new(
            windows::core::HRESULT(0x8000_4005u32 as i32),
            "injected send failure",
        )
    }

    #[test]
    fn send_range_burns_submitted_before_sending_and_stores_only_on_success() {
        let signalled = [AtomicU64::new(0), AtomicU64::new(7)];
        let mut submitted = [0u64, 0];
        let lists = [10u8, 20];

        // Ok: the lists and the next value go to `send`; signalled stores it.
        let value = send_range(&mut submitted, 0, &signalled, &lists, |got, value| {
            assert_eq!(got, &lists);
            assert_eq!(value, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(value, 1);
        assert_eq!(submitted, [1, 0]);
        assert_eq!(signalled[0].load(Ordering::Relaxed), 1);

        // Err: the value is burned, `signalled` is unchanged.
        assert!(
            send_range(
                &mut submitted,
                0,
                &signalled,
                &lists,
                |_, _| Err(injected())
            )
            .is_err()
        );
        assert_eq!(submitted, [2, 0]);
        assert_eq!(signalled[0].load(Ordering::Relaxed), 1);

        // Err then ok: the burned value is skipped, never reused.
        let value = send_range(&mut submitted, 0, &signalled, &lists, |_, _| Ok(())).unwrap();
        assert_eq!(value, 3);
        assert_eq!(submitted, [3, 0]);
        assert_eq!(signalled[0].load(Ordering::Relaxed), 3);

        // Empty lists still send (the closure signals behind nothing).
        let value = send_range(&mut submitted, 0, &signalled, &[] as &[u8], |got, _| {
            assert!(got.is_empty());
            Ok(())
        })
        .unwrap();
        assert_eq!(value, 4);
        assert_eq!(submitted, [4, 0]);
        assert_eq!(signalled[0].load(Ordering::Relaxed), 4);
        assert_eq!(
            signalled[1].load(Ordering::Relaxed),
            7,
            "other queue untouched"
        );
    }

    #[test]
    fn sends_signal_defers_only_on_graphics_when_compute_is_idle() {
        use crate::queues::{COMPUTE, GRAPHICS};
        assert!(
            super::Host::should_defer_sends_signal(GRAPHICS, 0),
            "GRAPHICS with idle compute should defer sends_at to send_groups's tail fence"
        );
        assert!(
            !super::Host::should_defer_sends_signal(GRAPHICS, 1),
            "GRAPHICS must signal immediately once async compute is active so compute can overlap"
        );
        assert!(
            !super::Host::should_defer_sends_signal(COMPUTE, 0),
            "COMPUTE submissions must never defer a GRAPHICS sends_at signal"
        );
        assert!(!super::Host::should_defer_sends_signal(COMPUTE, 5));
    }

    #[test]
    fn prefix_lists_defer_only_for_late_graphics_with_idle_compute_and_no_readback() {
        use crate::queues::{COMPUTE, GRAPHICS};
        assert!(super::Host::should_defer_prefix(true, GRAPHICS, 0, false));
        assert!(!super::Host::should_defer_prefix(false, GRAPHICS, 0, false));
        assert!(!super::Host::should_defer_prefix(true, GRAPHICS, 1, false));
        assert!(!super::Host::should_defer_prefix(true, GRAPHICS, 0, true));
        assert!(!super::Host::should_defer_prefix(true, COMPUTE, 0, false));
    }
}

#[cfg(test)]
mod dsv_guard_tests {
    use super::{dsv_slices_ok, dsv_view_ok};

    /// `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
    const DS: u32 = 0x2;

    #[test]
    fn depth_view_guard_accepts_only_depth_family_views_it_can_make() {
        // Typeless depth texture (39) with its typed view (40): made.
        assert!(dsv_view_ok(DS, 39, 40, true));
        assert!(dsv_view_ok(DS, 40, 40, true));
        assert!(dsv_view_ok(DS, 44, 45, true));
        // No depth permission: refused.
        assert!(!dsv_view_ok(0, 39, 40, true));
        // A colour texture or a colour view: refused.
        assert!(!dsv_view_ok(DS, 28, 28, true));
        assert!(!dsv_view_ok(DS, 39, 28, true));
        assert!(!dsv_view_ok(DS, 28, 40, true));
        // Another depth family: refused.
        assert!(!dsv_view_ok(DS, 39, 45, true));
        // Slices that do not fit: refused.
        assert!(!dsv_view_ok(DS, 39, 40, false));
    }

    #[test]
    fn depth_view_slice_bounds() {
        // Texture2DArray: (mip, first, count) of 4 mips x 6 slices.
        assert!(dsv_slices_ok(3, [0, 0, 6], 4, 6));
        assert!(dsv_slices_ok(3, [3, 5, 1], 4, 6));
        assert!(!dsv_slices_ok(3, [4, 0, 1], 4, 6), "mip past the chain");
        assert!(!dsv_slices_ok(3, [0, 6, 1], 4, 6), "first past the array");
        assert!(!dsv_slices_ok(3, [0, 4, 3], 4, 6), "range past the array");
        // Texture1D / MS array / cube array: (first, count).
        assert!(dsv_slices_ok(1, [2, 4, 0], 1, 6));
        assert!(!dsv_slices_ok(5, [5, 2, 0], 1, 6));
        assert!(dsv_slices_ok(7, [0, u32::MAX, 0], 1, 6));
        // TextureCube: the face.
        assert!(dsv_slices_ok(6, [5, 0, 0], 1, 6));
        assert!(!dsv_slices_ok(6, [6, 0, 0], 1, 6));
        // Texture2D: its one slice must exist. Single views with no
        // slice word (MS) and no description always fit; a 0 count is
        // the synthesized-description case, left to the driver.
        assert!(dsv_slices_ok(2, [0, 9, 9], 1, 1));
        assert!(!dsv_slices_ok(2, [1, 0, 0], 1, 1));
        assert!(dsv_slices_ok(0, [0, 0, 0], 1, 6));
        assert!(dsv_slices_ok(3, [0, 0, 0], 4, 6));
    }
}
