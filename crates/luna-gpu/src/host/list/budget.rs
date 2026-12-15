use super::chunks::*;
use super::*;

impl HostList {
    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(Pool::Upload, size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_at::<256>(len, false)
            .map(|(_, gpu, data)| (gpu, data))
    }

    /// As [`Self::scratch`], for a view of the bytes: the buffer they are
    /// in and their offset there, the host GPU address and the CPU pointer.
    ///
    /// The buffer is lent, not counted (no AddRef, and no Release when the
    /// caller is done: a count every recording thread's binds changed
    /// under vkd3d-proton). The list holds it until it is reset or released
    /// (`HostList::clear`: its chunks given back, its uploads let go), and
    /// that is done only with the list closed after its submissions ran,
    /// never while a recording call holds the list: within the caller's
    /// recording call the buffer lives. A caller that keeps it past that
    /// takes a count of its own (`InterfaceRef::to_owned`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view(
        &self,
        len: u64,
    ) -> Option<(
        windows::core::InterfaceRef<'_, ID3D12Resource>,
        u64,
        u64,
        *mut u8,
    )> {
        let (place, gpu, data) = self.scratch_at::<256>(len, true)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// Descriptor list words in the chunk's raw SRV. The SRV starts at byte
    /// zero; the shader reads a dword at the list's byte offset.
    pub(crate) fn scratch_words(
        &self,
        words: usize,
    ) -> Option<(
        windows::core::InterfaceRef<'_, ID3D12Resource>,
        u64,
        *mut u32,
    )> {
        let (place, _, data) = self.scratch_at::<4>((words as u64).checked_mul(4)?, true)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, data.cast()))
    }

    /// Reserves aligned bytes; with `place`, also returns the buffer lent
    /// as [`Self::scratch_view`] says and the offset in it.
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_at<const ALIGN: u64>(
        &self,
        len: u64,
        place: bool,
    ) -> Option<(
        Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)>,
        u64,
        *mut u8,
    )> {
        // SAFETY: a buffer the list holds until its reset or release, which
        // a recording call that borrows the list does not see happen
        // ([`Self::scratch_view`]).
        let lent = |buffer: &ID3D12Resource| unsafe {
            windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(buffer.as_raw()))
        };
        let host = host()?;
        let mut s = self.scratch.lock_or_poison();
        let len = len.max(1).checked_next_multiple_of(ALIGN)?;
        if len > SCRATCH_CHUNK {
            let (buffer, data, _) = scratch_buffer(host, len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let place = place.then(|| (lent(&buffer), 0));
            self.deferred().hold_upload(buffer, len);
            return Some((place, gpu, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        s.used = s.used.next_multiple_of(ALIGN);
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = scratch_chunk_size(s.chunks.last().map(|(_, size)| *size), len);
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
        let at = s.used;
        s.used += len;
        let place = place.then(|| (lent(&s.chunks[s.current].0.buffer), at));
        self.mark_sparse(LIST_SPARSE_SCRATCH, Ordering::Release);
        Some((place, gpu + at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none).
    pub(crate) fn scratch_kept(&self) -> u64 {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_SCRATCH == 0 {
            return 0;
        }
        let scratch = self.scratch.lock_or_poison();
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, returned pre-zeroed
    /// from [`SPARE_BUDGET`] (or newly created) and harvested/zeroed back into
    /// [`SPARE_BUDGET`] in [`HostList::clear`].
    pub(crate) fn budget(&self) -> Option<u64> {
        let (gpu, card) = {
            let mut slot = self.budget.lock_or_poison();
            if slot.is_none() {
                drop(slot);
                let pair = if let Some(mut p) = SPARE_BUDGET.lock_or_poison().take_any() {
                    if p.card.is_none() {
                        p.card = self.make_card_budget();
                    }
                    p
                } else {
                    let (b, d) = host()?.shared_buffer(Pool::Bind, 256)?;
                    let card = self.make_card_budget();
                    BudgetBuffers {
                        mapped: (b, d as usize),
                        card,
                    }
                };
                slot = self.budget.lock_or_poison();
                if slot.is_none() {
                    *slot = Some(pair);
                    self.mark_sparse(LIST_SPARSE_BUDGET, Ordering::Relaxed);
                } else {
                    let bytes = budget_pair_bytes(&pair);
                    let excess = SPARE_BUDGET.lock_or_poison().give(
                        pair,
                        bytes,
                        SPARE_BUDGET_MOST,
                        now_ms(),
                    );
                    drop(excess);
                }
            }
            let pair = slot.as_ref()?;
            // SAFETY: live buffer.
            let gpu = unsafe {
                pair.card
                    .as_ref()
                    .unwrap_or(&pair.mapped.0)
                    .GetGPUVirtualAddress()
            };
            (gpu, pair.card.clone())
        };
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(&card);
            }
        }
        Some(gpu)
    }

    /// The budget's words in the card's own memory, if the list can zero
    /// them itself (`WriteBufferImmediate`). The clamp charges them with
    /// atomics, at least two in a row for every clamp; in mapped memory on
    /// a card of its own each of them crosses the bus.
    pub(crate) fn make_card_budget(&self) -> Option<ID3D12Resource> {
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(Pool::Bind, 256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    pub(crate) fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16, 20, 24, 28, 32, 36].map(|offset| {
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + offset,
                Value: 0,
            }
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next clear), and it goes back to common.
    pub(crate) fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let guard = self.budget.lock_or_poison();
        let Some(pair) = guard.as_ref() else {
            return;
        };
        let Some(card) = &pair.card else {
            return;
        };
        let mapped = &pair.mapped.0;
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            // The budget spent too, for the frame line (`BUDGET_SPENT`).
            self.list.CopyBufferRegion(mapped, 0, card, 0, 40);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused via [`SPARE_INDIRECT`] across lists
    /// and resets. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let prev = {
            let slot = self.indirect_args.lock_or_poison();
            if let Some((buffer, cap)) = &*slot
                && *cap >= needed
            {
                return Some(buffer.clone());
            }
            slot.as_ref().map_or(0, |(_, cap)| *cap)
        };
        let alloc = indirect_bucket(prev.saturating_mul(2).max(needed));
        let (buffer, cap) =
            if let Some(hit) = SPARE_INDIRECT.lock_or_poison().take_bucket(needed, alloc) {
                hit
            } else {
                // A piece of a heap of ours (`crate::heaps`): a clamp writes a place
                // of it before the execution it is for fetches there.
                let host = host()?;
                let buffer = crate::heaps::buffer(
                    &host.device,
                    crate::heaps::Kind::Card,
                    Pool::Bind,
                    alloc,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                )
                .or_else(|| host.uav_buffer(Pool::Bind, alloc))?;
                name(&buffer, || format!("indirect arguments {alloc:#x}"));
                (buffer, alloc)
            };
        let old = self
            .indirect_args
            .lock_or_poison()
            .replace((buffer.clone(), cap));
        self.mark_sparse(LIST_SPARSE_INDIRECT_ARGS, Ordering::Relaxed);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// A place of `size` bytes in the list's indirect scratch buffer
    /// ([`HostList::indirect_scratch`]) that no earlier clamp of this
    /// recording wrote: from where the last one's ended, in a bigger buffer
    /// when the one in use is full (nothing of this recording read that
    /// one). A clamp's write is ordered after nothing, so it must not land
    /// where an earlier execution of the list fetches. The buffer and the
    /// offset.
    pub(crate) fn indirect_slot(&self, size: u64) -> Option<(ID3D12Resource, u64)> {
        let at = self.deferred().indirect_used;
        let buffer = self.indirect_scratch(at.checked_add(size)?)?;
        self.deferred().indirect_used = at + size;
        Some((buffer, at))
    }
}
