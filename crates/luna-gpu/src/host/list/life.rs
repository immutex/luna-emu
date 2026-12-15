use super::chunks::*;
use super::deferred::*;
use super::*;

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing_on() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: STAMPS,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                crate::hostmem::committed(Pool::Diagnostics, &readback, back.as_ref()?);
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock_or_poison();
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: (count + 1) * 8,
        };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                // The head, and the placements the note ends with (`{mem
                // ...}`, which the sums by placement read): a dispatch's
                // note runs to thousands of characters, and cut at 300
                // those sums saw only the shortest notes.
                let full = &notes[i].0;
                let mut text: String = full.chars().take(300).collect();
                if text.len() < full.len()
                    && let Some(at) = full.rfind(" {mem ")
                {
                    text.push_str(&full[at..]);
                }
                (ticks as f64 * 1e3 / frequency.max(1) as f64, text)
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        crate::query::close(self);
        self.card_budget_out();
        // The fills held for the close (`crate::fillclose`), on the thread
        // that closes the list.
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_DEFERRED != 0 {
            self.deferred.lock_or_poison().at_close.run(true);
        }
        // After everything else the list records.
        self.own_back();
        crate::cardzones::close(self);
        let open = self.pix_depth.swap(0, Ordering::Relaxed);
        for _ in 0..open {
            // SAFETY: an open host list; balances open BeginEvent calls before Close.
            unsafe { self.list.EndEvent() };
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock_or_poison().len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list
                    .ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        self.closed_side(LEASE_LIST);
    }

    /// Opens the list for recording on one of this thread's allocators,
    /// with nothing of its last recording kept. Only after the list's last
    /// submission finished (a host list is submitted again only after
    /// that), and with the list closed.
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self._alive.used();
        if self.dirty.load(Ordering::Relaxed) {
            self.clear();
        }
        self.open();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::ResetNs,
            started.elapsed().as_nanos() as u64,
        );
    }

    /// [`HostList::reset`] for a list given back ([`HostList::release_into`]) or
    /// with nothing recorded since: it is opened, and holds nothing of what
    /// it held before.
    pub(crate) fn open(&self) {
        if let Err(e) = self.open_side(LEASE_LIST, &self.list) {
            fail(format_args!("a host command list did not reset ({e})"));
        }
    }

    #[cfg(test)]
    pub(crate) fn release(&self) {
        self.clear_impl(None);
        *self.leases.lock_or_poison() = [None, None, None];
        self.has_list_lease.store(false, Ordering::Release);
    }

    /// Once the list's last submission finished, with the list closed: what
    /// it kept for its commands goes, as at [`HostList::reset`], and its
    /// recording, its prelude's and its list behind's give their
    /// allocators back. Appends scratch chunks into `chunks_out` and allocator
    /// leases into `leases_out` so a batch recycler (`crate::list::recycle`)
    /// returns every landed list's chunks and idle allocators in single lock
    /// holds instead of one per list. It stays closed and holds nothing to run
    /// ([`HostList::released`]) until it is opened again.
    pub(crate) fn release_into(
        &self,
        chunks_out: &mut Vec<(Chunk, u64)>,
        leases_out: &mut Vec<crate::allocators::Lease>,
    ) {
        self.clear_impl(Some(chunks_out));
        let taken = std::mem::take(&mut *self.leases.lock_or_poison());
        self.has_list_lease.store(false, Ordering::Release);
        for lease in taken.into_iter().flatten() {
            leases_out.push(lease);
        }
    }

    /// Whether the list was given back ([`HostList::release_into`]) and not
    /// opened since: it holds nothing, and its allocator may have been
    /// reset, so it is not to be run.
    pub(crate) fn released(&self) -> bool {
        !self.has_list_lease.load(Ordering::Acquire)
    }

    /// Opens `list` (this list, its prelude or its list behind: `side`, a
    /// place in [`HostList::leases`]) on one of this thread's allocators;
    /// the side's last recording gives its allocator back first. Only once
    /// the side's last submission has finished.
    pub(crate) fn open_side(
        &self,
        side: usize,
        list: &ID3D12GraphicsCommandList,
    ) -> windows::core::Result<()> {
        let mut leases = self.leases.lock_or_poison();
        leases[side] = None;
        if side == LEASE_LIST {
            self.has_list_lease.store(false, Ordering::Release);
        }
        let lease =
            crate::submitzones::host(|| crate::allocators::open(crate::allocators::DIRECT, list))?;
        leases[side] = Some(lease);
        if side == LEASE_LIST {
            self.has_list_lease.store(true, Ordering::Release);
            self.dirty.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// The side `side` was closed ([`HostList::open_side`]).
    pub(crate) fn closed_side(&self, side: usize) {
        if let Some(lease) = &self.leases.lock_or_poison()[side] {
            lease.closed();
        }
    }

    /// Notes that this list recorded a ray-tracing traversal read so cross-queue
    /// submissions carrying RT structure/positions writes are ordered against it.
    pub(crate) fn note_rt_read(&self) {
        self.rt_read.store(true, Ordering::Relaxed);
        self.dirty.store(true, Ordering::Relaxed);
    }

    /// Notes that this list recorded a ray-tracing structure/positions write so
    /// cross-queue submissions carrying RT reads or writes are ordered against it.
    pub(crate) fn note_rt_write(&self) {
        self.rt_write.store(true, Ordering::Relaxed);
        self.dirty.store(true, Ordering::Relaxed);
    }

    /// What the list kept for its last recording goes. Only after the
    /// list's last submission finished.
    pub(crate) fn clear(&self) {
        self.clear_impl(None);
    }

    fn clear_impl(&self, chunks_out: Option<&mut Vec<(Chunk, u64)>>) {
        self._alive.used();
        self.id.store(fresh_id(), Ordering::Relaxed);
        let sparse = self.sparse_flags.swap(0, Ordering::AcqRel);
        if sparse & LIST_SPARSE_DEFERRED != 0 {
            let mut deferred = self.deferred.lock_or_poison();
            deferred.clear();
            for held in &self.held_lately {
                held.store(0, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::texlevels::reset(std::ptr::from_ref(self) as usize);
        crate::query::reset(self);
        self.zones.reset();
        if self.has_away.swap(false, Ordering::Relaxed) {
            self.away.lock_or_poison().reuse();
        }
        self.has_barrier.store(false, Ordering::Relaxed);
        self.discarded.store(false, Ordering::Relaxed);
        if self.entered_pooled_unsynced.swap(false, Ordering::Relaxed) {
            self.entered_pooled.lock_or_poison().clear();
        }
        self.heap_stamp.store(0, Ordering::Relaxed);
        self.dirty.store(false, Ordering::Relaxed);
        if sparse & LIST_SPARSE_NAMED != 0 {
            self.named.lock_or_poison().reuse();
        }
        if sparse & LIST_SPARSE_ENTRIES != 0 {
            self.entries.lock_or_poison().reuse();
        }
        if sparse & LIST_SPARSE_TWINS != 0 {
            self.twins.lock_or_poison().reuse();
        }
        self.pass_state.store(false, Ordering::Relaxed);
        if sparse & LIST_SPARSE_PIPELINES != 0 {
            self.pipelines.lock_or_poison().reuse();
        }
        if sparse & LIST_SPARSE_CARD_READS != 0 {
            self.card_reads.lock_or_poison().reuse();
        }
        self.rt_read.store(false, Ordering::Relaxed);
        self.rt_write.store(false, Ordering::Relaxed);
        if sparse & LIST_SPARSE_CARD_FILLS != 0 {
            self.card_fills.lock_or_poison().reuse();
        }
        if sparse & LIST_SPARSE_CARD_DECLARED != 0 {
            self.card_declared.lock_or_poison().reuse();
        }
        if sparse & LIST_SPARSE_CARD_CLOSED != 0 {
            self.card_closed.lock_or_poison().reuse();
        }
        self.repeat.store(0, Ordering::Relaxed);
        self.hudless.store(0, Ordering::Relaxed);
        if sparse & (LIST_SPARSE_BUDGET | LIST_SPARSE_CARD_CONSTANTS | LIST_SPARSE_INDIRECT_ARGS)
            != 0
        {
            let now = now_ms();
            if sparse & LIST_SPARSE_BUDGET != 0
                && let Some(pair) = self.budget.lock_or_poison().take()
            {
                // SAFETY: every submission of the list has finished; `mapped.1`
                // points to a 256-byte mapped shared buffer.
                unsafe { harvest_and_zero_budget(pair.mapped.1) };
                let bytes = budget_pair_bytes(&pair);
                let excess =
                    SPARE_BUDGET
                        .lock_or_poison()
                        .give(pair, bytes, SPARE_BUDGET_MOST, now);
                drop(excess);
            }
            if sparse & LIST_SPARSE_CARD_CONSTANTS != 0
                && let Some((buffer, _, _)) = self.card_constants.lock_or_poison().take()
            {
                // Every submission of the list has run: the buffer is free and
                // back in COMMON.
                let excess = SPARE_CARD_CONSTANTS.lock_or_poison().give(
                    buffer,
                    1 << 20,
                    SPARE_CARD_CONSTANTS_MOST,
                    now,
                );
                drop(excess);
            }
            if sparse & LIST_SPARSE_INDIRECT_ARGS != 0
                && let Some((buffer, cap)) = self.indirect_args.lock_or_poison().take()
            {
                let excess =
                    SPARE_INDIRECT
                        .lock_or_poison()
                        .give(buffer, cap, SPARE_INDIRECT_MOST, now);
                drop(excess);
            }
        }
        if sparse & LIST_SPARSE_NOTES != 0 {
            self.notes.lock_or_poison().reuse();
        }
        self.pix_depth.store(0, Ordering::Relaxed);
        if sparse & LIST_SPARSE_SCRATCH != 0 {
            let mut scratch = self.scratch.lock_or_poison();
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            match chunks_out {
                Some(out) => out.append(&mut scratch.chunks),
                None => give_chunks(std::mem::take(&mut scratch.chunks)),
            }
        }
    }
}
