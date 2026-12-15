use super::batch::*;
use super::cardwork::*;
use super::chunks::*;
use super::*;

impl HostList {
    /// `len` bytes of the host copy `shadow` from title
    /// address `address`, copied on the card where the list stands into its
    /// device-local constants buffer: the GPU address of the bytes there (on
    /// 256 bytes, for a constant buffer view), or `None` (no buffer, no room).
    ///
    /// A fill of upload memory reads title memory on the CPU at submission,
    /// and a submission whose fill reads what a flight's shaders write waits
    /// for the flight to land (52-80 ms a frame in the world, one table
    /// constant buffer of 512 bytes). Read on the card, behind the flight (on
    /// the same host queue by its order, on the other by a wait for what the
    /// list's copies on the card read, [`meet`]), those bytes are what the
    /// shaders wrote without the wait; title writes to them reach the copy
    /// first, through its refresh.
    pub(crate) fn card_constants(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        len: u64,
    ) -> Option<u64> {
        let (buffer, at) = self.card_constants_at(shadow, address, len)?;
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() } + at)
    }

    /// [`Self::card_constants`], as the buffer and the byte in it (on 256
    /// bytes) the copy is at: what a raw view of the bytes is made from (a
    /// table's constants, `crate::draw`).
    pub(crate) fn card_constants_at(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        const SIZE: u64 = 1 << 20;
        let host = host()?;
        let offset = shadow.offset_in(address)?;
        if len == 0 || shadow.left(address) < len {
            return None;
        }
        let room = len.next_multiple_of(256);
        let mut c = self.card_constants.lock_or_poison();
        if c.is_none() {
            let buffer = SPARE_CARD_CONSTANTS
                .lock_or_poison()
                .take(SIZE)
                .or_else(|| {
                    let buffer = host.uav_buffer(Pool::Bind, SIZE)?;
                    name(&buffer, || "list constants on the card".into());
                    Some(buffer)
                })?;
            *c = Some((buffer, 0, false));
            self.mark_sparse(LIST_SPARSE_CARD_CONSTANTS, Ordering::Relaxed);
        }
        let (buffer, used, readable) = c.as_mut()?;
        let buffer: &ID3D12Resource = buffer;
        if *used + room > SIZE {
            return None;
        }
        let at = *used;
        *used += room;
        // Read as a constant buffer (a root view) and through a raw view (a
        // table's constants): every read state a shader's buffer takes.
        let constants = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
            | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        // SAFETY: an open list; both buffers are live and the ranges inside
        // them (checked above). Batch the destination transition and targeted
        // source UAV barrier into one call instead of stalling the whole GPU.
        unsafe {
            let need_uav = shadow
                .host_shape()
                .1
                .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            match (*readable, need_uav) {
                (true, true) => self.list.ResourceBarrier(&[
                    transition(buffer, constants, D3D12_RESOURCE_STATE_COPY_DEST),
                    uav_barrier_for(&shadow.buffer),
                ]),
                (true, false) => self.list.ResourceBarrier(&[transition(
                    buffer,
                    constants,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]),
                (false, true) => self
                    .list
                    .ResourceBarrier(&[uav_barrier_for(&shadow.buffer)]),
                (false, false) => {}
            }
            self.list
                .CopyBufferRegion(buffer, at, &shadow.buffer, offset, len);
            self.list.ResourceBarrier(&[transition(
                buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                constants,
            )]);
            *readable = true;
            self.card_reads.lock_or_poison().push((
                std::ptr::from_ref(shadow) as usize,
                address as usize,
                (address + len) as usize,
            ));
            self.mark_sparse(LIST_SPARSE_CARD_READS, Ordering::Relaxed);
            Some((buffer.clone(), at))
        }
    }

    /// [`copy_late`], at a title buffer copy the submission's plan takes to
    /// the card: both copies' ranges brought up to date, the destination's
    /// declared written by this submission, and the copy recorded for the
    /// list's prelude.
    pub(crate) fn copy_on_card(
        &self,
        source: &std::sync::Arc<crate::shadow::Shadow>,
        dest: &std::sync::Arc<crate::shadow::Shadow>,
        dst: usize,
        src: usize,
        len: usize,
        batch: &mut Batch,
    ) {
        let (Some(from), Some(to)) = (source.offset_in(src as u64), dest.offset_in(dst as u64))
        else {
            return;
        };
        // The source's title bytes around what the flights' shaders write.
        batch.add(source, src, len, Ask::sized(Who::Fill, len as u64));
        // The destination as title memory has it, then declared written:
        // what changes there is found after the flight and put back, as
        // for a shader's write (`Step::GpuWrite`).
        batch.add(dest, dst, len, Ask::sized(Who::Fill, len as u64));
        batch.flush_one(dest);
        {
            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
            dest.writing(dst, len);
        }
        self.card_declared
            .lock_or_poison()
            .push((dest.clone(), dst, len));
        self.mark_sparse(LIST_SPARSE_CARD_DECLARED, Ordering::Relaxed);
        CARD_COPIES.with(|c| {
            c.borrow_mut().push(CardCopy {
                src: source.clone(),
                from,
                dst: dest.clone(),
                to,
                len: len as u64,
            })
        });
    }

    /// The scratch chunk of this list in a GPU upload heap that holds
    /// `[dst, dst + len)`, and the offset there ([`fill_late`]).
    pub(crate) fn fill_chunk(&self, dst: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        let s = self.scratch.lock_or_poison();
        s.chunks
            .iter()
            .find(|(c, size)| c.card && c.data <= dst && dst + len <= c.data + *size as usize)
            .map(|(c, _)| (c.buffer.clone(), (dst - c.data) as u64))
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    /// (Or at the list's close, on the recording thread, for a table's
    /// constant view whose source is in the transient pool:
    /// `crate::fillclose`.)
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        // A piece's address is not memory: its system copy is read
        // (`crate::pieces`).
        let src = crate::pieces::readable(src as u64, len as u64, crate::pieces::Reader::Fill)
            as *const u8;
        let mut deferred = self.deferred();
        if deferred
            .at_close
            .hold(dst as usize, src as usize, len, from)
        {
            return;
        }
        deferred
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, from));
    }

    /// Diagnostics: a bind of `pipeline` names `size` bytes of constants at
    /// title address `address` that the card reads in the heap view
    /// (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn heap_constants(&self, address: u64, size: u32, pipeline: usize) {
        self.deferred().heap_constants.note(address, size, pipeline);
    }

    /// Diagnostics, with the fed heap's check: a bind reads `len` bytes at
    /// title address `address` of the fed heap (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn fed_read(&self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.deferred().fed_reads.note(address, len, ask);
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len, ask));
        }
    }

    /// Brings exactly `[address, address + len)` of a buffer's host copy up
    /// to date when the list is submitted, copied whole (`Step::Exact`),
    /// once per range until a title copy intervenes; keeps the copy alive
    /// until the list is reset.
    pub(crate) fn defer_exact(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        // Apart from a plain refresh of the same range.
        let key = (
            std::sync::Arc::as_ptr(shadow) as usize,
            address,
            len | 1 << 63,
        );
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Exact(shadow.clone(), address, len, ask));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.deferred()
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(
        &self,
        buffer: ID3D12Resource,
        dst: *mut u8,
        [row, rows, pitch]: [usize; 3],
    ) {
        let mut deferred = self.deferred();
        deferred
            .backs
            .push((buffer, dst as usize, [row, rows, pitch]));
        self.mark_sparse(LIST_SPARSE_BACKS_WRITES, Ordering::Release);
    }

    /// For `crate::copyback`: the textures the list moved into a write
    /// state since its reset, by resource, with their host copies.
    pub(crate) fn wrote(&self) -> Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)> {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_DEFERRED == 0 {
            return Vec::new();
        }
        self.deferred
            .lock_or_poison()
            .wrote
            .iter()
            .map(|(&k, c)| (k, c.clone()))
            .collect()
    }

    /// Whether any texture this list wrote matches `matches`, without
    /// allocating or cloning the wrote entries (`copyback::photo_written`).
    pub(crate) fn wrote_contains(&self, matches: impl Fn(&usize) -> bool) -> bool {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_DEFERRED == 0 {
            return false;
        }
        self.deferred.lock_or_poison().wrote.keys().any(matches)
    }

    /// For `crate::copyback`: records the list that runs behind the
    /// submission this list ends (`record` fills it) and returns it closed.
    /// As for the prelude, the list is not executing: a host list is
    /// submitted again only once its last submission has run.
    pub(crate) fn record_behind(
        &self,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> Option<ID3D12CommandList> {
        let list = self
            .behind
            .get_or_init(|| host().and_then(|h| h.prelude_list()))
            .as_ref()?;
        // SAFETY: as above; the caller records commands on live objects.
        let recorded = unsafe {
            self.open_side(LEASE_BEHIND, list).and_then(|()| {
                crate::cardzones::layer(list, false, "layer: copies back behind the lists");
                record(list);
                crate::cardzones::layer_close(list);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!(
                "a host list of texture copies back did not record ({e})"
            ));
        }
        self.closed_side(LEASE_BEHIND);
        list.cast().ok()
    }

    /// For `crate::copyback`: copies into textures' readback buffers
    /// recorded behind this submission of the list, counted once it has run
    /// (`read_backs`).
    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        self.deferred().texture_backs.extend(backs);
    }

    /// For `crate::copyback`: the list declares `[address, address + len)`
    /// of the readback object whose copy is `shadow` written (shader
    /// writes, a copy into it): copied back behind its submission.
    pub(crate) fn note_readback(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        let mut d = self.deferred();
        match d
            .readbacks
            .iter_mut()
            .find(|writes| std::sync::Arc::ptr_eq(&writes.shadow, shadow))
        {
            Some(writes) => writes.insert(address, end),
            None => {
                d.readbacks.push(crate::copyback::readbacks::Writes {
                    shadow: shadow.clone(),
                    ranges: vec![(address, end)],
                });
            }
        }
    }

    /// For `crate::copyback`: the readback objects' ranges the list
    /// declared written since its reset ([`HostList::note_readback`]).
    pub(crate) fn readback_writes(&self) -> Vec<crate::copyback::readbacks::Writes> {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_DEFERRED == 0 {
            return Vec::new();
        }
        self.deferred.lock_or_poison().readbacks.clone()
    }

    /// For `crate::copyback`: copies of readback objects recorded behind
    /// this submission of the list, landed once it has run (`read_backs`).
    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        self.deferred().readback_backs.extend(backs);
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_for_test(&self) {
        read_backs(self);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        let mut deferred = self.deferred();
        deferred.writes.push((dst as usize, what, bytes));
        self.mark_sparse(LIST_SPARSE_BACKS_WRITES, Ordering::Release);
    }

    /// The list ends at a bottom-of-pipe value write a queue may wait for
    /// (`crate::list`'s cut there): its submission signals the host queue's
    /// fence behind it, and the write counts from that signal.
    pub(crate) fn end_at_write(&self) {
        self.deferred().ends_at_write = true;
    }

    /// Whether [`HostList::end_at_write`] was said since the list's reset.
    pub(crate) fn ends_at_write(&self) -> bool {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_DEFERRED == 0 {
            return false;
        }
        self.deferred.lock_or_poison().ends_at_write
    }
}
