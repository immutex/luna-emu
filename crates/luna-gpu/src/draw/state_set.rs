use super::*;
use std::sync::Arc;

impl State {
    pub(super) fn bind_root_if_changed(&mut self, compute: bool, root: usize, set: impl FnOnce()) {
        if self.host_roots[usize::from(compute)] != root {
            set();
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute);
        }
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        self.clear();
        self.pipeline = pipeline as usize;
    }

    /// Drains this state's dynamic descriptor ranges into `out` so a batch
    /// recycler (`crate::list::recycle`) can release all landed lists' dynamic
    /// slots in one lock hold before clearing each state's `held` resources.
    pub(crate) fn take_dynamic_into(&mut self, out: &mut Vec<(usize, u32, u32)>) {
        out.extend_from_slice(&self.dynamic);
        self.dynamic.clear();
    }

    /// Takes this state's staged-descriptor live serial into `out` so a batch
    /// recycler (`crate::list::recycle`) can retire all landed lists under one
    /// `ORDER` lock hold after clearing each state's `held` resources.
    pub(crate) fn take_live_into(&mut self, out: &mut Vec<u64>) {
        let serial = self.live.take_serial();
        if serial != 0 {
            out.push(serial);
        }
    }

    /// Clears this state for spare-state reuse.
    pub(crate) fn clear_for_recycle(&mut self) {
        self.clear();
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            hud_radar_group,
            pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            targets_key,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            target_handles,
            depth_handle,
            targets_set,
            target_views,
            depth_view,
            viewports,
            scissors,
            hud_scissors,
            blend,
            stencil,
            depth_bounds,
            quad_mask,
            quad_classed,
            quad_bits,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            pipeline_cache,
            half_cache,
            kept_list_id,
            kept_psos,
            host_roots,
            sent,
            host_heaps,
            heap_tables,
            dynamic,
            held,
            live,
            seen,
            root_uav_slots,
            table_slots,
            table_gen,
            stage_list_memo,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            tables_gone,
            upload_blocks,
            part,
            scratch,
            memo,
            direct,
            input_vertex,
            input_index,
            input_copies,
            bound_rtvs,
            bound_real,
            bound_formats,
            bound_heaps,
            bound_dsv_real,
            bound_dsv_format,
            drawn_here,
            dispatched_here,
            dropped_here,
        } = self;
        // Flush the per-state draw counters to the process-wide ones.
        if *drawn_here != 0 {
            DRAWN.fetch_add(std::mem::take(drawn_here), Ordering::Relaxed);
        }
        if *dispatched_here != 0 {
            DISPATCHED.fetch_add(std::mem::take(dispatched_here), Ordering::Relaxed);
        }
        if *dropped_here != 0 {
            DROPPED.fetch_add(std::mem::take(dropped_here), Ordering::Relaxed);
        }
        crate::descriptor::release_dynamic_many(dynamic);
        // The holds `set_heaps` took on the title heaps go with them.
        for &h in heaps.iter() {
            if h != 0 {
                crate::object::release(h as This);
            }
        }
        *hud_radar_group = 0;
        *pipeline = 0;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        *vertex = [VertexView::default(); 32];
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *targets_key = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        target_handles.reuse();
        *depth_handle = 0;
        *targets_set = false;
        target_views.reuse();
        *bound_rtvs = 0;
        *bound_real = [false; 8];
        *bound_formats = [0; 8];
        *bound_heaps = [0; 2];
        *bound_dsv_real = false;
        *bound_dsv_format = 0;
        *depth_view = None;
        viewports.reuse();
        scissors.reuse();
        hud_scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        views.reuse();
        *host_pipeline = 0;
        *pipeline_cache = PipelineCache::default();
        *half_cache = None;
        *kept_list_id = 0;
        kept_psos.reuse();
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        *heap_tables = [(0, [0; 2], 0); 3];
        // Kinds only: word buffers keep their capacity, but kind 0 makes
        // them unread, so a recycled state shows no stale spans before its
        // first bind re-sets the root signature (`Sent::begin`).
        sent.had.iter_mut().flatten().for_each(|h| h.kind = 0);
        dynamic.reuse();
        held.reuse();
        live.end();
        seen.clear();
        root_uav_slots.reuse();
        // (Kept with bounded vectors' room: a list reset forgets them.)
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        *table_gen = [0; 2];
        stage_list_memo.iter_mut().for_each(StageListMemo::clear);
        for (_, mut b) in persistent.drain() {
            b.reuse();
            if built_pool.len() < BUILT_POOL_MOST {
                built_pool.push(b);
            }
        }
        persistent.reuse();
        if let Some(b) = lent.as_mut() {
            b.reuse();
        }
        singles.0 = 0;
        singles.1.reuse();
        list_views.reuse();
        *tables_gone = false;
        upload_blocks.reuse();
        *part = 0;
        scratch.clear();
        memo.clear();
        direct.list = (0, 0, 0, 0);
        direct.at.clear();
        *input_vertex = None;
        *input_index = None;
        input_copies.reuse();
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock {
                start: at,
                len,
                copy: None,
            });
        }
    }

    /// Whether `address` lies in a block the list handed out.
    pub(super) fn in_upload_block(&self, address: u64) -> bool {
        self.upload_blocks
            .iter()
            .any(|b| b.start <= address && address - b.start < b.len)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// the buffer of `list`'s upload memory that holds the block's bytes,
    /// the offset of `address` there, its host GPU address and the bytes
    /// of the block from there on. The bytes are filled when the list is
    /// submitted, once per block and host list.
    pub(super) fn upload_view(
        &mut self,
        list: &HostList,
        address: u64,
    ) -> Option<(ID3D12Resource, u64, u64, u64)> {
        let block = self
            .upload_blocks
            .iter_mut()
            .find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(
                to,
                block.start as *const u8,
                block.len as usize,
                crate::host::StepFrom::FillUpload,
            );
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (buffer, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(block.len - into, Ordering::Relaxed);
        }
        Some((buffer.clone(), offset + into, gpu + into, block.len - into))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(super) fn cache_topology(&mut self, topology: u32) -> bool {
        if self.topology_set && self.topology == topology {
            return false;
        }
        self.topology = topology;
        self.topology_set = true;
        true
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if self.cache_topology(topology) {
            emit_topology(list, topology);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    pub(super) fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    pub(super) fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 {
            0xffff
        } else {
            (1u32 << p.samples) - 1
        };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields
            .iter()
            .enumerate()
            .fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// A draw with the bound pipeline whose quad sample mask enables no pixel
    /// and whose first stage stores nothing: it is not recorded (no pixel of
    /// it exists, and its vertices leave nothing behind).
    pub(super) fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = self.cached_host_pipeline() else {
            return false;
        };
        let out = matches!(self.quad_class(&p), Quad::Pixels(0, _))
            && !p
                .stages
                .first()
                .is_some_and(|s| s.translated().stores || s.translated().stores_images);
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    pub(super) fn quad_pipeline(&mut self, p: Arc<HostPipeline>) -> Arc<HostPipeline> {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(&p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    pub(super) fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let previous = std::mem::take(&mut self.heaps);
        // The title re-sets the same heap pair constantly: with the heaps
        // unchanged the cached tables stay valid (their key is the heaps
        // themselves), so only a change resets them.
        // `previous` is the fixed [view, sampler] pair: compare nonzero
        // membership both ways, so a one-heap slice can be unchanged too.
        let prev_live = previous.iter().filter(|&&p| p != 0).count();
        let unchanged = heaps.iter().filter(|&&h| !h.is_null()).count() == prev_live
            && heaps
                .iter()
                .all(|&h| h.is_null() || previous.contains(&(h as usize)))
            && previous
                .iter()
                .all(|&p| p == 0 || heaps.iter().any(|&h| h as usize == p));
        if !unchanged {
            self.heap_tables = Default::default();
        }
        for &h in heaps {
            if !h.is_null() {
                // Already held at a slot (validated and AddRef'd when
                // first stored): keep it there without re-validating
                // under the registry lock — still ours, so still live.
                // The title re-sets the same heap pair constantly; the
                // lock is only for heaps new to this state.
                if let Some(slot) = previous.iter().position(|&p| p == h as usize) {
                    if self.heaps[slot] == 0 {
                        self.heaps[slot] = h as usize;
                    }
                    continue;
                }
                // Only a live registered heap is stored, and held: the
                // title may release a heap it bound, and an unheld stale
                // pointer would be cast at sync time. A heap not live
                // never enters the state (the draw drops instead).
                let Some(samplers) = crate::descriptor::heap::live_kind(h as usize) else {
                    // Instrumentation (loading-crash hunt): a title heap
                    // already dead (or never registered) at bind-set time.
                    static REJECTED: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    if REJECTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            heap = format_args!("{:#x}", h as usize),
                            "draw: title heap not live at set_heaps, not stored"
                        );
                    }
                    continue;
                };
                let slot = usize::from(samplers);
                if self.heaps[slot] == h as usize {
                    continue;
                }
                crate::object::add_ref(h);
                self.heaps[slot] = h as usize;
            }
        }
        for old in previous {
            if old != 0 && !self.heaps.contains(&old) {
                crate::object::release(old as This);
            }
        }
    }

    /// Sets the title's heaps on `list`, if changed. False when a heap
    /// the title set has no host heap yet: not synced then (a later bind
    /// retries), and the draw must not run tables into unset heaps.
    pub(super) fn sync_heaps(&mut self, list: &HostList) -> bool {
        if self.host_heaps == self.heaps {
            return true;
        }
        let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
        let mut bound = [0usize; 2];
        let mut n = 0usize;
        let mut whole = true;
        for &h in &self.heaps {
            if h != 0 {
                // Resolved and cloned under the registry read lock: a
                // heap the title released since `set_heaps` reads as
                // missing here, never as a dangling cast.
                match crate::descriptor::heap::live_host_heap(h) {
                    Some(host_heap) => {
                        list.keep(&host_heap);
                        if !heaps[..n]
                            .iter()
                            .any(|o| o.as_ref().is_some_and(|o| o.as_raw() == host_heap.as_raw()))
                        {
                            bound[n] = host_heap.as_raw() as usize;
                            heaps[n] = Some(host_heap);
                            n += 1;
                        }
                    }
                    None => whole = false,
                }
            }
        }
        // Discriminator poll: removal flipping across the resolution loop
        // above (the lazy host-heap make) names it, vs `SetDescriptorHeaps`.
        if self.removed_at(RemovedStage::HeapsMake, list) {
            return false;
        }
        if whole {
            // SAFETY: an open list and shader-visible heaps, each live
            // and held by the list.
            unsafe { list.list.SetDescriptorHeaps(&heaps[..n]) };
            self.bound_heaps = bound;
            self.host_heaps = self.heaps;
        }
        self.host_roots = [0; 2];
        whole
    }

    /// Stages a matching shader-visible UAV descriptor for `ClearUnorderedAccessView*`
    /// in the bound view heap (or the heap owning `hint_gpu` when none is bound yet)
    /// and ensures its heap is bound on `list`.
    pub(crate) fn stage_clear_uav(
        &mut self,
        list: &HostList,
        hint_gpu: u64,
        host_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &ID3D12Resource,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let device = &crate::host::host()?.device;
        let (heap_key, host_heap) = if self.heaps[0] != 0 {
            let h = self.heaps[0];
            if !self.sync_heaps(list) {
                return None;
            }
            let heap = crate::descriptor::heap(h as This);
            if heap.samplers() {
                return None;
            }
            (h, heap.host()?)
        } else {
            let (heap, _) = crate::descriptor::shader_slot(hint_gpu)?;
            if heap.samplers() {
                return None;
            }
            let h = std::ptr::from_ref(heap) as usize;
            let host_heap = heap.host()?;
            list.keep(&host_heap.heap);
            // SAFETY: an open list and a live shader-visible view heap.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(host_heap.heap.clone())])
            };
            // Mark bound heaps dirty so the next draw/dispatch restores `self.heaps`.
            self.host_heaps = [usize::MAX; 2];
            self.host_roots = [0; 2];
            (h, host_heap)
        };
        let index = self.single(heap_key, host_heap)?;
        let gpu_cpu = host_heap.cpu(index);
        // SAFETY: `host_cpu` holds a freshly created non-shader-visible UAV and `gpu_cpu`
        // is a dynamic slot of `host_heap`.
        unsafe {
            device.CopyDescriptorsSimple(
                1,
                gpu_cpu,
                host_cpu,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        host_heap.set_shift(index, 0);
        crate::shows::wrote(gpu_cpu, Some(resource), "as a clear UAV");
        if !self.held.iter().any(|h| h.0.as_raw() == resource.as_raw()) {
            self.held.push(HeldResource(resource.clone()));
        }
        Some(host_heap.gpu_handle(index))
    }

    pub(super) fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    /// `noted`: the layout of the binding thread's fill of `handle`
    /// (`crate::tablefill::noted`), taken at the title's call (stage 2 of
    /// deferred recording may run this after the thread's next fill).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64, noted: Option<u64>) {
        if slot as usize >= MAX_ROOT_SLOT {
            return;
        }
        let s = slot as usize;
        let same_root =
            matches!(self.roots_ref(compute).get(s), Some(Root::Table(prev)) if *prev == handle);
        let slots = &mut self.table_slots[usize::from(compute)];
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        let mut changed = !same_root;
        if let Some(layout) = noted {
            // (Whether the list of the fill before stands: a build from it.)
            at.built.prior = at.built.made;
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
            changed = true;
        } else if at.table != handle || at.described == Described::None {
            (at.table, at.described, at.built.made) =
                (handle, crate::tablefill::unfilled(handle), false);
            changed = true;
        }
        if changed {
            let g = &mut self.table_gen[usize::from(compute)];
            *g = g.wrapping_add(1);
        }
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        let (roots, generation) = if compute {
            (&mut self.compute, &mut self.table_gen[1])
        } else {
            (&mut self.graphics, &mut self.table_gen[0])
        };
        set_counted(roots, slot, Root::View(address, size), generation);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        if slot as usize >= MAX_ROOT_SLOT {
            return;
        }
        let offset = offset as usize;
        if offset >= MAX_ROOT_CONSTANTS {
            return;
        }
        let values = &values[..values.len().min(MAX_ROOT_CONSTANTS - offset)];
        let (roots, generation) = if compute {
            (&mut self.compute, &mut self.table_gen[1])
        } else {
            (&mut self.graphics, &mut self.table_gen[0])
        };
        let s = slot as usize;
        if roots.len() <= s {
            roots.resize(s + 1, Root::None);
        }
        if matches!(roots[s], Root::Table(_)) {
            *generation = generation.wrapping_add(1);
            roots[s] = Root::Constants(Vec::new());
        } else if !matches!(roots[s], Root::Constants(_)) {
            roots[s] = Root::Constants(Vec::new());
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        self.input_vertex = None;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        self.input_vertex = None;
        for slot in self
            .vertex
            .iter_mut()
            .skip(start as usize)
            .take(count as usize)
        {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.input_index = None;
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.target_views.clear();
        for &h in handles {
            let record = crate::descriptor::rtv_record(h);
            if record.is_none() {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                );
            }
            self.target_views.push(record);
        }
        self.depth_view = crate::descriptor::dsv_record(depth);
        if self
            .depth_view
            .is_some_and(|record| crate::resource::depth_and_unordered(record.resource))
        {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    pub(super) fn targets_viewed(&mut self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            self.bound_rtvs = 0;
            self.bound_real = [false; 8];
            self.bound_formats = [0; 8];
            self.bound_dsv_real = false;
            self.bound_dsv_format = 0;
            return;
        };
        if self.removed_at(RemovedStage::TargetsSet, list) {
            self.bound_rtvs = 0;
            self.bound_real = [false; 8];
            self.bound_formats = [0; 8];
            self.bound_dsv_real = false;
            self.bound_dsv_format = 0;
            return;
        }
        #[cfg(feature = "diagnostics")]
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        self.targets_noted = None;
        self.targets.clear();
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        let mut bound_real = [false; 8];
        let mut bound_formats = [0u32; 8];
        for record in &self.target_views {
            // `OMSetRenderTargets` takes at most 8: never hand it more,
            // whatever the records hold.
            if rtvs.len() >= 8 {
                break;
            }
            let slot = rtvs.len() as u32;
            let Some(record) = record else {
                // No recorded view for this handle: bind a null placeholder
                // in its slot, so later targets stay in their slots.
                let (handle, real, format) = host.rtv(slot, None, None);
                debug_assert!(!real);
                bound_formats[rtvs.len()] = format;
                rtvs.push(handle);
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets. Without a description the placeholder is untyped
                // (format 0), which `prepare_for` drops draws against.
                let desc = record.desc();
                let (handle, _real, format) = host.rtv(slot, None, desc.as_ref());
                bound_formats[rtvs.len()] = format;
                rtvs.push(handle);
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let desc = record.desc();
            let (handle, real, format) = host.rtv(slot, Some(texture), desc.as_ref());
            bound_real[rtvs.len()] = real;
            bound_formats[rtvs.len()] = format;
            rtvs.push(handle);
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        self.bound_dsv_real = false;
        self.bound_dsv_format = 0;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let (handle, real, format) = host.dsv(Some(texture), record.depth_desc().as_ref());
            self.bound_dsv_real = real;
            self.bound_dsv_format = format;
            Some(handle)
        });
        self.targets_key = self
            .targets
            .iter()
            .fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64)
            << 2
            | 2;
        self.bound_rtvs = rtvs.len() as u32;
        self.bound_real = bound_real;
        self.bound_formats = bound_formats;
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        self.scratch.rtvs = rtvs;
    }

    /// The bound targets for a zone's name (`crate::cardzones`): the size
    /// of the first one's texture (the depth texture's with none), and how
    /// many there are.
    pub(super) fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let first = self
            .targets
            .first()
            .copied()
            .or((self.depth != 0).then_some(self.depth));
        let Some(texture) =
            first.and_then(|t| crate::resource::host_resource(t as crate::object::This))
        else {
            return "draws, no target".into();
        };
        // SAFETY: a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let depth = if self.depth != 0 { " and depth" } else { "" };
        match self.targets.len() {
            0 => format!("draws {}x{}, depth only", desc.Width, desc.Height).into(),
            1 => format!("draws {}x{}, 1 target{depth}", desc.Width, desc.Height).into(),
            n => format!("draws {}x{}, {n} targets{depth}", desc.Width, desc.Height).into(),
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(super) fn cache_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) -> bool {
        if !self.viewports.is_empty() && viewports_eq(&self.viewports, viewports) {
            return false;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        true
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if self.cache_viewports(viewports) {
            crate::draw::viewports(list, viewports);
        }
    }

    pub(super) fn cache_scissors(&mut self, rects: &[RECT]) -> bool {
        if !self.scissors.is_empty() && rects_eq(&self.scissors, rects) {
            return false;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        true
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if self.cache_scissors(rects) {
            crate::draw::scissors(list, rects);
        }
    }

    pub(super) fn cache_blend_factor(&mut self, factor: Option<&[f32; 4]>) -> bool {
        if let (Some(prev), Some(next)) = (self.blend, factor)
            && f32_array_eq(&prev, next)
        {
            return false;
        }
        self.blend = factor.copied();
        true
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if self.cache_blend_factor(factor) {
            crate::draw::blend_factor(list, factor);
        }
    }

    pub(super) fn cache_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil == Some(reference) {
            return false;
        }
        self.stencil = Some(reference);
        true
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.cache_stencil_ref(reference) {
            crate::draw::stencil_ref(list, reference);
        }
    }

    pub(super) fn cache_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        if let Some(prev) = self.depth_bounds
            && f32_array_eq(&prev, &[min, max])
        {
            return false;
        }
        self.depth_bounds = Some([min, max]);
        true
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if self.cache_depth_bounds(min, max) {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
    }
}
