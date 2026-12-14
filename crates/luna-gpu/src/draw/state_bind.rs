use super::*;

/// Whether a pipeline declaring `rts` (count and formats, 0 unknown) may
/// not draw against `bound` bound slots with per-slot realness and
/// formats: a declared slot beyond the bound ones, a typed null view in
/// a declared slot, or a bound format other than the declared one
/// removes the device at the draw on D3D12 (the console discards such
/// writes; an unknown declared format accepts any bound view).
pub(super) fn rt_unbound(
    rts: (u32, [u32; 8]),
    bound: u32,
    bound_real: [bool; 8],
    bound_formats: [u32; 8],
) -> bool {
    let (num, declared) = rts;
    (0..num.min(8)).any(|i| {
        let i = i as usize;
        declared[i] != 0
            && ((i as u32) >= bound || !bound_real[i] || bound_formats[i] != declared[i])
    })
}

/// Whether a pipeline declaring depth format `declared` (0: none) may not
/// draw against a depth view bound with realness `bound_real` and format
/// `bound_format`: none bound, a guarded-out null view, or a format other
/// than the declared one (its stand-in accepted) removes the device at
/// the draw, the depth analogue of [`rt_unbound`].
pub(super) fn dsv_unbound(declared: u32, bound_real: bool, bound_format: u32) -> bool {
    declared != 0
        && (!bound_real
            || (bound_format != declared
                && bound_format != crate::resource::target_format(declared)))
}

/// Whether a `heap_tables` entry answers this `(list, heaps)` ask with a
/// nonzero GPU address.
pub(super) fn heap_table_hit(
    entry: &(u64, [usize; 2], u64),
    id: u64,
    heaps: [usize; 2],
) -> Option<u64> {
    (entry.0 == id && entry.1 == heaps && entry.2 != 0).then_some(entry.2)
}

/// The bind stages that poll for device removal ([`State::removed_at`]).
#[derive(Clone, Copy)]
pub(super) enum RemovedStage {
    BindEntry = 0,
    HeapsMake = 1,
    TargetsSet = 2,
}

impl RemovedStage {
    fn name(self) -> &'static str {
        match self {
            RemovedStage::BindEntry => "bind-entry",
            RemovedStage::HeapsMake => "heaps-make",
            RemovedStage::TargetsSet => "targets-set",
        }
    }
}

impl State {
    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the lists that name
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list has run or is reset.
    pub(crate) fn replay(&mut self, list: &HostList) {
        crate::cardzones::own(list, crate::cardzones::START);
        self.part += 1;
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.set_again(list);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and the fixed-function state the title set is set again.
    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.set_again(list);
    }

    pub(super) fn set_again(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.input_vertex = None;
        self.input_index = None;
        if self.targets_set {
            self.targets_viewed(list);
        } else {
            // The title set none: none of ours stays set (the depth target
            // of the pass that draws a twin into its depth plane).
            // SAFETY: an open list.
            unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
            self.bound_rtvs = 0;
            self.bound_real = [false; 8];
            self.bound_formats = [0; 8];
            self.bound_heaps = [0; 2];
            self.bound_dsv_real = false;
            self.bound_dsv_format = 0;
        }
        if self.topology_set {
            emit_topology(list, self.topology);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    pub(super) fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    pub(super) fn structure_view_address(
        &self,
        compute: bool,
        slot: u8,
        dword: u32,
    ) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4)
            .as_ref()
            .and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`luna_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    pub(super) fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use luna_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
            USER_ZERO,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // Added to the row of every other user-data read (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_ref(compute), &self.upload_blocks, slot, |a| {
                crate::descriptor::host::find_in_list(a, 1)
            });
        }
        if kind.wrapping_sub(luna_shader::emit::sites::USER_RTAS)
            < u32::from(luna_shader::emit::sites::RTAS_VIEWS)
        {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(
                kind,
                "host value: a shader reads one this build does not know, it reads 0"
            );
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    pub(super) fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    pub(super) fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// The bound view heap: the first bound heap that is not a sampler
    /// heap.
    pub(super) fn view_heap(&self) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
    }

    /// Sets a heap table's GPU address `gpu` as the root SRV at `param`,
    /// or, with none, says `msg` once (under `once`) and falls back to
    /// the buffer of zeros. False if there is nothing to bind.
    pub(super) fn set_heap_srv(
        &mut self,
        list: &HostList,
        compute: bool,
        param: u32,
        gpu: Option<u64>,
        once: &std::sync::Once,
        msg: &'static str,
    ) -> bool {
        match gpu {
            // SAFETY: an open list; the table lives as long as the heap
            // the list holds.
            Some(gpu) => unsafe {
                self.sent.set(list, compute, param, Arg::Srv, gpu);
                true
            },
            None => {
                once.call_once(|| tracing::warn!("{msg}"));
                root_at(&mut self.sent, list, Arg::Srv, None, param, compute)
            }
        }
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    pub(super) fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// The bound pipeline's host pipeline, from this state's cache when
    /// the pending and its made generation still match
    /// (`crate::pipeline::pending_key`): one pointer compare and one
    /// generation load per draw instead of `ready`'s lock + Arc pair.
    /// A miss runs the usual `ready` path and refills the cache (holding
    /// the pending, so its pointer cannot be reused under a stale key,
    /// and deferring its eviction until this state clears).
    pub(super) fn cached_host_pipeline(
        &mut self,
    ) -> Option<std::sync::Arc<crate::pipeline::host::HostPipeline>> {
        let this = self.pipeline as This;
        let (ptr, generation) = crate::pipeline::pending_key(this)?;
        let cache = &self.pipeline_cache;
        if let (Some(pending), Some(host)) = (&cache.pending, &cache.host)
            && std::sync::Arc::as_ptr(pending) as usize == ptr
            && cache.generation == generation
        {
            return Some(host.clone());
        }
        let host = crate::pipeline::host_pipeline(this)?;
        self.pipeline_cache.pending = crate::pipeline::pending_arc(this);
        self.pipeline_cache.generation = generation;
        self.pipeline_cache.host = Some(host.clone());
        Some(host)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    pub(super) fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = self.cached_host_pipeline() else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(
                mesh,
                "draw: a draw or mesh dispatch with another kind of pipeline is dropped"
            );
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("rectangle pipeline: drawn with another topology");
        }
        let p = self.quad_pipeline(p);
        if !self.bind(list, &p, false) {
            return false;
        }
        if rt_unbound(p.rts, self.bound_rtvs, self.bound_real, self.bound_formats) {
            static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                let num = p.rts.0.min(8) as usize;
                tracing::warn!(
                    pipeline = %p.name,
                    targets_set = self.targets_set,
                    target_views = self.target_views.len(),
                    bound = self.bound_rtvs,
                    bound_real = ?&self.bound_real[..num],
                    bound_formats = ?&self.bound_formats[..num],
                    declared = ?&p.rts.1[..num],
                    depth = self.depth != 0,
                    "draw: dropped, its pipeline declares a render target that is not bound"
                );
            }
            return false;
        }
        if dsv_unbound(p.dsv_format, self.bound_dsv_real, self.bound_dsv_format) {
            // The depth analogue of the render-target guard above: a
            // pipeline declaring a depth format drawing against a null
            // (or guarded-out, or other-format) depth view removes the
            // device.
            static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                tracing::warn!(
                    pipeline = %p.name,
                    declared = p.dsv_format,
                    bound_real = self.bound_dsv_real,
                    bound_format = self.bound_dsv_format,
                    depth_set = self.depth != 0,
                    "draw: dropped, its pipeline declares a depth target that is not bound"
                );
            }
            return false;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            return false;
        }
        self.targets_used(list);
        #[cfg(feature = "diagnostics")]
        {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    pub(super) fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        let l = &list.list;
        // Before the finds: a change they do not see moves the count after.
        let at = (
            list.refresh_key(),
            crate::descriptor::stage::seq(),
            crate::frame::current(),
        );
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted.
        for (index, shadow, address, len) in &self.input_copies {
            let (stands, who) = if *index {
                (indexed && index_stands, Who::Index)
            } else {
                (vertex_stands, Who::Vertex)
            };
            if stands {
                shadow.used_by(list, *address, *len, Ask::sized(who, *len));
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            self.input_copies.retain(|c| c.0);
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Vertex)
                else {
                    whole = false;
                    continue;
                };
                let len = u64::from(v.size).min(shadow.left(v.address));
                if len == 0 {
                    whole = false;
                    continue;
                }
                shadow.refresh(list, v.address, len, Ask::sized(Who::Vertex, len));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: len as u32,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow, v.address, len));
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            if !whole {
                // A slot the layout reads has no host copy: drawing with
                // a zero view faults at execution; drop like the index
                // path below (the next draw asks again).
                return false;
            }
            self.input_vertex = Some(vertex_key);
        }
        if !index_stands {
            self.input_index = None;
            self.input_copies.retain(|c| !c.0);
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            let len = u64::from(v.size).min(shadow.left(v.address));
            if len == 0 {
                return record_guard_drop(
                    GuardDrop::IndexLenZero,
                    "draw: dropped, clamped index buffer length is 0",
                );
            }
            if !matches!(v.format, 42 | 57) {
                // R32_UINT / R16_UINT are the only index formats the host
                // takes; any other value removes the device at the draw.
                once!(
                    format = v.format,
                    "draw: dropped, index buffer format is not R16_UINT or R32_UINT"
                );
                return false;
            }
            shadow.refresh(list, v.address, len, Ask::sized(Who::Index, len));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: len as u32,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            self.input_copies.push((true, shadow, v.address, len));
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    pub(super) fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    pub(super) fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else {
                continue;
            };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// Whether the device is already gone, said once at `stage` with the
    /// trail and the debug queue drained: the poll that localises a
    /// removal discovered at bind time to the stage recording then.
    pub(super) fn removed_at(&self, stage: RemovedStage, list: &HostList) -> bool {
        let Some(why) = crate::descriptor::host::device_removed() else {
            return false;
        };
        // Latched per stage: one stage's first victim must not silence the
        // culprit stage's own poll on another thread.
        static SAID: [std::sync::atomic::AtomicBool; 3] =
            [const { std::sync::atomic::AtomicBool::new(false) }; 3];
        let slot = stage as usize;
        if !SAID[slot].swap(true, Ordering::Relaxed) {
            tracing::error!(
                why,
                stage = stage.name(),
                list = list.id(),
                "draw bind: device already removed"
            );
            crate::host::log_removal_context();
            if let Some(host) = crate::host::host() {
                let _ = host.log_messages();
            }
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _zone = luna_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // Discriminator poll at entry: removal already visible here names
        // the previous draw/dispatch (or another thread), not this bind.
        if self.removed_at(RemovedStage::BindEntry, list) {
            return false;
        }
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if list.pass_state_left() {
            self.set_again(list);
        }
        // Trackers are the previous list's until keyed to this one: a
        // fresh list has nothing set, whatever a recycled state carried.
        let lid = list.id();
        if self.kept_list_id != lid {
            self.kept_list_id = lid;
            self.kept_psos.clear();
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.host_heaps = [0; 2];
        }
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, p.pso.as_raw() as u64, || {
                crate::cardzones::pipeline(p)
            });
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
        let l = &list.list;
        CAST_USE.with_borrow_mut(CastUse::clear);
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if !self.sync_heaps(list) {
            return false;
        }
        let root = p.root.as_raw() as usize;
        self.bind_root_if_changed(compute, root, || {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
        });
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        let pso_raw = p.pso.as_raw() as usize;
        if self.host_pipeline != pso_raw {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = pso_raw;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list;
            // keep each (pso, root) pair at most once per host list id
            // (keyed at bind entry).
            if self.kept_psos.insert((pso_raw, root)) {
                list.keep_pair(&p.pso, &p.root);
            }
        }
        for (stage_idx, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            let plan = &stage.plan;
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(&stage.shader.hash);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds.
            if plan.memory && !plan.structures {
                crate::rt::walks_unbuilt(&stage.shader.hash);
            }
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let mut made = std::mem::take(&mut self.scratch.made);
            made.clear();
            let list_view = if plan.lists {
                match self.table_lists(list, t, plan, compute, stage_idx, &mut made) {
                    Some(view) => Some(view),
                    None => {
                        made.clear();
                        made.push((0, u32::MAX));
                        None
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(
                        crate::descriptor::host::drawstat::LIST_NONE,
                        1,
                    );
                }
                self.sampler_tables(list, &plan.table_used, compute);
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!(
                    "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or \
                     no free slot)"
                );
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = t.stores;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!(
                        "draw: dropped, its shader reads title memory by address and no view heap holds its views"
                    );
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let mut values = std::mem::take(&mut self.scratch.values);
                values.clear();
                values.resize(dwords as usize, 0);
                for u in &t.host.user_data {
                    if u.root == RootType::Other(luna_shader::emit::USER_VIEW_BIAS) {
                        let roots = if compute {
                            &self.compute
                        } else {
                            &self.graphics
                        };
                        values[u.index as usize] =
                            view_bias(roots, &self.upload_blocks, u.slot, |a| {
                                self.memo.find(a, 1, Asker::ViewBias)
                            });
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let listed = if u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match listed {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, &values) };
                self.scratch.values = values;
            }
            self.scratch.made = made;
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; luna_shader::emit::sites::RTAS_VIEWS as usize];
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == luna_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                        }
                        continue;
                    }
                    if srv && luna_shader::emit::sites::is_rtas_slot(slot) {
                        // Ours: the host top level of the structure view the shader's
                        // query traces (`crate::rt`).
                        let k = u32::from(slot - luna_shader::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize].and_then(|(slot, dword)| {
                            self.structure_view_address(compute, slot, dword)
                        });
                        let Some((gpu, array)) =
                            crate::rt::structure(list, title, &stage.shader.hash, k)
                        else {
                            return false;
                        };
                        // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the structure lives while the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        continue;
                    }
                    if srv && slot == luna_shader::emit::SLOT_TABLES {
                        // Ours: the stage's table lists, a one-view table of
                        // the scratch chunk that holds them.
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the slot is in the bound
                            // view heap and the list holds the chunk.
                            unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                        }
                        continue;
                    }
                    if srv && luna_shader::emit::is_direct_constant_slot(slot) {
                        // Ours: the constants of a table's constant view the shader reads at
                        // fixed offsets (`luna_shader::emit::DirectConstant`); none, the buffer
                        // of zeros, for the null view or no view.
                        let gpu = plan
                            .direct
                            .iter()
                            .find(|d| d.root_slot == slot)
                            .and_then(|&d| self.direct_constants(list, compute, d));
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                            return false;
                        }
                        continue;
                    }
                    if srv && slot == luna_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        static ONCE_STRIDES: std::sync::Once = std::sync::Once::new();
                        let gpu = self.heap_buffers(list);
                        if !self.set_heap_srv(
                            list,
                            compute,
                            param,
                            gpu,
                            &ONCE_STRIDES,
                            "view heap: a shader picks buffers from one that is not set",
                        ) {
                            return false;
                        }
                        continue;
                    }
                    if srv && slot == luna_shader::emit::SLOT_VIEW_ADDR {
                        // Ours, not the title's: the title address each
                        // buffer view of the bound view heap names, which
                        // a shader reads as descriptor dwords it rebuilds
                        // an address from (`SLOT_VIEW_ADDR`).
                        static ONCE_VIEW_ADDR: std::sync::Once = std::sync::Once::new();
                        let gpu = self.view_addrs(list);
                        if !self.set_heap_srv(
                            list,
                            compute,
                            param,
                            gpu,
                            &ONCE_VIEW_ADDR,
                            "view heap: a shader reads view addresses through one that is not set",
                        ) {
                            return false;
                        }
                        continue;
                    }
                    if srv && slot == luna_shader::emit::SLOT_SHIFTS {
                        // Ours, not the title's: the bytes each raw buffer
                        // view of the bound view heap begins before the
                        // title's view, which the shader adds to its offsets.
                        static ONCE_SHIFTS: std::sync::Once = std::sync::Once::new();
                        let gpu = self.view_shifts(list);
                        if !self.set_heap_srv(
                            list,
                            compute,
                            param,
                            gpu,
                            &ONCE_SHIFTS,
                            "view heap: a shader reads buffers through one that is not set",
                        ) {
                            return false;
                        }
                        continue;
                    }
                    let Some(&Root::View(address, size)) =
                        self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "root view: a shader reads one the title did not set");
                        // A root view left unset is undefined: zeros.
                        let kind = if srv { Arg::Srv } else { Arg::Cbv };
                        if !root_at(&mut self.sent, list, kind, None, param, compute) {
                            return false;
                        }
                        continue;
                    };
                    if srv {
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::clear();
                        // The shader adds the bytes a raw view begins early by.
                        let gpu = self.root_srv(list, address, size, plan.biased(slot));
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                            return false;
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                        continue;
                    }
                    // A constant buffer view inside a block the list handed
                    // out: the block's bytes (on 256 bytes of it only).
                    let block = self
                        .upload_view(list, address)
                        .map(|(_, _, gpu, _)| gpu)
                        .filter(|gpu| gpu % 256 == 0);
                    let gpu = block.or_else(|| root_view(list, &mut self.memo, address, size));
                    if !root_at(&mut self.sent, list, Arg::Cbv, gpu, param, compute) {
                        return false;
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    // Ours: the positions' pool, or the instance array of the top level bound
                    // to structure view k (`crate::rt`; a replacement that declares positions).
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        once!(
                            slot,
                            "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)"
                        );
                        return false;
                    };
                    // SAFETY: an open list; the pool lives as long as the process, the array
                    // while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == luna_shader::emit::sites::SLOT_RT_COUNTS {
                    // Ours: comparison mode's counters (`crate::rt`).
                    let Some(gpu) = crate::rt::counters() else {
                        return false;
                    };
                    // SAFETY: an open list; the buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == luna_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(
                            slot,
                            "root view: a shader writes through one the title did not set"
                        );
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                crate::nullviews::clear();
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
            }
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(&p.name);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    pub(super) fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |a: u64| {
            let s = crate::descriptor::host::find_in_list(a, 1)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                once!("root UAV: of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0), 0);
        // The hit path re-looks-up its cached shadow for `ready` below
        // (scoped borrow) instead of cloning its Arc per bind.
        let hit = self.root_uav_slots.get(&key).map(|s| s.index);
        // A slot that found no copy stays null until the stage sequence
        // moves; then one retry find may recreate it (cached-present slots
        // are never recreated: their cast/tails were recorded that way).
        let seq_now = crate::descriptor::stage::seq();
        let stale_none = address.is_some()
            && self
                .root_uav_slots
                .get(&key)
                .is_some_and(|s| s.shadow.is_none() && s.seq != seq_now);
        let (index, shadow) = match hit {
            Some(index) if !stale_none => (index, None),
            _ => {
                let seq_before = seq_now;
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                if let Some(index) = hit
                    && !root_uav_retry(false, seq_now, seq_before, shadow.is_some())
                {
                    // Still no copy: remember this sequence on the cached
                    // slot so the retry does not run again until it moves.
                    if let Some(slot) = self.root_uav_slots.get_mut(&key) {
                        slot.seq = seq_before;
                    }
                    (index, None)
                } else {
                    let Some(index) = host.dynamic(1) else {
                        return false;
                    };
                    #[cfg(feature = "diagnostics")]
                    crate::descriptor::host::drawstat::add(
                        crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS,
                        1,
                    );
                    self.dynamic.push((key.0, index, 1));
                    if let Some((a, s)) = &shadow {
                        let offset = s.gpu_offset(*a);
                        // Raw views start on 16 bytes: from the 16 bytes
                        // below, and the shader adds the rest to its offsets
                        // (`luna_shader::emit::USER_VIEW_BIAS`).
                        let bias = offset & 15;
                        let len = s.left(*a);
                        host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                    }
                    if shadow.is_none() {
                        host.null_raw_uav_at(index);
                        #[cfg(feature = "diagnostics")]
                        if let Some(a) = address {
                            use crate::descriptor::host::buffer_null as w;
                            crate::nullviews::path(crate::nullviews::PATH_ROOT);
                            crate::nullviews::made_null(if crate::shadow::find(a, 1).is_some() {
                                w::NOT_WRITABLE
                            } else {
                                w::NO_COPY
                            });
                        }
                    }
                    self.root_uav_slots.insert(
                        key,
                        RootSlot {
                            index,
                            shadow: shadow.as_ref().map(|(_, s)| s.clone()),
                            seq: seq_before,
                        },
                    );
                    (index, shadow)
                }
            }
        };
        if let Some((a, s)) = shadow.as_ref().map(|(a, s)| (*a, s)) {
            ready(a, s);
        } else if let Some(a) = address
            && let Some(s) = self
                .root_uav_slots
                .get(&key)
                .and_then(|s| s.shadow.as_ref())
        {
            ready(a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// Where root SRV `d` of a stage reads its table's constant entry
    /// (`luna_shader::emit::DirectConstant`): the bytes a table's list would
    /// read there ([`direct_bytes`], [`table_constants`]), `d.end` bytes
    /// readable, found once per host list refresh epoch ([`DirectMemo`]); none (the buffer of
    /// zeros) for no view, the null view, a view of no buffer, or no memory for
    /// the bytes (said once).
    pub(super) fn direct_constants(
        &mut self,
        list: &HostList,
        compute: bool,
        d: luna_shader::emit::DirectConstant,
    ) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(d.table_param))
        else {
            return None;
        };
        // The entry as a table's list finds it (`stage_lists`, `list_entry`): in the bound
        // view heap, before its end.
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        let host = heap.host()?;
        heap.index(table)?;
        if d.entry >= entries_in(heap, table) {
            return None;
        }
        let view = crate::descriptor::view(table + u64::from(d.entry) * 32)?;
        // Diagnostics: another view's record at an entry read as constants (`list_entry`).
        #[cfg(feature = "diagnostics")]
        drawstat::add(
            drawstat::CONSTANTS_OTHER_RECORD,
            u64::from(!matches!(view, View::Constant(..))),
        );
        let Some((address, size)) = direct_bytes(&view, d.end) else {
            once!(
                "table constant view: its root SRV's entry holds a view of no buffer, it reads zeros"
            );
            return None;
        };
        if address == 0 || size == 0 {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_NULL, 1);
            return None;
        }
        let key = (address, size, d.end);
        // Captured before resolution: a heap swap or copy during the find
        // moves the epoch after capture, so `get` clears and `put` drops.
        let rk = list.refresh_key();
        let epoch = (rk.0, rk.1, crate::descriptor::stage::seq(), self.heaps[0]);
        if let Some(gpu) = self.direct.get(epoch, key) {
            return gpu;
        }
        let at = table_constants(list, host, &mut self.memo, address, size);
        // A point-in-list snapshot (card copy or piece system copy) is of the bytes where
        // the list stands: the list's shaders or copies may write them before another bind.
        let keep = !matches!(at, Some(Constants::Copied(..)));
        let gpu = at.and_then(|at| self.direct_place(list, d, at, address, size));
        if gpu.is_none() {
            once!("table constant view: no memory for its root SRV's bytes, it reads zeros");
        }
        if keep {
            self.direct.put(epoch, key, gpu);
        }
        gpu
    }

    /// [`Self::direct_constants`]'s place of `size` bytes at `address`, read at `at`.
    pub(super) fn direct_place(
        &mut self,
        list: &HostList,
        d: luna_shader::emit::DirectConstant,
        at: Constants,
        address: u64,
        size: u32,
    ) -> Option<u64> {
        let (width, gpu, offset, filled) = match at {
            Constants::InHeap(units) => {
                #[cfg(feature = "diagnostics")]
                {
                    list.heap_constants(address, size, self.pipeline);
                    // As a list's heap view entry is (`crate::constcheck::read_past`).
                    let pipeline = self.pipeline;
                    crate::constcheck::read_past(
                        (pipeline, d.table_param, d.entry * 8),
                        address,
                        size,
                        d.end,
                        0,
                        || {
                            crate::pipeline::host_pipeline(pipeline as This)
                                .and_then(|p| {
                                    p.stages
                                        .iter()
                                        .find(|s| s.plan.direct.contains(&d))
                                        .map(|s| s.shader.hash.to_string())
                                })
                                .unwrap_or_else(|| "?".to_owned())
                        },
                    );
                }
                // (The heap view is a raw view of the card buffer from its start.)
                let fed = crate::heapfeed::copy_holding(address, u64::from(size))?;
                (
                    fed.room(fed.span().0),
                    fed.gpu_base(),
                    u64::from(units) * 16,
                    None,
                )
            }
            Constants::At(buffer, offset, card) => {
                // SAFETY: a live buffer.
                let (width, gpu) =
                    unsafe { (buffer.GetDesc().Width, buffer.GetGPUVirtualAddress()) };
                (width, gpu, offset, (!card).then_some(size))
            }
            Constants::Copied(buffer, offset) => {
                // SAFETY: a live buffer.
                let (width, gpu) =
                    unsafe { (buffer.GetDesc().Width, buffer.GetGPUVirtualAddress()) };
                (width, gpu, offset, None)
            }
        };
        let end = u64::from(d.end);
        if end <= constants_in_place(width, offset, filled) {
            return Some(gpu + offset);
        }
        // Read past those: its bytes, then zeros, in the list's scratch memory, filled from
        // title memory as `table_constants` fills at the last (bytes on the card come here
        // only past their buffer's end).
        // shortcut: the bytes between the view's size and its 256-byte rounding read zeros
        // here, the buffer's bytes in a list; fill them too if a title is found to read there.
        once!(
            "table constant view: its root SRV is read past what a list read in place, it is copied"
        );
        let (gpu, to) = list.scratch(end)?;
        // SAFETY: `end` bytes of the list's scratch memory, which it holds until its reset.
        unsafe { std::ptr::write_bytes(to, 0, end as usize) };
        list.defer_fill(
            to,
            address as *const u8,
            u64::from(size).min(end) as usize,
            crate::host::StepFrom::FillTable,
        );
        Some(gpu)
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`luna_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    pub(super) fn root_srv(
        &mut self,
        list: &HostList,
        address: u64,
        size: u64,
        biased: bool,
    ) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some((_, offset, gpu, _)) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find(address, 1, Asker::RootSrv) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            refresh_root_srv(list, &s, address, size, s.left(address));
            (s.gpu(address), s.gpu_offset(address))
        };
        match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(
                    address = format_args!("{address:#x}"),
                    "root SRV: not on 16 bytes, it reads zeros"
                );
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        }
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`luna_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    pub(super) fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        self.heap_table(
            list,
            1,
            |host| host.shifts_gpu(),
            |host| host.shifts_buffer(),
            "view heap shifts table moved for the same heaps",
        )
    }

    /// The GPU address of the bound view heap's table at `heap_tables[idx]`
    /// held by `list`, from `gpu_fn` of its host heap, its buffer from
    /// `buffer_fn` (kept for the list, once per list); cached under
    /// `(list, heaps)` in that entry.
    pub(super) fn heap_table(
        &mut self,
        list: &HostList,
        idx: usize,
        gpu_fn: impl FnOnce(&crate::descriptor::host::HostHeap) -> Option<u64>,
        buffer_fn: impl FnOnce(&crate::descriptor::host::HostHeap) -> Option<&ID3D12Resource>,
        moved_msg: &'static str,
    ) -> Option<u64> {
        let id = list.id();
        if let Some(gpu) = heap_table_hit(&self.heap_tables[idx], id, self.heaps) {
            return Some(gpu);
        }
        let heap = self.view_heap()?;
        let host = heap.host()?;
        let gpu = gpu_fn(host)?;
        debug_assert!(
            self.heap_tables[idx].1 != self.heaps || self.heap_tables[idx].2 == gpu,
            "{moved_msg}"
        );
        self.heap_tables[idx] = (id, self.heaps, gpu);
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = buffer_fn(host)
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that reads buffer descriptors' address dwords
    /// (`luna_shader::emit::SLOT_VIEW_ADDR`): the GPU address of the
    /// bound view heap's table of view title addresses by host slot,
    /// held by `list`. Cached like [`Self::view_shifts`].
    pub(super) fn view_addrs(&mut self, list: &HostList) -> Option<u64> {
        self.heap_table(
            list,
            2,
            |host| host.view_addrs_gpu(),
            |host| host.view_addrs_buffer(),
            "view heap addrs table moved for the same heaps",
        )
    }
}
