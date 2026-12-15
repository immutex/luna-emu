use super::plane::*;
use super::*;

/// `HostList::prelude`'s reused barrier/chunk scratch, cleared per
/// call. Thread-local: preludes are recorded on the submitting thread.
#[derive(Default)]
struct PreludeScratch {
    uav_sources: Vec<D3D12_RESOURCE_BARRIER>,
    seen_src: crate::host::FastSet<usize>,
    chunks: Vec<ID3D12Resource>,
    seen_chunks: crate::host::FastSet<usize>,
    read: Vec<D3D12_RESOURCE_BARRIER>,
}

thread_local! {
    static PRELUDE_SCRATCH: std::cell::RefCell<PreludeScratch> =
        std::cell::RefCell::new(PreludeScratch::default());
}

impl HostList {
    /// A command of the title's about to be recorded uses title texture
    /// `resource`, host copy `copy`, in a way that needs legacy state
    /// `wanted` (a target, a depth target read or written, a shader's read
    /// or unordered access, a copy's or resolve's side). The list records
    /// no layout change for it: the title's barriers have the texture in a
    /// layout that holds the use (`crate::barriers`; diagnostics count a
    /// use they do not, `crate::barriers::used`). Noted: that the list
    /// names the texture and whether it writes it ([`Touch`]), and a write
    /// for the copy back (`crate::copyback`). A texture of the layer's own
    /// (an object at a loaded handle) is moved for the use
    /// ([`HostList::own_use`]).
    ///
    /// Whether the use is another than the list's last of the texture: a
    /// write after a read or another write, a read after a write, or the
    /// first ([`Named::last`]).
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uses(
        &self,
        resource: crate::object::This,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> bool {
        let legal = legal_for(copy.flags(), wanted);
        if copy.rest().is_some() {
            self.own_use(copy, wanted);
        }
        // A draw into the phone-camera photo target writes it even where
        // the texture's bind flags do not name render-target use: its shape
        // identifies it, as on the console (`crate::copyback`).
        const RENDER_TARGET: u32 = 0x4;
        let target = wanted & RENDER_TARGET != 0;
        let written = crate::copyback::writes(legal);
        let photo = (target || written)
            && copy.photo_shaped()
            && crate::copyback::render_target_wanted(resource);
        let phone_photo = target && photo;
        if phone_photo {
            crate::copyback::buffers::note_phone_photo(resource, copy);
        }
        if written || phone_photo {
            // A write of the photo target is said by its address while the
            // resource is live: the submission that carries it is found by
            // that address later (`crate::copyback::photo_written`).
            if photo {
                crate::copyback::buffers::note_photo_write(resource as usize);
            }
            self.deferred()
                .wrote
                .entry(resource as usize)
                .or_insert_with(|| copy.clone());
            // Diagnostics: a GPU writer of a texture whose lock writes go
            // into its host copy (`crate::texevents` `lock_written`).
            #[cfg(feature = "diagnostics")]
            copy.note_list_write();
        }
        // (By what the title asks: unordered access to a depth texture,
        // which its host copy's flags do not allow, writes its twin.)
        let write = wanted & WRITE_STATES != 0;
        let class = use_class(wanted);
        let (before, _new) = {
            let mut named = self.named.lock_or_poison();
            let n = named
                .entry(std::sync::Arc::as_ptr(copy) as usize)
                .or_insert_with(|| Named::of(copy));
            let before = std::mem::replace(&mut n.last, class);
            if before != class {
                n.seen = 0;
            }
            let new = n.seen & wanted != wanted || wanted == 0 && before != class;
            n.seen |= wanted;
            n.write |= write;
            n.touched_whole = true;
            self.sparse_flags
                .fetch_or(LIST_SPARSE_NAMED, Ordering::Release);
            (before, new)
        };
        // Diagnostics: what the title's barriers say of the texture where
        // the use stands. (Unordered access asked of a depth texture is
        // its twin's: the title has the texture in that layout all the
        // same.)
        #[cfg(feature = "diagnostics")]
        if _new && copy.rest().is_none() {
            const UNORDERED_ACCESS: u32 = 0x8;
            let needed = if wanted == UNORDERED_ACCESS {
                wanted
            } else {
                legal
            };
            crate::barriers::used(
                self,
                resource as usize,
                needed,
                std::panic::Location::caller(),
            );
        }
        if before == class {
            return false;
        }
        self.uses_changed.fetch_add(1, Ordering::Relaxed);
        // (A texture the list names first has no draw of the list that
        // made it readable.)
        if write && before != 0 {
            self.texture_writes.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// How often a texture the list names went from another use to one
    /// that writes it (a target, unordered access, a copy or resolve
    /// destination, a clear): while it and [`HostList::id`] stand, what a
    /// draw did to make a texture readable for its shaders still holds
    /// (`crate::draw`'s `Seen`).
    pub(crate) fn texture_writes(&self) -> u64 {
        self.texture_writes.load(Ordering::Relaxed)
    }

    /// The list's last use of `copy` ([`HostList::uses`]), if it has one:
    /// for the diagnostics that read a texture inside the list.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn last_use(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
    ) -> Option<u32> {
        let named = self.named.lock_or_poison();
        named
            .get(&(std::sync::Arc::as_ptr(copy) as usize))
            .map(|n| n.last)
            .filter(|&last| last != 0)
    }

    /// The list's number and how often the last use of a texture it names
    /// changed since: while the key is the same, the last use noted of
    /// every texture is the one noted when the key was read.
    pub(crate) fn uses_key(&self) -> (u64, u64) {
        (self.id(), self.uses_changed.load(Ordering::Relaxed))
    }

    /// A barrier recorded on this list took a texture to `UNDEFINED`
    /// (`SyncAfter = NONE`): submissions split after this list, so no
    /// access follows it in the same `ExecuteCommandLists` scope
    /// (enhanced-barrier ID 1417).
    pub(crate) fn mark_discarded(&self) {
        self.discarded.store(true, Ordering::Release);
    }

    /// Whether [`HostList::mark_discarded`] was called for this recording.
    pub(crate) fn discarded(&self) -> bool {
        self.discarded.load(Ordering::Acquire)
    }

    /// Records that a title barrier on this list entered pooled (`poolheap`)
    /// texture `span` from `LAYOUT_UNDEFINED` with `SYNC_NONE`.
    pub(crate) fn note_entered_pooled_unsynced(
        &self,
        span: &std::sync::Arc<crate::resource::PoolSpan>,
    ) {
        let mut entered = self.entered_pooled.lock_or_poison();
        if !entered.iter().any(|s| std::sync::Arc::ptr_eq(s, span)) {
            entered.push(std::sync::Arc::clone(span));
        }
        self.entered_pooled_unsynced.store(true, Ordering::Release);
    }

    /// Clones the pooled spans entered unsynchronized on this list, avoiding
    /// the mutex completely when none were recorded.
    pub(in crate::host) fn entered_pooled_spans(
        &self,
    ) -> Vec<std::sync::Arc<crate::resource::PoolSpan>> {
        if !self.entered_pooled_unsynced.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.entered_pooled.lock_or_poison().clone()
    }

    /// Records a whole-texture command/barrier access on `copy` for
    /// discard-split precision without altering `Named::last`/`write` or
    /// `uses_changed` (used by `DiscardStep::Barriers` and `hudless::before_target_draw`).
    pub(crate) fn note_texture_touch(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) {
        let mut named = self.named.lock_or_poison();
        named
            .entry(std::sync::Arc::as_ptr(copy) as usize)
            .or_insert_with(|| Named::of(copy))
            .touched_whole = true;
        self.sparse_flags
            .fetch_or(LIST_SPARSE_NAMED, Ordering::Release);
    }

    /// A barrier of the title's just read for this list leaves the
    /// subresources `sub` of host texture `copy` in host layout `layout`
    /// (`crate::barriers` `title_groups`); `written`: the title writes
    /// the texture in the layout the entry goes to. Kept for the list's
    /// submission ([`HostList::layouts_submitted`]); the list names the
    /// texture for the order between the host queues ([`Touch`]), as
    /// written where the entry says so.
    pub(crate) fn stated(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        sub: [u32; 6],
        layout: u32,
        written: bool,
    ) {
        if layout == crate::barriers::LAYOUT_UNDEFINED {
            self.mark_discarded();
        }
        {
            let mut named = self.named.lock_or_poison();
            named
                .entry(std::sync::Arc::as_ptr(copy) as usize)
                .or_insert_with(|| Named::of(copy))
                .write |= written;
        }
        self.entries
            .lock_or_poison()
            .push((copy.clone(), sub, layout));
        self.sparse_flags
            .fetch_or(LIST_SPARSE_NAMED | LIST_SPARSE_ENTRIES, Ordering::Release);
    }

    /// [`stated`] for a whole barrier's entries at once: one named-lock
    /// pass and one entries-lock pass for all of them (title barriers
    /// carry hundreds of entries a frame).
    pub(crate) fn stated_many(
        &self,
        items: impl Iterator<
            Item = (
                std::sync::Arc<crate::resource::HostTexture>,
                [u32; 6],
                u32,
                bool,
            ),
        >,
    ) {
        let items: Vec<_> = items.collect();
        if items.is_empty() {
            return;
        }
        if items
            .iter()
            .any(|&(_, _, layout, _)| layout == crate::barriers::LAYOUT_UNDEFINED)
        {
            self.mark_discarded();
        }
        {
            let mut named = self.named.lock_or_poison();
            for (copy, _, _, written) in &items {
                named
                    .entry(std::sync::Arc::as_ptr(copy) as usize)
                    .or_insert_with(|| Named::of(copy))
                    .write |= *written;
            }
        }
        self.entries.lock_or_poison().extend(
            items
                .into_iter()
                .map(|(copy, sub, layout, _)| (copy, sub, layout)),
        );
        self.sparse_flags
            .fetch_or(LIST_SPARSE_NAMED | LIST_SPARSE_ENTRIES, Ordering::Release);
    }

    /// The list is submitted, in the title's order: its textures are in
    /// the layouts its barriers leave them in
    /// (`crate::resource::HostTexture::stated`).
    pub(crate) fn layouts_submitted(&self) {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_ENTRIES == 0 {
            return;
        }
        for (copy, sub, layout) in self.entries.lock_or_poison().iter() {
            copy.stated(*sub, *layout);
        }
    }

    /// [`layouts_submitted`], plus per-run discard/access facts for precise
    /// submission splitting (`host::submit::group_ends`) under the same
    /// `entries` lock hold. Only called when at least one run in the batch
    /// discarded a texture (zero overhead on normal batches).
    ///
    /// `discarded_keys` holds every texture key discarded by earlier runs in
    /// the same submission: only accesses to keys in `discarded_keys` can ever
    /// overlap `group_ends`'s `pending` map, avoiding O(N²) `accesses` scans
    /// and full `named` traversals over textures never discarded in this batch.
    pub(in crate::host) fn layouts_submitted_with_scope(
        &self,
        discarded_keys: &FastSet<usize>,
        discards: &mut Vec<(usize, super::submit::SubSet)>,
        discard_pools: &mut Vec<std::sync::Arc<crate::resource::PoolSpan>>,
        accesses: &mut Vec<(usize, super::submit::SubSet)>,
    ) -> bool {
        let mut found_discard = false;
        let check_accesses = !discarded_keys.is_empty();
        let sparse = self.sparse_flags.load(Ordering::Acquire);
        if sparse & LIST_SPARSE_ENTRIES != 0 {
            let entries = self.entries.lock_or_poison();
            for (copy, sub, layout) in entries.iter() {
                copy.stated(*sub, *layout);
                let is_discard = *layout == crate::barriers::LAYOUT_UNDEFINED;
                let key = std::sync::Arc::as_ptr(copy) as usize;
                let is_access = check_accesses && discarded_keys.contains(&key);
                if !is_discard && !is_access {
                    continue;
                }
                let set = super::submit::SubSet::from_range(copy.shape(), *sub);
                if is_discard {
                    found_discard = true;
                    if let Some(span) = copy.pool_span()
                        && !discard_pools
                            .iter()
                            .any(|s| std::sync::Arc::ptr_eq(s, span))
                    {
                        discard_pools.push(std::sync::Arc::clone(span));
                    }
                    super::submit::push_scope_set(discards, key, set);
                }
                if is_access {
                    super::submit::push_scope_set(accesses, key, set);
                }
            }
        }
        if check_accesses && sparse & LIST_SPARSE_NAMED != 0 {
            let named = self.named.lock_or_poison();
            if discarded_keys.len() <= named.len() {
                for &key in discarded_keys {
                    if named.get(&key).is_some_and(|entry| entry.touched_whole) {
                        super::submit::push_scope_set(accesses, key, super::submit::SubSet::Whole);
                    }
                }
            } else {
                for (&key, entry) in named.iter() {
                    if entry.touched_whole && discarded_keys.contains(&key) {
                        super::submit::push_scope_set(accesses, key, super::submit::SubSet::Whole);
                    }
                }
            }
        }
        // Defensive fallback: if `mark_discarded()` was set without a matching
        // `LAYOUT_UNDEFINED` entry in `entries`, treat as conservative any-discard.
        self.discarded() && !found_discard
    }

    /// The host layout `copy` is in at this point of the list's recording:
    /// the layouts the lists submitted so far left it in
    /// ([`crate::resource::HostTexture::layouts`]) with this list's own
    /// barrier entries of it applied in order. Only a texture of one
    /// subresource (a presented frame's): `None` for any other.
    pub(crate) fn layout_now(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
    ) -> Option<u32> {
        if copy.shape() != [1, 1, 1] {
            return None;
        }
        let mut layout = copy.first_layout()?;
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_ENTRIES != 0 {
            for (held, _sub, stated) in self.entries.lock_or_poison().iter() {
                if std::sync::Arc::ptr_eq(held, copy) {
                    layout = *stated;
                }
            }
        }
        Some(layout)
    }

    /// Current per-subresource layouts of `copy` at this point in the list's
    /// recording: submitted layouts with this list's barrier entries applied.
    pub(crate) fn layouts_now(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
    ) -> crate::resource::Layouts {
        let mut layouts = copy.snapshot_layouts();
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_ENTRIES != 0 {
            let shape = copy.shape();
            for (held, sub, stated) in self.entries.lock_or_poison().iter() {
                if std::sync::Arc::ptr_eq(held, copy) {
                    layouts.apply(shape, *sub, *stated);
                }
            }
        }
        layouts
    }

    /// The per-subresource host layouts of `copy` at this point inside a title
    /// command list, for bracketing a layer copy-read (e.g. `dlssfg::dispatched`
    /// or `texture::alias`) while keeping `LAYOUT_SHADER_RESOURCE` intact:
    /// 1. If this list already recorded barrier entries on `copy`, replay them
    ///    over `copy.layouts()` so the exact in-list subresource layout(s) are
    ///    returned.
    /// 2. Otherwise, if every submitted layout in `copy.layouts()` is already a
    ///    read layout (`is_read_layout`), use `copy.layouts()` directly (keeping
    ///    `LAYOUT_DIRECT_GENERIC_READ` / `LAYOUT_GENERIC_READ` / `LAYOUT_COMMON`
    ///    exact without unnecessary layout transitions).
    /// 3. Otherwise (an unsubmitted concurrent list transitioned `copy` from a
    ///    write layout to read), fall back to `WHOLE` in `fallback_layout`.
    pub(crate) fn layouts_for_read_copy(
        &self,
        copy: &crate::resource::HostTexture,
        fallback_layout: u32,
    ) -> Vec<([u32; 6], u32)> {
        let in_list: Vec<([u32; 6], u32)> =
            if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_ENTRIES != 0 {
                let entries = self.entries.lock_or_poison();
                entries
                    .iter()
                    .filter(|(held, _, _)| std::ptr::eq(std::sync::Arc::as_ptr(held), copy))
                    .map(|(_, sub, stated)| (*sub, *stated))
                    .collect()
            } else {
                Vec::new()
            };
        let needs_submitted =
            in_list.is_empty() || !(in_list[0].0[1] == 0 && in_list[0].0[0] == u32::MAX);
        let submitted = if needs_submitted {
            copy.layouts()
        } else {
            Vec::new()
        };
        resolve_layouts_for_read_copy(copy.shape(), &submitted, &in_list, fallback_layout)
    }

    /// A texture of the layer's own (`crate::resource::HostTexture::rest`)
    /// is about to be used in this list in a way that needs legacy state
    /// `wanted`: moved there from the state the list has it in, its resting
    /// state where that holds the use. [`HostList::own_back`] brings it
    /// back before the list closes, so every list finds it resting.
    pub(crate) fn own_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let Some(rest) = copy.rest() else { return };
        let wanted = legal_for(copy.flags(), wanted);
        let to = if wanted & !rest == 0 { rest } else { wanted };
        let from = {
            let mut away = self.away.lock_or_poison();
            let at = away
                .iter()
                .position(|(c, _)| std::sync::Arc::ptr_eq(c, copy));
            let from = at.map_or(rest, |at| away[at].1);
            match at {
                _ if from == to => return,
                Some(at) if to == rest => drop(away.swap_remove(at)),
                Some(at) => away[at].1 = to,
                None => {
                    away.push((copy.clone(), to));
                    self.has_away.store(true, Ordering::Relaxed);
                }
            }
            from
        };
        let barrier = transition(
            &copy.texture,
            D3D12_RESOURCE_STATES(from as i32),
            D3D12_RESOURCE_STATES(to as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// Before the close: every texture of the layer's own the list has out
    /// of its resting state goes back to it ([`HostList::own_use`]).
    pub(crate) fn own_back(&self) {
        if !self.has_away.swap(false, Ordering::Relaxed) {
            return;
        }
        let away = std::mem::take(&mut *self.away.lock_or_poison());
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = away
            .iter()
            .filter_map(|(copy, state)| {
                let rest = copy.rest()?;
                Some(transition(
                    &copy.texture,
                    D3D12_RESOURCE_STATES(*state as i32),
                    D3D12_RESOURCE_STATES(rest as i32),
                ))
            })
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live textures (`away`).
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// The list's commands name the twin of a depth texture (a view of it,
    /// a copy): held until the list is reset, whatever the title releases.
    pub(crate) fn holds_twin(&self, twin: &std::sync::Arc<crate::resource::Twin>) {
        self.twins
            .lock_or_poison()
            .entry(std::sync::Arc::as_ptr(twin) as usize)
            .or_insert_with(|| twin.clone());
        self.sparse_flags
            .fetch_or(LIST_SPARSE_TWINS, Ordering::Relaxed);
    }

    /// Records the copy of the subresources `sub` of depth texture `depth`
    /// into its colour twin (`colour`) or of the twin's into the depth
    /// texture, the depth texture in the common layout
    /// (`crate::barriers`); the twin from its resting state and back.
    /// False, counted and said once, for a range of a depth texture with a
    /// stencil plane: its planes' twins are copied whole.
    pub(crate) fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        if twin.through.is_some() && sub != crate::barriers::WHOLE {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_NOT, 1);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    ?sub,
                    "title barriers: one takes a range of a depth texture with a stencil plane into or out of \
                     unordered access; the planes' twins are copied whole, and this one is not (said once; counted)"
                );
            });
            return false;
        }
        self.holds_twin(twin);
        if !colour {
            let mut named = self.named.lock_or_poison();
            named
                .entry(std::sync::Arc::as_ptr(depth) as usize)
                .or_insert_with(|| Named::of(depth))
                .write = true;
            self.sparse_flags
                .fetch_or(LIST_SPARSE_NAMED, Ordering::Release);
        }
        crate::cardzones::own(self, "layer: depth textures and their twins");
        if twin.enhanced {
            let [to, back] = crate::barriers::around(
                &twin.colour.texture,
                crate::barriers::WHOLE,
                crate::barriers::LAYOUT_UNORDERED_ACCESS,
                if colour {
                    crate::barriers::ACCESS_COPY_DEST
                } else {
                    crate::barriers::ACCESS_COPY_SOURCE
                },
            );
            crate::barriers::record_textures(&self.list, &[to]);
            record_twin_copy(&self.list, depth, twin, sub, colour);
            crate::barriers::record_textures(&self.list, &[back]);
        } else {
            self.own_use(&twin.colour, if colour { COPY_DEST } else { COPY_SOURCE });
            record_twin_copy(&self.list, depth, twin, sub, colour);
            self.own_use(&twin.colour, UNORDERED_ACCESS);
        }
        true
    }

    /// Behind a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` into UNORDERED_ACCESS: its twin, which the
    /// shaders write and read from here, is given what the texture holds.
    pub(crate) fn twin_in(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        if self.twin_copy(depth, twin, sub, true) {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, 1);
        }
    }

    /// Ahead of a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` out of UNORDERED_ACCESS: the texture is
    /// given what the shaders wrote to its twin. A depth plane's twin is
    /// drawn into the plane by a pass ([`record_plane_pass`]), outside the
    /// title's occlusion queries, the whole texture taken to
    /// DEPTH_STENCIL_WRITE for it and back; the pass leaves the list with
    /// its own state, which the next draw or dispatch replaces with the
    /// title's before it sets anything ([`HostList::pass_state_left`]).
    pub(crate) fn twin_out(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        if !self.twin_copy(depth, twin, sub, false) {
            return;
        }
        {
            static TWIN_OUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if TWIN_OUTS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    sub = ?sub,
                    shape = ?depth.shape(),
                    "host list: twin depth plane pass runs (the next bind re-sets state)"
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::barriers::stats::add(crate::barriers::stats::TWINS_OUT, 1);
        let Some(plane) = &twin.plane else { return };
        crate::query::outside(self, || {
            let [write, back] = crate::barriers::depth_written(depth);
            if twin.enhanced {
                let [plane_to, plane_back] = crate::barriers::around(
                    &plane.texture,
                    crate::barriers::WHOLE,
                    crate::barriers::LAYOUT_UNORDERED_ACCESS,
                    crate::barriers::ACCESS_SHADER_RESOURCE,
                );
                crate::barriers::record_textures(&self.list, &[write, plane_to]);
                record_plane_pass(&self.list, &depth.texture, &plane.texture);
                crate::barriers::record_textures(&self.list, &[plane_back, back]);
            } else {
                crate::barriers::record_textures(&self.list, &[write]);
                self.own_use(plane, PIXEL_SHADER_RESOURCE);
                record_plane_pass(&self.list, &depth.texture, &plane.texture);
                self.own_use(plane, UNORDERED_ACCESS);
                crate::barriers::record_textures(&self.list, &[back]);
            }
        });
        self.pass_state.store(true, Ordering::Relaxed);
    }

    /// Before a draw or dispatch sets anything on the list: whether the
    /// list holds the state of the pass that draws a depth plane's twin
    /// into the plane ([`HostList::twin_out`]), which the caller replaces
    /// with the title's.
    pub(crate) fn pass_state_left(&self) -> bool {
        self.pass_state.load(Ordering::Relaxed) && self.pass_state.swap(false, Ordering::Relaxed)
    }

    /// At submission: the list that runs just before this one with the
    /// fills done on the card ([`fill_late`]), if it has any. What it
    /// reads goes into `noted`.
    pub(crate) fn prelude(&self, noted: &mut PreludeNotes) -> Option<ID3D12CommandList> {
        if self.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_CARD_FILLS == 0 {
            return None;
        }
        if self
            .sparse_flags
            .fetch_and(!LIST_SPARSE_CARD_FILLS, Ordering::Acquire)
            & LIST_SPARSE_CARD_FILLS
            == 0
        {
            return None;
        }
        let _zone = luna_tracy::zone!("list prelude");
        let fills = std::mem::take(&mut *self.card_fills.lock_or_poison());
        noted.read.extend(
            fills
                .iter()
                .map(|(_, _, shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize),
        );
        if fills.is_empty() {
            return None;
        }
        let Some(list) = self
            .prelude
            .get_or_init(|| host().and_then(|h| h.prelude_list()))
            .as_ref()
        else {
            fail(format_args!("no host list for a prelude"));
        };
        // SAFETY: the prelude's last submission has finished (the list's
        // has: a host list is submitted again only after that); the
        // buffers are live.
        let recorded = unsafe {
            self.open_side(LEASE_PRELUDE, list).and_then(|()| {
                crate::cardzones::layer(list, false, "layer: preludes");
                // Behind what the flights' shaders wrote to the copies,
                // into the scratch (a GPU upload heap's buffer, in the
                // common state, taken to the copy state by the copy),
                // which the list's draws then read.
                FILL_LATE[5].fetch_add(1, Ordering::Relaxed);
                // Reused scratch (this thread records every prelude):
                // four collections used to be allocated and linearly
                // deduped per list with fills.
                PRELUDE_SCRATCH.with(|s| {
                    let mut s = s.borrow_mut();
                    s.uav_sources.clear();
                    s.seen_src.clear();
                    s.chunks.clear();
                    s.seen_chunks.clear();
                    s.read.clear();
                    for (_, _, shadow, _, _) in &fills {
                        let raw = shadow.buffer.as_raw() as usize;
                        if shadow
                            .host_shape()
                            .1
                            .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                            && s.seen_src.insert(raw)
                        {
                            s.uav_sources.push(uav_barrier_for(&shadow.buffer));
                        }
                    }
                    if !s.uav_sources.is_empty() {
                        list.ResourceBarrier(&s.uav_sources);
                    }
                    for (chunk, at, shadow, from, len) in &fills {
                        list.CopyBufferRegion(chunk, *at, &shadow.buffer, *from, *len);
                        if s.seen_chunks.insert(chunk.as_raw() as usize) {
                            s.chunks.push(chunk.clone());
                        }
                    }
                    for i in 0..s.chunks.len() {
                        let barrier = transition(
                            &s.chunks[i],
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                        );
                        s.read.push(barrier);
                    }
                    list.ResourceBarrier(&s.read);
                });
                crate::cardzones::layer_close(list);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host prelude did not record ({e})"));
        }
        self.closed_side(LEASE_PRELUDE);
        // The copies are held by the list's steps until it is reset.
        drop(fills);
        list.cast().ok()
    }
}

/// Pure subresource-layout resolver backing [`HostList::layouts_for_read_copy`].
///
/// Replays `in_list` barrier transitions over `submitted` read layouts, seeding
/// any non-read (stale write) submitted layout with `fallback_layout` so an
/// unsubmitted concurrent list's write->read transition never causes a bogus
/// write-layout transition bracket.
fn resolve_layouts_for_read_copy(
    shape: [u32; 3],
    submitted: &[([u32; 6], u32)],
    in_list: &[([u32; 6], u32)],
    fallback_layout: u32,
) -> Vec<([u32; 6], u32)> {
    if in_list.is_empty() {
        if !submitted.is_empty()
            && submitted
                .iter()
                .all(|&(_, l)| crate::barriers::is_read_layout(l))
        {
            return submitted.to_vec();
        }
        return vec![(crate::barriers::WHOLE, fallback_layout)];
    }
    let [mips, slices, planes] = shape;
    let total = (mips * slices * planes) as usize;
    let mut all: Option<u32> = None;
    let mut each: Vec<u32> = Vec::new();
    // Seed from submitted layouts only if the first in-list entry isn't WHOLE.
    let starts_whole = in_list[0].0[1] == 0 && in_list[0].0[0] == u32::MAX;
    if !starts_whole {
        if submitted.len() == 1 && submitted[0].0 == crate::barriers::WHOLE {
            let seed = if crate::barriers::is_read_layout(submitted[0].1) {
                submitted[0].1
            } else {
                fallback_layout
            };
            all = Some(seed);
        } else {
            each = vec![fallback_layout; total];
            for &(sub, l) in submitted {
                if sub[1] == 0
                    && (sub[0] as usize) < each.len()
                    && crate::barriers::is_read_layout(l)
                {
                    each[sub[0] as usize] = l;
                }
            }
        }
    }
    for &(sub, layout) in in_list {
        if sub[1] == 0 && sub[0] == u32::MAX {
            all = Some(layout);
            each.clear();
            continue;
        }
        if each.is_empty() {
            let base = all.unwrap_or(fallback_layout);
            if base == layout {
                continue;
            }
            each = vec![base; total];
            all = None;
        }
        if sub[1] == 0 {
            if let Some(slot) = each.get_mut(sub[0] as usize) {
                *slot = layout;
            }
        } else {
            for plane in sub[4]..(sub[4] + sub[5]).min(planes) {
                for slice in sub[2]..(sub[2] + sub[3]).min(slices) {
                    for mip in sub[0]..(sub[0] + sub[1]).min(mips) {
                        let idx = (mip + slice * mips + plane * mips * slices) as usize;
                        if let Some(slot) = each.get_mut(idx) {
                            *slot = layout;
                        }
                    }
                }
            }
        }
    }
    if !each.is_empty() {
        each.into_iter()
            .enumerate()
            .map(|(i, l)| ([i as u32, 0, 0, 0, 0, 0], l))
            .collect()
    } else {
        vec![(crate::barriers::WHOLE, all.unwrap_or(fallback_layout))]
    }
}

#[cfg(test)]
mod layouts_for_read_copy_tests {
    use super::resolve_layouts_for_read_copy;
    use crate::barriers::{LAYOUT_COMMON, LAYOUT_COPY_SOURCE, LAYOUT_SHADER_RESOURCE, WHOLE};

    const LAYOUT_GENERIC_READ: u32 = 1;
    const LAYOUT_RENDER_TARGET: u32 = 2;
    const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;

    #[test]
    fn empty_in_list_uses_submitted_only_when_all_layouts_are_read() {
        // Submitted read layouts are preserved verbatim (no unnecessary transitions).
        let submitted = vec![(WHOLE, LAYOUT_DIRECT_GENERIC_READ)];
        assert_eq!(
            resolve_layouts_for_read_copy([1, 1, 1], &submitted, &[], LAYOUT_SHADER_RESOURCE),
            vec![(WHOLE, LAYOUT_DIRECT_GENERIC_READ)],
        );

        let per_sub = vec![
            ([0, 0, 0, 0, 0, 0], LAYOUT_GENERIC_READ),
            ([1, 0, 0, 0, 0, 0], LAYOUT_SHADER_RESOURCE),
        ];
        assert_eq!(
            resolve_layouts_for_read_copy([2, 1, 1], &per_sub, &[], LAYOUT_COMMON),
            per_sub,
        );

        // Stale write layout in submitted (concurrent unsubmitted list transitioned to read)
        // falls back cleanly to fallback_layout instead of emitting a write-layout bracket.
        let stale_write = vec![(WHOLE, LAYOUT_RENDER_TARGET)];
        assert_eq!(
            resolve_layouts_for_read_copy([1, 1, 1], &stale_write, &[], LAYOUT_SHADER_RESOURCE),
            vec![(WHOLE, LAYOUT_SHADER_RESOURCE)],
        );
        let mixed_write = vec![
            ([0, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            ([1, 0, 0, 0, 0, 0], LAYOUT_GENERIC_READ),
        ];
        assert_eq!(
            resolve_layouts_for_read_copy([2, 1, 1], &mixed_write, &[], LAYOUT_SHADER_RESOURCE),
            vec![(WHOLE, LAYOUT_SHADER_RESOURCE)],
        );
    }

    #[test]
    fn in_list_replay_guards_stale_writes_and_tracks_subresource_ranges() {
        // WHOLE in-list transition wins regardless of submitted write layout.
        assert_eq!(
            resolve_layouts_for_read_copy(
                [2, 1, 1],
                &[(WHOLE, LAYOUT_RENDER_TARGET)],
                &[(WHOLE, LAYOUT_SHADER_RESOURCE)],
                LAYOUT_COMMON,
            ),
            vec![(WHOLE, LAYOUT_SHADER_RESOURCE)],
        );

        // Partial subresource in-list entry seeds non-read submitted subresources with
        // fallback_layout while preserving read submitted subresources.
        let submitted = vec![
            ([0, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            ([1, 0, 0, 0, 0, 0], LAYOUT_GENERIC_READ),
            ([2, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
        ];
        let in_list = vec![([0, 0, 0, 0, 0, 0], LAYOUT_COPY_SOURCE)];
        assert_eq!(
            resolve_layouts_for_read_copy([3, 1, 1], &submitted, &in_list, LAYOUT_SHADER_RESOURCE),
            vec![
                ([0, 0, 0, 0, 0, 0], LAYOUT_COPY_SOURCE),
                ([1, 0, 0, 0, 0, 0], LAYOUT_GENERIC_READ),
                ([2, 0, 0, 0, 0, 0], LAYOUT_SHADER_RESOURCE),
            ],
        );

        // Range entry [mip=1, mips=1, slice=0, slices=2, plane=0, planes=1]
        // on a 2-mip x 2-slice texture updates subresources 1 and 3.
        let range = [1, 1, 0, 2, 0, 1];
        assert_eq!(
            resolve_layouts_for_read_copy(
                [2, 2, 1],
                &[(WHOLE, LAYOUT_RENDER_TARGET)],
                &[(range, LAYOUT_GENERIC_READ)],
                LAYOUT_SHADER_RESOURCE,
            ),
            vec![
                ([0, 0, 0, 0, 0, 0], LAYOUT_SHADER_RESOURCE),
                ([1, 0, 0, 0, 0, 0], LAYOUT_GENERIC_READ),
                ([2, 0, 0, 0, 0, 0], LAYOUT_SHADER_RESOURCE),
                ([3, 0, 0, 0, 0, 0], LAYOUT_GENERIC_READ),
            ],
        );
    }
}
