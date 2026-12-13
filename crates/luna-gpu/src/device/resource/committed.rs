use super::census::*;
use super::desc::*;
use super::hosted::*;
use super::memory::*;
use super::placed::*;
use super::placed2::*;
use super::*;

impl Resource {
    pub(super) fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            // Not memory: what the object's GPU address answers.
            Backing::Handle(handle) => handle as *mut u8,
        }
    }
}

pub(super) fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
pub(super) fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    casts: &[u32],
    register_target: bool,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let resource = new_resource(desc, heap, heap_flags, backing, state, clear, casts);
    // The host copy waits for the texture's first use ([`Hosted`]).
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        if register_target && !fills(&desc) {
            TARGETS_AT
                .lock_or_poison()
                .insert(resource.data() as u64, at);
            object_changed(resource.data() as u64);
        }
    }
    // A buffer at a piece's address (`crate::pieces`) is no title buffer:
    // binds there are the piece's buffer's.
    if desc.dimension == BUFFER && !crate::pieces::holds(resource.data() as u64, desc.width) {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// A resource of the layer's, not yet in any table and not handed out.
pub(super) fn new_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
) -> Box<Resource> {
    Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        host: Hosted {
            made: std::sync::Mutex::new(None),
            layout,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            refused: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            evented: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            locked: std::sync::atomic::AtomicBool::new(false),
            casts: casts.into(),
        },
    })
}

impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: whoever looks at the ones in
        // it does so under its lock.
        if self.desc.dimension != BUFFER {
            textures().remove(&(std::ptr::from_ref::<Resource>(self) as usize));
            crate::texevents::object_released(std::ptr::from_ref::<Resource>(self).cast());
            if !self.host.placed.load(std::sync::atomic::Ordering::Relaxed) && !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock_or_poison();
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                    object_changed(at);
                }
            }
            // One the title created at an address ([`ADDRESSED`]; those
            // `texture_at` makes are marked placed).
            if let Backing::Address(at) = self.backing
                && self.desc.dimension != BUFFER
                && !self.host.placed.load(std::sync::atomic::Ordering::Relaxed)
            {
                let mut addressed = ADDRESSED.lock_or_poison();
                if let Some(objects) = addressed.get_mut(&(at as u64)) {
                    let this = std::ptr::from_ref::<Resource>(self) as usize;
                    objects.retain(|&o| o != this);
                    if objects.is_empty() {
                        addressed.remove(&(at as u64));
                        object_changed(at as u64);
                    }
                }
            }
        }
        // Before the host copy's own reference is let go: a staged view
        // may hold another of its own (`crate::descriptor::stage`'s
        // `Staged`), which this retires first, so the host cannot destroy
        // the resource while a descriptor still shows it (issue #4810).
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|made| std::sync::Arc::strong_count(&made.copy) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault). (A staged
            // view of the texture not yet let go holds it too,
            // `crate::descriptor::stage`'s `Kept::texture`.)
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::debug!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset holds its host copy \
                     (a staged view is retired at the release now, issue #4810)"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some(Made { copy, twin, .. }) = made {
            crate::host::retire((copy, twin));
        }
        if let Backing::Address(at) = self.backing {
            crate::poolheap::gone(std::ptr::from_ref::<Resource>(self) as usize, at as usize);
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::copyback::buffers::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
        // The title's last Release of an object at a loaded handle: the
        // object names the handle no longer (its host copy, the handle's
        // texture, was retired above with the lists that hold it).
        if let Backing::Handle(handle) = self.backing {
            crate::mips::object_gone(handle);
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(
        heap,
        heap_flags,
        desc,
        crate::barriers::state_layout(state),
        clear,
        &[],
        iid,
        out,
    )
}

/// [`create_committed`] with the title's castable formats (`casts`), a
/// texture in `layout` (a `D3D12_BARRIER_LAYOUT`).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(super) fn committed(
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::trace!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let made = hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        layout,
        clear,
        casts,
        true,
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Committed);
    }
    made
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked. The
/// castable formats are kept for the host copy (`crate::formatviews`;
/// the title's calls read pass none: counted, the first said).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let desc = if desc.is_null() {
        None
    } else {
        // SAFETY: when non-null, the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
        let desc1 = unsafe { desc.read_unaligned() };
        if desc1.is_sampler_feedback() {
            tracing::warn!(?desc1, "sampler feedback resources are not supported");
            if !out.is_null() {
                // SAFETY: checked non-null; the title passes room for a pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return E_NOTIMPL;
        }
        Some(desc1.as_desc())
    };
    let casts: &[u32] = if castable_count == 0 || castable.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `castable_count` formats.
        unsafe { std::slice::from_raw_parts(castable, castable_count as usize) }
    };
    if !casts.is_empty() {
        crate::formatviews::add(crate::formatviews::N::TitleLists, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::debug!(
                ?desc,
                ?casts,
                "format views: the title made a committed resource with a castable list (said once; counted)"
            );
        });
    }
    let desc_ptr = desc.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    committed(heap, heap_flags, desc_ptr, layout, clear, casts, iid, out)
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptors are rejected at
/// every [`ResourceDesc1`] entry point (`E_NOTIMPL` / `u64::MAX`), so
/// `SamplerFeedbackMipRegion` is never discarded on sampler-feedback
/// resources.
pub(crate) extern "system" fn create_at_address(
    this: This,
    address: u64,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` is non-null; the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
    let desc1 = unsafe { desc.read_unaligned() };
    if desc1.is_sampler_feedback() {
        tracing::warn!(?desc1, "sampler feedback resources are not supported");
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(std::ptr::null()) };
        }
        return E_NOTIMPL;
    }
    // Read raw words from the caller's `D3D12_RESOURCE_DESC1` pointer before
    // `as_desc()` constructs a Rust `ResourceDesc` with uninitialized padding.
    // SAFETY: `desc` is non-null; the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
    let (words, desc) = (unsafe { desc1_words(desc) }, desc1.as_desc());
    if address == 0 {
        return E_INVALIDARG;
    }
    if crate::mips::is_handle(address) {
        return at_handle(address, desc, &words, layout, clear, iid, out);
    }
    // A texture object of the title's in the streaming arena: in a
    // resource's chunk, where a loaded texture's object is at its handle,
    // it is counted (`crate::mips::arena_texture`).
    if !this.is_null() && desc.dimension != BUFFER && crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, false, &words);
    }
    tracing::trace!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let made = hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        layout,
        clear,
        &[],
        !this.is_null(),
        iid,
        out,
    );
    // A member of the alias pool, if it lies there (`crate::poolheap`):
    // with its host copy's description, a buffer's as
    // `crate::shadow` makes the copy of memory the GPU owns.
    if made == S_OK && !this.is_null() && !out.is_null() {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        if desc.dimension == BUFFER {
            let size = desc.width.next_multiple_of(1 << 16);
            crate::poolheap::member(
                object,
                address as usize,
                (address + desc.width) as usize,
                crate::poolheap::buffer_desc(
                    size,
                    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ),
                Box::default(),
            );
        } else if let Some(title) = footprint(&desc) {
            let d = host_desc(&desc);
            // SAFETY: the description has the host layout (as in
            // `host_texture`).
            let plain = unsafe {
                std::ptr::from_ref(&d)
                    .cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>()
                    .read()
            };
            // (The title gives an object at an address no castable list.)
            let casts = if crate::formatviews::casting().is_some() {
                crate::formatviews::casts_for(d.format, d.flags, d.sample_count, &[])
            } else {
                Vec::new()
            };
            crate::poolheap::member(
                object,
                address as usize,
                (address + title.size) as usize,
                plain,
                casts.into_boxed_slice(),
            );
        }
    }
    // The title's own texture objects at addresses (not those `texture_at`
    // makes, which pass no device): placed views of their memory are
    // theirs ([`object_at`]).
    if made == S_OK && !this.is_null() && desc.dimension != BUFFER {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        ADDRESSED
            .lock_or_poison()
            .entry(address)
            .or_default()
            .push(object);
        object_changed(address);
        evented_from_creation(object as This, Creation::Address);
    }
    made
}

/// [`create_at_address`] at a handle (`crate::mips`).
///
/// A mip handle: the title's `tex_create_d3d_resource` asks for an object
/// at the texture's memory for a class that is always in place. Such a
/// texture has no resource object, like every other mip texture: the
/// title's paths to one test for it. Success, with none.
///
/// A loaded handle: a resource object whose host copy is the handle's own
/// texture, so the title's lists use it (copies, barriers, the states its
/// uses need) as any object's. It has no memory: nothing reads or uploads
/// one for it ([`texture_memory`] has none; it counts as written by the
/// host, so no sweep takes it), and its GPU address is the
/// handle. The handle's texture is the layer's own
/// ([`HostTexture::rest`]): the title's barriers of the object are not
/// passed to it, and it is in its resting state when any list that names
/// it runs (its upload's drain goes ahead of every list of the submission
/// that first could; `crate::mips` counts a layout that writes).
pub(super) fn at_handle(
    handle: u64,
    desc: ResourceDesc,
    words: &[u32; 14],
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let (texture, rest) = match crate::mips::object_asked(handle, words, layout) {
        crate::mips::AtHandle::Mip => {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
        crate::mips::AtHandle::Refused => return E_OUTOFMEMORY,
        crate::mips::AtHandle::Loaded(texture, rest) => (texture, rest),
    };
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let mut resource = new_resource(
        desc,
        DEFAULT,
        0,
        Backing::Handle(handle),
        COMMON,
        clear,
        &[],
    );
    let host = std::sync::Arc::new(HostTexture::at_handle(texture, rest));
    *resource
        .host
        .made
        .get_mut()
        .unwrap_or_else(|e| e.into_inner()) = Some(Made {
        copy: host,
        twin: None,
        pending_twin: None,
    });
    resource
        .host
        .host_written
        .store(true, std::sync::atomic::Ordering::Relaxed);
    // (Refused, the object is dropped here, and names the handle no more.)
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Texture objects the title created at an address of its own
/// ([`create_at_address`]), by address while they live. A texture leaves
/// the table before it is freed.
pub(super) static ADDRESSED: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A title texture whose memory starts at an address ([`textures_at`]).
pub(crate) struct AtAddress {
    /// The resource (an object the title created there, or one
    /// [`texture_at`] made for placed views there); a key only once the
    /// lock that found it is let go.
    pub(crate) resource: This,
    /// Made by [`texture_at`] for placed views (else the title's object).
    pub(crate) placed: bool,
    pub(crate) desc: ResourceDesc,
    /// Its host copy if one is made (asking is not a use).
    pub(crate) host: Option<std::sync::Arc<HostTexture>>,
}

/// The textures the title fills ([`fills`]) whose memory starts at
/// `address`: those it created there itself and those placed views there
/// are shown through ([`texture_at`], one per description). For the video
/// planes' write-back (`crate::texevents`): draws sample a plane through a
/// view the title placed at its address, so through the second kind.
pub(crate) fn textures_at(address: u64) -> Vec<AtAddress> {
    let at = |this: This, placed: bool| {
        let r = resource(this);
        let host = r
            .host
            .made
            .lock_or_poison()
            .as_ref()
            .map(|made| made.copy.clone());
        AtAddress {
            resource: this,
            placed,
            desc: r.desc,
            host,
        }
    };
    // Kept for the run ([`PLACED_TEXTURES`]).
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock_or_poison()
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &r)| r)
        .collect();
    let mut found: Vec<AtAddress> = placed.into_iter().map(|r| at(r as This, true)).collect();
    // Under the table's lock: a texture leaves it before it is freed.
    let addressed = ADDRESSED.lock_or_poison();
    found.extend(
        addressed
            .get(&address)
            .into_iter()
            .flatten()
            .map(|&r| at(r as This, false)),
    );
    drop(addressed);
    found.retain(|t| fills(&t.desc));
    found
}

/// What title texture object has its memory at `address`, if any: one the
/// title created there ([`create_at_address`]), or one the host writes
/// (target, depth, unordered access) wherever its memory is. A placed view
/// of such memory shows that object's contents, whose events are the
/// object's (`crate::texevents`).
pub(crate) fn object_at(address: u64) -> Option<ObjectAt> {
    if TARGETS_AT.lock_or_poison().contains_key(&address) {
        return Some(ObjectAt::HostWritten);
    }
    ADDRESSED
        .lock_or_poison()
        .contains_key(&address)
        .then_some(ObjectAt::Created)
}

/// Diagnostics: what is known of the textures whose memory starts at
/// `address` (and of `viewed`, the resource a slot's view names): the
/// title's objects there, a texture the host writes there, the textures
/// made for placed views there; each with its description, how it came to
/// be, whether its contents come from the title's events and its host copy
/// is fed, whether the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(address: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let one = |this: This| {
        let r = resource(this);
        let d = &r.desc;
        // (Not asked through `hosted`: looking is no use.)
        let fed = r
            .host
            .made
            .lock_or_poison()
            .as_ref()
            .map(|made| made.copy.fed());
        let host = match fed {
            None => "none",
            Some(true) => "fed",
            Some(false) => "not fed",
        };
        format!(
            "{this:?} {}x{}x{} format {} levels {} flags {:#x} ({}; {}), contents {}, host copy {host}, the host wrote \
             it {}, {}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.format,
            d.mip_levels,
            d.flags,
            creation(this).name(),
            if fills(d) {
                "the title fills it"
            } else {
                "the host writes it"
            },
            if evented(this) {
                "from the title's events"
            } else {
                "not from the title's events"
            },
            crate::texture::host_wrote(this as usize),
            crate::texevents::seen(this),
        )
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "{}",
        match object_at(address) {
            Some(ObjectAt::Created) => "the title's object lies there",
            Some(ObjectAt::HostWritten) => "a texture the host writes lies there",
            None => "no texture object lies there",
        }
    );
    // The viewed texture and the title's objects under their tables' locks
    // (a texture leaves them before it is freed); the textures for placed
    // views are kept for the run.
    if let Some(v) = viewed {
        let all = textures();
        if all.contains(&(v as usize)) {
            let _ = write!(out, "; the slot's view names {}", one(v));
        }
    }
    {
        let addressed = ADDRESSED.lock_or_poison();
        for &o in addressed
            .get(&address)
            .into_iter()
            .flatten()
            .filter(|&&o| Some(o as This) != viewed)
        {
            let _ = write!(out, "; object {}", one(o as This));
        }
    }
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock_or_poison()
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &p)| p)
        .collect();
    for p in placed.into_iter().filter(|&p| Some(p as This) != viewed) {
        let _ = write!(out, "; for placed views {}", one(p as This));
    }
    out
}

/// What [`object_at`] says for `address` may be another answer from now
/// on (with the title's texture events, and with `crate::formatviews`: a
/// view there in another format may be a view of another texture, or of
/// none): a staged view of a placed texture there
/// (`crate::descriptor::stage`) is made again at its next use.
pub(super) fn object_changed(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// The kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectAt {
    /// One the host writes.
    HostWritten,
    /// One the title created at that address.
    Created,
}
