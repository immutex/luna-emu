use super::census::*;
use super::committed::*;
use super::desc::*;
use super::hosted::*;
use super::placed2::*;
use super::twins::*;
use super::*;

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    pub(super) ptr: NonNull<u8>,
    pub(super) layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    pub(super) attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
pub(super) static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> =
    std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
pub(super) fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    pub(super) fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    pub(super) fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::debug!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
pub(super) struct Heap {
    pub(super) object: Object,
    pub(super) desc: HeapDesc,
    pub(super) memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heaps: the title makes one"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

pub(super) extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
pub(super) extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
pub(super) extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
pub(super) enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// No memory: an object at a loaded handle (`crate::mips`), whose
    /// texture is the handle's ([`create_at_address`]). The handle stands
    /// where an address would be.
    Handle(u64),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
pub(super) struct Resource {
    pub(super) object: Object,
    pub(super) desc: ResourceDesc,
    pub(super) heap: HeapProperties,
    pub(super) heap_flags: u32,
    pub(super) backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    pub(super) host: Hosted,
}

/// Alias-pool placement metadata returned from [`host_texture`] before
/// `HostTexture::new` computes `bytes`.
pub(crate) enum PoolPlace {
    Placed(usize, u64),
    Tiled(usize, std::sync::Arc<[u32]>),
}

/// Alias-pool heap footprint of a [`HostTexture`]: heap pointer identity and
/// sorted, coalesced half-open 64 KiB heap-tile runs `[start, end)`.
///
/// Two pooled textures alias physical VRAM if and only if their `PoolSpan`s
/// share the same `heap` and at least one overlapping tile run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PoolSpan {
    pub(crate) heap: usize,
    pub(crate) runs: Box<[(u32, u32)]>,
}

impl PoolSpan {
    const TILE_BYTES: u64 = 64 << 10;

    pub(crate) fn from_placed(heap: usize, offset: u64, bytes: u64) -> Self {
        let start = (offset / Self::TILE_BYTES).min(u32::MAX as u64) as u32;
        let end = offset
            .saturating_add(bytes.max(1))
            .div_ceil(Self::TILE_BYTES)
            .max(u64::from(start).saturating_add(1))
            .min(u32::MAX as u64) as u32;
        Self {
            heap,
            runs: Box::new([(start, end)]),
        }
    }

    pub(crate) fn from_tiles(heap: usize, tiles: &[u32]) -> Self {
        if tiles.is_empty() {
            return Self {
                heap,
                runs: Box::default(),
            };
        }
        let mut sorted = tiles.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for tile in sorted {
            let next = tile.saturating_add(1);
            if let Some(last) = runs.last_mut()
                && last.1 == tile
            {
                last.1 = next;
            } else {
                runs.push((tile, next));
            }
        }
        Self {
            heap,
            runs: runs.into_boxed_slice(),
        }
    }

    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        if self.heap != other.heap {
            return false;
        }
        // Conservative fallback if either span has no recorded tile runs.
        if self.runs.is_empty() || other.runs.is_empty() {
            return true;
        }
        let (mut i, mut j) = (0, 0);
        while i < self.runs.len() && j < other.runs.len() {
            let (a0, a1) = self.runs[i];
            let (b0, b1) = other.runs[j];
            if a0 < b1 && b0 < a1 {
                return true;
            }
            if a1 <= b0 {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// For a title texture's host copy: the layout the title's barriers in
    /// the lists submitted so far left each subresource in, as the host
    /// has it (`crate::barriers`; applied as each list is submitted,
    /// `HostList::layouts_submitted`, under the submission lock). What the
    /// layer records of its own on the texture at a submission brackets
    /// from it (`crate::barriers::bracket`).
    pub(super) layouts: std::sync::Mutex<Layouts>,
    /// Its mips, array slices (one for a volume) and planes.
    pub(super) shape: [u32; 3],
    /// Its width and height in texels, as made (a description never
    /// changes): cheap shape pre-filters in place of asking the texture.
    pub(super) dims: [u32; 2],
    /// The bytes the host gives it.
    pub(super) bytes: u64,
    /// The host texture's resource flags, as made (a description never
    /// changes): what the list's moves and [`HostTexture::title_written`]
    /// read in place of asking the texture (`GetDesc`) at every use.
    pub(super) flags: u32,
    /// Whether its contents come from title memory ([`fills`]), for the
    /// memory line ([`census`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) filled: bool,
    /// Placed or tiled in the shared alias pool (`crate::poolheap`), where two
    /// distinct `HostTexture` objects can alias the same physical heap pages.
    pub(super) pool_span: Option<std::sync::Arc<PoolSpan>>,
    /// Its contents went up at one of the title's events (`crate::texevents`,
    /// the video write-back) since it was made.
    pub(super) fed: std::sync::atomic::AtomicBool,
    /// Diagnostics: a list recorded it in a write state since its last
    /// upload at a lock of a texture the host writes (`crate::texevents`
    /// `lock_written`; set in `HostList::uses`).
    #[cfg(feature = "diagnostics")]
    pub(super) list_wrote: std::sync::atomic::AtomicBool,
    /// The formats outside its family it was made castable to
    /// (`crate::formatviews`): views in them are made of it
    /// (`crate::descriptor::host` `fits`). Empty for most.
    pub(super) casts: Box<[u32]>,
    /// A view in one of [`HostTexture::casts`] was made of it
    /// ([`cast_at`]): counted while it lives.
    pub(super) cast_viewed: std::sync::atomic::AtomicBool,
    /// For a texture of the layer's own, which no barrier of the title's
    /// is passed to: the legacy state it is in whenever no command of a
    /// list is using it otherwise. A list that needs another state for a
    /// use moves it there and back before it closes
    /// (`HostList::own_use`), so every list finds it there with no word
    /// from another. A depth texture's twins (unordered access), and the
    /// texture of a loaded handle (`crate::mips`) whose object this is
    /// ([`HostTexture::at_handle`]: the state its uploads' drains leave it
    /// in, which holds the views' reads and the copies out of it). None
    /// for a title texture's host copy.
    pub(super) rest: Option<u32>,
}

/// The layouts of a host texture's subresources ([`HostTexture::layouts`]):
/// one for all, or one each (by subresource index: mip, then slice, then
/// plane) once the title named some apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layouts {
    pub(super) all: u32,
    pub(super) each: Vec<u32>,
}

impl Layouts {
    pub(crate) fn new(all: u32) -> Self {
        Self {
            all,
            each: Vec::new(),
        }
    }

    /// The first subresource's layout, without building the ranges.
    pub(crate) fn first_layout(&self) -> u32 {
        self.each.first().copied().unwrap_or(self.all)
    }

    /// The layouts as barrier ranges: the whole texture, or each
    /// subresource by its index.
    pub(crate) fn ranges(&self) -> Vec<([u32; 6], u32)> {
        if self.each.is_empty() {
            vec![(crate::barriers::WHOLE, self.all)]
        } else {
            self.each
                .iter()
                .enumerate()
                .map(|(i, &layout)| ([i as u32, 0, 0, 0, 0, 0], layout))
                .collect()
        }
    }

    pub(crate) fn apply(&mut self, shape: [u32; 3], sub: [u32; 6], layout: u32) {
        let [mips, slices, planes] = shape;
        if sub[1] == 0 && sub[0] == u32::MAX {
            self.all = layout;
            self.each.clear();
            return;
        }
        let Some(total) = subresource_total(shape).map(|t| t as usize) else {
            return;
        };
        if total == 0 {
            return;
        }
        if sub[1] == 0 {
            let index = sub[0] as usize;
            if index >= total {
                return;
            }
            if self.each.is_empty() {
                if self.all == layout {
                    return;
                }
                self.each = vec![self.all; total];
            }
            if let Some(l) = self.each.get_mut(index) {
                *l = layout;
            }
        } else {
            // Enhanced-barrier counts can be `u32::MAX` (all remaining), so clamp
            // with saturating addition before comparing against shape bounds.
            let p_end = sub[4].saturating_add(sub[5]).min(planes);
            let s_end = sub[2].saturating_add(sub[3]).min(slices);
            let m_end = sub[0].saturating_add(sub[1]).min(mips);
            if sub[4] >= p_end || sub[2] >= s_end || sub[0] >= m_end {
                return;
            }
            if sub[4] == 0
                && p_end == planes
                && sub[2] == 0
                && s_end == slices
                && sub[0] == 0
                && m_end == mips
            {
                self.all = layout;
                self.each.clear();
                return;
            }
            if self.each.is_empty() {
                if self.all == layout {
                    return;
                }
                self.each = vec![self.all; total];
            }
            let mips_len = mips as usize;
            let plane_stride = mips_len * slices as usize;
            for plane in sub[4]..p_end {
                for slice in sub[2]..s_end {
                    let row = slice as usize * mips_len + plane as usize * plane_stride;
                    for mip in sub[0]..m_end {
                        if let Some(l) = self.each.get_mut(row + mip as usize) {
                            *l = layout;
                        }
                    }
                }
            }
        }
        if self.each.iter().all(|&l| l == layout) {
            self.all = layout;
            self.each.clear();
        }
    }

    pub(crate) fn layout_of(&self, subresource: u32) -> Option<u32> {
        if self.each.is_empty() {
            Some(self.all)
        } else {
            self.each.get(subresource as usize).copied()
        }
    }

    pub(crate) fn uniform_in(&self, first: u32, count: u32) -> Option<u32> {
        if self.each.is_empty() {
            return Some(self.all);
        }
        let end = first.checked_add(count)? as usize;
        let slice = self.each.get(first as usize..end)?;
        let &first_layout = slice.first()?;
        slice
            .iter()
            .all(|&l| l == first_layout)
            .then_some(first_layout)
    }
}

/// A title texture's host copy and its backing for unordered access.
#[derive(Clone)]
pub(crate) struct Made {
    pub(crate) copy: std::sync::Arc<HostTexture>,
    pub(crate) twin: Option<std::sync::Arc<Twin>>,
    pub(super) pending_twin: Option<TwinFormat>,
}

impl Made {
    /// Even before allocation, keep the global barrier used to order any
    /// access to the twin. Its backing may be requested by another list.
    pub(crate) fn has_twin(&self) -> bool {
        self.twin.is_some() || self.pending_twin.is_some()
    }
}

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds, on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
pub(super) struct Hosted {
    /// The host copy (and twin) once made. Taken out again only when the
    /// title releases the resource.
    pub(super) made: std::sync::Mutex<Option<Made>>,
    /// The layout (a `D3D12_BARRIER_LAYOUT`; for a creation with a legacy
    /// state, the layout of that state) and clear value the title created
    /// the texture with.
    pub(super) layout: u32,
    pub(super) clear: Option<[u32; 5]>,
    /// The host refused to make it: not tried again.
    pub(super) refused: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    pub(super) placed: std::sync::atomic::AtomicBool,
    /// Its contents come from the title's events (`crate::texevents`). Its
    /// host copy is filled whole from title memory when it is made (the
    /// last event left the memory as it is) and again at each event (an
    /// Unmap after a write lock, the video write-back).
    /// Set at the creation of a texture object the title fills, and for a
    /// texture [`texture_at`] makes for views placed at such an object's
    /// memory.
    pub(super) evented: std::sync::atomic::AtomicBool,
    /// The host wrote it by a copy or resolve (`crate::texture::host_written`):
    /// its contents are on the host, not in title memory.
    pub(super) host_written: std::sync::atomic::AtomicBool,
    /// The title wrote it by a lock although its contents are the host's
    /// (its flags, or `host_written`): from that Unmap on its lock writes
    /// are its content events (`crate::texevents` `lock_written`), and a host
    /// copy made after one is filled from its memory. It stays the host's
    /// otherwise.
    pub(super) locked: std::sync::atomic::AtomicBool,
    /// The formats the title's own castable list names (device 0x3f8,
    /// [`create_committed3`]): its host copy is made castable to them too
    /// (`crate::formatviews`).
    pub(super) casts: Box<[u32]>,
}

/// How a title texture came to be, for the texture events' counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Creation {
    /// The title's object at an address of its own (device 0x428): its
    /// initial data is tiled there before the call.
    Address,
    /// A committed resource (0x3f8): memory of ours, zeros until the title
    /// writes it through a Map.
    Committed,
    /// Placed in a heap (memory of ours).
    Heap,
    /// Made by [`texture_at`] for views placed at an object's memory.
    PlacedView,
}

impl Creation {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Creation::Address => "the title's object at an address",
            Creation::Committed => "committed",
            Creation::Heap => "placed in a heap",
            Creation::PlacedView => "made for placed views at an object's memory",
        }
    }
}

/// How `this` (a texture) came to be.
pub(crate) fn creation(this: This) -> Creation {
    let r = resource(this);
    match r.backing {
        Backing::Committed(_) => Creation::Committed,
        Backing::Placed { .. } => Creation::Heap,
        Backing::Address(_) if r.host.placed.load(std::sync::atomic::Ordering::Relaxed) => {
            Creation::PlacedView
        }
        // (An object at a loaded handle is the title's object at its
        // texture's place; it has no memory and no events.)
        Backing::Address(_) | Backing::Handle(_) => Creation::Address,
    }
}

/// Whether `this` takes its contents from the title's texture events
/// ([`Hosted::evented`]).
pub(crate) fn evented(this: This) -> bool {
    !this.is_null()
        && resource(this)
            .host
            .evented
            .load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `this` is one of the title's own texture objects at an address
/// ([`ADDRESSED`]): the textures [`textures_at`] its memory gives are those
/// its events reach.
pub(crate) fn addressed(this: This) -> bool {
    !this.is_null()
        && matches!(resource(this).backing, Backing::Address(_))
        && creation(this) == Creation::Address
}

/// A texture object the title fills was created (`kind`): its contents come
/// from the title's texture events from now on ([`Hosted::evented`]).
/// The textures [`texture_at`] made for placed views at the memory of the
/// title's own object take theirs from the same events: the creation is the
/// first, so those with a host copy are filled now.
pub(super) fn evented_from_creation(this: This, kind: Creation) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    crate::texevents::object_created(this, kind);
    if !fills(&r.desc) {
        return;
    }
    r.host.evented.store(true, Relaxed);
    if kind != Creation::Address {
        return;
    }
    let address = r.data() as u64;
    let size = footprint(&r.desc).map_or(0, |f| f.size);
    let placed: Vec<usize> = PLACED_TEXTURES
        .lock_or_poison()
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, &p)| p)
        .collect();
    for p in placed {
        let p = p as This;
        if !within(p, size) {
            continue;
        }
        resource(p).host.evented.store(true, Relaxed);
        if let Some(host) = host_copy_made(p) {
            crate::texevents::object_made(p, &host);
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::Layouts;

    #[test]
    fn stated_saturates_overflowing_subresource_ranges() {
        let shape = [4, 3, 2];
        let mut layouts = Layouts::new(10);

        // Non-zero first mip/slice/plane paired with u32::MAX count must saturate, not overflow/wrap.
        layouts.apply(shape, [1, u32::MAX, 0, 1, 0, 1], 20);
        let ranges = layouts.ranges();
        assert_eq!(ranges.len(), 24);
        assert_eq!(ranges[0].1, 10);
        assert_eq!(ranges[1].1, 20);
        assert_eq!(ranges[2].1, 20);
        assert_eq!(ranges[3].1, 20);
        assert!(ranges[4..].iter().all(|&(_, l)| l == 10));

        layouts.apply(shape, [0, 1, 1, u32::MAX, 0, 1], 30);
        let ranges = layouts.ranges();
        assert_eq!(ranges[0].1, 10);
        assert_eq!(ranges[4].1, 30);
        assert_eq!(ranges[8].1, 30);
        assert_eq!(ranges[12].1, 10);

        layouts.apply(shape, [0, 1, 0, 1, 1, u32::MAX], 40);
        let ranges = layouts.ranges();
        assert_eq!(ranges[12].1, 40);
        assert_eq!(ranges[16].1, 10);
    }

    #[test]
    fn stated_collapses_full_ranges_and_whole_barrier() {
        let shape = [3, 2, 2];
        let mut layouts = Layouts::new(1);

        layouts.apply(shape, [0, 3, 0, 2, 0, 2], 7);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 7)]);

        // Split one subresource, then collapse via saturating full-range and WHOLE.
        layouts.apply(shape, [2, 0, 0, 0, 0, 0], 8);
        assert_eq!(layouts.ranges().len(), 12);

        layouts.apply(shape, [0, u32::MAX, 0, u32::MAX, 0, u32::MAX], 5);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 5)]);

        layouts.apply(shape, [1, 0, 0, 0, 0, 0], 6);
        assert_eq!(layouts.ranges().len(), 12);
        layouts.apply(shape, crate::barriers::WHOLE, 9);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 9)]);
    }

    #[test]
    fn stated_ignores_empty_out_of_range_and_overflowing_shapes() {
        let shape = [4, 2, 1];
        let mut layouts = Layouts::new(1);

        layouts.apply(shape, [99, 0, 0, 0, 0, 0], 2);
        layouts.apply(shape, [4, 1, 0, 1, 0, 1], 2);
        layouts.apply(shape, [0, 1, 2, 1, 0, 1], 2);
        layouts.apply(shape, [0, 1, 0, 1, 1, 1], 2);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 1)]);

        let mut degenerate = Layouts::new(3);
        degenerate.apply([0, 1, 1], [0, 1, 0, 1, 0, 1], 4);
        assert_eq!(degenerate.ranges(), vec![(crate::barriers::WHOLE, 3)]);

        degenerate.apply([u32::MAX, u32::MAX, u32::MAX], [0, 1, 0, 1, 0, 1], 4);
        assert_eq!(degenerate.ranges(), vec![(crate::barriers::WHOLE, 3)]);
    }
}
