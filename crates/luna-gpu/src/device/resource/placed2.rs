use super::census::*;
use super::committed::*;
use super::desc::*;
use super::hosted::*;
use super::memory::*;
use super::placed::*;
use super::twins::*;
use super::*;

/// `desc` (resource description words, of a texture of `mips` levels)
/// with its levels from `first` on as the whole texture: width and height
/// halved `first` times (at least 1), `first` fewer levels.
pub(crate) fn placed_desc_from(desc: &[u32; 14], first: u32, mips: u32) -> [u32; 14] {
    // SAFETY: 56 bytes in the description's layout.
    let mut d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    d.width = (d.width >> first.min(63)).max(1);
    d.height = (d.height >> first.min(31)).max(1);
    d.mip_levels = mips.saturating_sub(first).clamp(1, u32::from(u16::MAX)) as u16;
    let mut out = [0u32; 14];
    // SAFETY: as above, into 56 bytes.
    unsafe { out.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(d) };
    out
}

/// The console layout of plane 0 of a texture with the resource
/// description `desc` (words); `None` for a buffer or a description the
/// layout library does not know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&d)?;
    Some(t.planes.first()?.layout.clone())
}

/// The description [`placed_host_texture`] makes the host texture of
/// `desc` (words) with; `None` for a buffer's. The host texture's
/// subresources and their footprints follow from it alone.
pub(crate) fn placed_host_desc(
    desc: &[u32; 14],
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d = host_desc(&d);
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    Some(unsafe {
        std::ptr::from_ref(&d)
            .cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>()
            .read()
    })
}

/// A host texture for a texture the title placed in memory, with the
/// resource description `desc` (words), made in the copy destination state.
pub(crate) fn placed_host_texture(
    desc: &[u32; 14],
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    const COPY_DEST: u32 = 0x400;
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    host_texture(&d, COPY_DEST, std::ptr::null(), None, 0).map(|(t, _, _)| t)
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address),
/// and so is its host texture once made.
pub(super) static PLACED_TEXTURES: std::sync::Mutex<
    std::collections::BTreeMap<(u64, [u32; 14]), usize>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: the filler is whatever the title's stack held, so the set has an
/// entry for every value it ever saw there and none ever leaves it, and
/// only the memory line reads the count.
#[cfg(feature = "diagnostics")]
pub(super) static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(feature = "diagnostics")]
pub(super) static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`]. Read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// Normalizes a placed resource description for keying: words 1 and 13 are
/// struct padding (after `dimension`, and at the end) where the title leaves
/// uninitialized stack values, so two views of the same texture can differ
/// only there.
pub(crate) fn placed_desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if first == 0 || d.dimension == BUFFER {
        return placed_bytes(desc);
    }
    let whole = placed_bytes(desc)?;
    let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
        return Some(whole);
    };
    let bytes = t.planes[0].layout.bytes_from(first);
    Some(bytes.next_multiple_of(t.alignment.max(1)).min(whole))
}

/// The first mip a placed texture's view shows. Every view kind with
/// levels has it in the same word (2D, 2D array, 3D, cube, cube array), and
/// the title's rewrite after a mip swap (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC510) writes it into each: a 2D array view also for a texture of
/// one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    const TEXTURE_3D: u32 = 8;
    const TEXTURE_CUBE: u32 = 9;
    const TEXTURE_CUBE_ARRAY: u32 = 10;
    match *view {
        [
            _,
            TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY,
            _,
            _,
            first,
            ..,
        ] => first.min(15),
        _ => 0,
    }
}

pub(super) fn parse_texture_at_cache(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// Opt-in per-thread cache for [`texture_at`] (`LARP_TEXTURE_AT_CACHE`, default
/// off / `0`; `1`/`on`/`true`/`yes` enables).
pub(super) fn texture_at_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_texture_at_cache(
            luna_core::config::env_var_result("TEXTURE_AT_CACHE")
                .ok()
                .as_deref(),
        );
        if on {
            tracing::info!(
                "resource: LARP_TEXTURE_AT_CACHE=1, per-thread texture_at cache enabled"
            );
        }
        on
    })
}

/// Maximum entries kept per thread in [`TextureAtCache`] before clearing.
pub(super) const TEXTURE_AT_TLS_MAX: usize = 16_384;

/// Bounded per-thread cache mapping canonicalized `(address, placed_desc_key)`
/// to `PLACED_TEXTURES` entries (`PLACED_TEXTURES` is append-only for the life
/// of the process).
pub(super) struct TextureAtCache {
    pub(super) entries: crate::host::FastMap<(u64, [u32; 14]), usize>,
    pub(super) max: usize,
}

impl TextureAtCache {
    pub(super) fn new(max: usize) -> Self {
        Self {
            entries: crate::host::FastMap::default(),
            max,
        }
    }

    pub(super) fn get_or_insert_with(
        &mut self,
        address: u64,
        key: [u32; 14],
        lookup: impl FnOnce(u64, &[u32; 14]) -> Option<usize>,
    ) -> Option<usize> {
        if let Some(&r) = self.entries.get(&(address, key)) {
            return Some(r);
        }
        let r = lookup(address, &key)?;
        if self.entries.len() >= self.max {
            self.entries.clear();
        }
        self.entries.insert((address, key), r);
        Some(r)
    }
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
///
/// With `LARP_TEXTURE_AT_CACHE=1` (opt-in, default off), each recording thread
/// caches canonicalized `(address, placed_desc_key(desc)) -> This` entries
/// locally to avoid locking `PLACED_TEXTURES` and walking its 15-word
/// `BTreeMap` on repeated draws. `PLACED_TEXTURES` is append-only for the
/// lifetime of the process, so cached non-null pointers remain valid for the run.
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_desc_key(desc);
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock_or_poison();
        if seen.insert((address, raw)) {
            let others = seen
                .range((address, [0; 14])..=(address, [u32::MAX; 14]))
                .filter(|(_, r)| {
                    let mut blank = *r;
                    blank[1] = 0;
                    blank[13] = 0;
                    blank == key
                });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if !texture_at_cache_on() {
        return texture_at_table(address, &key);
    }
    thread_local! {
        static SEEN: std::cell::RefCell<TextureAtCache> =
            std::cell::RefCell::new(TextureAtCache::new(TEXTURE_AT_TLS_MAX));
    }
    SEEN.with(|s| {
        s.borrow_mut()
            .get_or_insert_with(address, key, |a, k| {
                texture_at_table(a, k).map(|p| p as usize)
            })
            .map(|r| r as This)
    })
}

pub(super) fn same_uav_texture(written: &ResourceDesc, view_res: &ResourceDesc) -> bool {
    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
    if written.dimension != view_res.dimension
        || written.width != view_res.width
        || written.height != view_res.height
        || written.depth_or_array_size != view_res.depth_or_array_size
        || (view_res.mip_levels != 0 && written.mip_levels != view_res.mip_levels)
        || written.sample_count > 1
        || view_res.sample_count > 1
        || written.flags & ALLOW_UNORDERED_ACCESS == 0
    {
        return false;
    }
    let wf = pc_format(written.format);
    let vf = pc_format(view_res.format);
    if vf == 0 || wf == vf {
        return true;
    }
    let typeless = family(wf) == wf && family(wf + 1) == wf;
    typeless && family(vf) == wf
}

/// Resolves the resource for a placed texture UAV at `address` with resource
/// description `desc`: reuses a matching UAV-enabled title texture at `address`
/// if present, otherwise creates or returns the placed texture ensuring
/// `ALLOW_UNORDERED_ACCESS`.
pub(crate) fn uav_texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    if address == 0 {
        return None;
    }
    // SAFETY: 56 bytes in the description's layout.
    let read = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if read.dimension == BUFFER {
        return None;
    }
    {
        let targets = TARGETS_AT.lock_or_poison();
        if let Some(&written) = targets.get(&address) {
            let written = written as This;
            if same_uav_texture(&resource(written).desc, &read) {
                return Some(written);
            }
        }
    }
    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
    let mut uav_desc = *desc;
    uav_desc[12] |= ALLOW_UNORDERED_ACCESS;
    if uav_desc[9] == 0 {
        uav_desc[9] = 1;
    }
    texture_at(address, &uav_desc)
}

/// [`texture_at`] from the shared `PLACED_TEXTURES` table (expects
/// canonicalized `desc` from [`placed_desc_key`]).
pub(super) fn texture_at_table(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut map = PLACED_TEXTURES.lock_or_poison();
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d1 = ResourceDesc1::from_desc(d);
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d1,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    // Views placed at the memory of the title's own object there show what
    // that object's events put there: so does this texture's host copy.
    if fills(&d) {
        let covered = ADDRESSED
            .lock_or_poison()
            .get(&address)
            .into_iter()
            .flatten()
            .any(|&o| {
                evented(o as This)
                    && footprint(&resource(o as This).desc).is_some_and(|f| within(out, f.size))
            });
        if covered {
            resource(out)
                .host
                .evented
                .store(true, std::sync::atomic::Ordering::Relaxed);
            crate::texevents::object_created(out, Creation::PlacedView);
        }
    }
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    let made = hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        crate::barriers::state_layout(state),
        clear,
        &[],
        true,
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Heap);
    }
    made
}

pub(super) extern "system" fn resource_query(
    this: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(super) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
pub(super) extern "system" fn map(
    this: This,
    _sub: u32,
    read: *const c_void,
    out: *mut *mut u8,
) -> HRESULT {
    // An object at a loaded handle has no memory: the title's use of the
    // pointer faults at the instruction that names the reader (said here
    // first, counted).
    if let Backing::Handle(handle) = resource(this).backing {
        crate::mips::object_mapped(handle);
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(handle as *mut u8) };
        }
        return S_OK;
    }
    if !out.is_null() {
        // A buffer at a piece's address (`crate::pieces`): its system copy.
        let data = resource(this).data();
        let data =
            if resource(this).desc.dimension == BUFFER && crate::pieces::holds(data as u64, 1) {
                crate::pieces::readable(
                    data as u64,
                    resource(this).desc.width,
                    crate::pieces::Reader::Map,
                ) as *mut u8
            } else {
                data
            };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
        // A texture's map opens (its Unmap is the event, `crate::texevents`).
        if resource(this).desc.dimension != BUFFER {
            crate::texevents::object_mapped(this);
        }
        // A read lock of a texture the GPU writes: answered with its
        // readback buffer (`crate::copyback::mapped`).
        if resource(this).desc.dimension != BUFFER
            && let Some(buffer) = crate::copyback::mapped(this, read, out)
        {
            // SAFETY: as above.
            unsafe { out.write(buffer) };
        }
    }
    S_OK
}
/// A texture's Unmap after a lock that may have written it is the title's
/// statement that its memory holds new contents (`crate::texevents`); the
/// written range is not used (the title passes none for textures).
pub(super) extern "system" fn unmap(this: This, _sub: u32, _written: *const c_void) {
    if resource(this).desc.dimension != BUFFER
        && !matches!(resource(this).backing, Backing::Handle(_))
    {
        crate::texevents::object_unmapped(this);
    }
}
pub(super) extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

pub(super) extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    // (An object at a loaded handle answers with the handle: no title code
    // left standing asks a loaded texture's object for it, and one not found
    // faults on the value.)
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 && !matches!(r.backing, Backing::Handle(_)) {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
            Backing::Handle(_) => "at a loaded handle".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
pub(super) extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}
