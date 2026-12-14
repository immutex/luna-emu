use super::census::*;
use super::committed::*;
use super::desc::*;
use super::memory::*;
use super::placed2::*;
use super::twins::*;
use super::*;

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for a texture described by `desc`.
pub(super) fn host_bytes(desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: a plain query on a live device.
    unsafe {
        host.device
            .GetResourceAllocationInfo(0, &[desc])
            .SizeInBytes
    }
}

impl HostTexture {
    /// The host copy of a title texture, made in host layout `layout`.
    pub(super) fn new(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        layout: u32,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let bytes = host_bytes(desc);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            layouts: std::sync::Mutex::new(Layouts::new(layout)),
            shape: shape_of(&texture, &desc),
            dims: [desc.Width.min(u32::MAX as u64) as u32, desc.Height],
            texture,
            bytes,
            flags: desc.Flags.0 as u32,
            filled: false,
            pool_span: None,
            fed: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
        }
    }

    /// A texture of the layer's own that rests in legacy state `rest`
    /// ([`HostTexture::rest`]).
    pub(super) fn own(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        rest: u32,
    ) -> HostTexture {
        let mut own = HostTexture::new(texture, crate::barriers::LAYOUT_COMMON);
        own.rest = Some(rest);
        own
    }

    /// The host copy of a resource object at a loaded handle
    /// (`crate::mips`): the handle's own texture, which rests in `rest`
    /// ([`HostTexture::rest`]). Its bytes on the card are counted with the
    /// handle's texture (`crate::texevents`), not here.
    pub(super) fn at_handle(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        rest: u32,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let mut own = HostTexture::own(texture, rest);
        HOST_TEXTURES[1].fetch_sub(own.bytes, Relaxed);
        own.bytes = 0;
        own
    }

    /// The state it rests in, if it is a texture of the layer's own
    /// ([`HostTexture::rest`]).
    pub(crate) fn rest(&self) -> Option<u32> {
        self.rest
    }

    /// Alias-pool heap footprint if this texture lives in `crate::poolheap`.
    pub(crate) fn pool_span(&self) -> Option<&std::sync::Arc<PoolSpan>> {
        self.pool_span.as_ref()
    }

    /// The layout each of its subresources has after the lists submitted
    /// so far ([`HostTexture::layouts`]), as barrier ranges: the whole
    /// texture, or each subresource by its index.
    pub(crate) fn layouts(&self) -> Vec<([u32; 6], u32)> {
        self.layouts.lock_or_poison().ranges()
    }

    /// The first subresource's submitted layout, without building ranges.
    pub(crate) fn first_layout(&self) -> Option<u32> {
        Some(self.layouts.lock_or_poison().first_layout())
    }

    /// Snapshot of the current submitted subresource layouts.
    pub(crate) fn snapshot_layouts(&self) -> Layouts {
        self.layouts.lock_or_poison().clone()
    }

    /// A barrier of the title's in a list now submitted leaves the
    /// subresources `sub` (a barrier's range) in host layout `layout`.
    pub(crate) fn stated(&self, sub: [u32; 6], layout: u32) {
        self.layouts.lock_or_poison().apply(self.shape, sub, layout);
    }

    /// Its mips, array slices and planes.
    pub(crate) fn shape(&self) -> [u32; 3] {
        self.shape
    }

    /// Its width and height in texels, as made.
    pub(crate) fn dims(&self) -> [u32; 2] {
        self.dims
    }

    /// The formats outside its family it was made castable to
    /// ([`HostTexture::casts`]).
    pub(crate) fn casts(&self) -> &[u32] {
        &self.casts
    }

    /// A view in one of its castable formats was made of it: counted once.
    pub(crate) fn note_cast_view(&self) {
        if !self
            .cast_viewed
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            crate::formatviews::add(crate::formatviews::N::AliveViewed, 1);
        }
    }

    /// The host texture's resource flags ([`HostTexture::flags`]).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Whether its contents come from title memory: the host GPU neither
    /// renders to it nor writes it (no target, depth or unordered access
    /// flag), as `crate::texture::title_written` asks the texture.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_written(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        self.flags & TARGET_DEPTH_UNORDERED == 0
    }

    /// Whether its contents go up at the title's events ([`HostTexture::fed`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Its contents go up at the title's events from now on; whether they
    /// did before.
    pub(crate) fn feed(&self) -> bool {
        self.fed.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Diagnostics: a list records it in a write state ([`HostTexture::list_wrote`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_list_write(&self) {
        self.list_wrote
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: whether a list recorded it in a write state since the
    /// last ask.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_write(&self) -> bool {
        self.list_wrote
            .swap(false, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if !self.casts.is_empty() {
            use crate::formatviews::{N, sub};
            sub(N::Alive, 1);
            sub(N::AliveBytes, self.bytes);
            if self.cast_viewed.load(Relaxed) {
                sub(N::AliveViewed, 1);
            }
        }
    }
}

/// Computes `[mips, array_slices_or_1, planes]` for host resource description
/// `desc` and format `plane_count`.
pub(crate) fn texture_shape_with_planes(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    plane_count: u8,
) -> [u32; 3] {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.DepthOrArraySize)
    };
    [
        u32::from(desc.MipLevels).max(1),
        slices.max(1),
        u32::from(plane_count).max(1),
    ]
}

/// Total subresource count `[mips, slices, planes]` (`mips * slices * planes`),
/// returning `None` on overflow.
pub(crate) fn subresource_total(shape: [u32; 3]) -> Option<u32> {
    shape[0].checked_mul(shape[1])?.checked_mul(shape[2])
}

/// The mips, array slices (one for a volume) and planes of host texture
/// `texture`, of description `desc`.
pub(crate) fn shape_of(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> [u32; 3] {
    texture_shape_with_planes(desc, plane_count(texture, desc.Format))
}

/// How many planes `format` has on this device, asked once per format
/// (a device constant; the per-texture query was hundreds of redundant
/// `CheckFeatureSupport` calls per run).
fn plane_count(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> u8 {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, ID3D12Device,
    };
    fn query(
        texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    ) -> u8 {
        let mut info = D3D12_FEATURE_DATA_FORMAT_INFO {
            Format: format,
            PlaneCount: 1,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain queries: the texture's device, and a format's planes
        // into a structure of the given size.
        unsafe {
            if texture.GetDevice(&mut device).is_ok()
                && let Some(device) = &device
            {
                let asked = device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_INFO,
                    (&raw mut info).cast(),
                    size_of_val(&info) as u32,
                );
                if asked.is_err() {
                    info.PlaneCount = 1;
                }
            }
        }
        info.PlaneCount
    }
    static PLANES: [std::sync::OnceLock<u8>; 256] = [const { std::sync::OnceLock::new() }; 256];
    match usize::try_from(format.0) {
        Ok(idx) if idx < 256 => *PLANES[idx].get_or_init(|| query(texture, format)),
        _ => query(texture, format),
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory lines.
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock_or_poison().len() as u64
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let host = hosted(this, true)?.copy;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.copy)
}

/// A title texture's host side. Set `need_twin` for a use that may
/// address the unordered-access backing, before a descriptor is published
/// or a depth/twin copy is recorded.
pub(crate) fn host_side(this: This, need_twin: bool) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted_with_twin(this, true, need_twin)
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null()
        && resource(this)
            .host
            .host_written
            .load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    !this.is_null()
        && !resource(this)
            .host
            .host_written
            .swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    resource(this)
        .host
        .made
        .lock_or_poison()
        .as_ref()
        .map(|made| made.copy.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.copy)
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
pub(super) fn host_desc(desc: &ResourceDesc) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. With the formats outside its
/// family it is castable to (`crate::formatviews::casts_for`; `title`: the
/// title's own castable list, none for a texture that is never castable: one
/// made for views placed in memory). A title texture's is made through
/// `ID3D12Device10` in host layout `state` (the title's barriers name it,
/// `crate::barriers`), with that list where the host casts, and without it
/// (and none) where it does not or refuses it; one made for views placed in
/// memory is the layer's own, placed in a heap in legacy state `state`.
/// `at`: the address of a title's object at an address (0: none): one in
/// the alias pool is placed in the pool's heap where its host copies share
/// memory (`crate::poolheap`), else and otherwise committed.
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    at: usize,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    Box<[u32]>,
    Option<PoolPlace>,
)> {
    // (The description it is made with: [`host_desc`].)
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = host_desc(desc);
    // The title's 4K interface targets, half size on a card short of
    // memory with a 1080p output (upstream #5694,
    // `crate::output_mode::ui_half`).
    let half = title.is_some()
        && crate::output_mode::ui_half::wanted_now(
            d.width,
            d.height,
            d.format,
            d.flags,
            d.mip_levels,
            at,
        );
    if half {
        (d.width, d.height) = crate::output_mode::ui_half::HALF;
    }
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // For `crate::host::note_texture`: a title's texture object, or one made
    // for a texture the title placed in memory itself.
    let what = if title.is_some() {
        "texture"
    } else {
        "placed texture"
    };
    let name = |t: &ID3D12Resource, castable: bool| {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}{}",
                d.width,
                d.height,
                d.format,
                d.flags,
                if castable { " castable" } else { "" }
            )
        });
    };
    // A texture the title placed ([`placed_host_texture`]): a piece of a
    // heap that stays (`crate::texheap`), not a committed texture of its
    // own, which the title's streaming would make by the thousand a second.
    let Some(title) = title else {
        let _zone = luna_tracy::zone!("host texture: placed in a heap");
        let state = D3D12_RESOURCE_STATES(crate::host::legal_for(
            d.flags,
            crate::host::texture_state(state),
        ) as i32);
        let texture = crate::texheap::texture(host, (&raw const d).cast(), state)?;
        name(&texture, false);
        crate::host::note_texture(what, &texture);
        return Some((texture, Box::default(), None));
    };
    let device = host.device10()?;
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && crate::formatviews::casting().is_none() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let pool_place: std::cell::RefCell<Option<PoolPlace>> = std::cell::RefCell::new(None);
    let in_pool = if at != 0 {
        crate::poolheap::texture(at, &plain)
    } else {
        None
    };
    // A 4K depth and stencil target outside the alias pool, half size
    // with the interface targets (upstream #5694's second commit); the
    // one laid out in the pool, which the interface draws with, keeps
    // its size.
    let half_depth = in_pool.is_none()
        && crate::output_mode::ui_half::depth_wanted_now(
            d.width,
            d.height,
            d.format,
            d.flags,
            d.mip_levels,
        );
    let desc1 = if half_depth {
        D3D12_RESOURCE_DESC1 {
            Width: crate::output_mode::ui_half::HALF.0,
            Height: crate::output_mode::ui_half::HALF.1,
            ..desc1
        }
    } else {
        desc1
    };
    let make = |casts: &[u32]| {
        let formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> = casts
            .iter()
            .map(|&f| windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32))
            .collect();
        let mut texture: Option<ID3D12Resource> = None;
        if let Some(place) = &in_pool {
            let offset = match place {
                crate::poolheap::Where::Placed(_, offset) => *offset,
                crate::poolheap::Where::Tiled(..) => 0,
            };
            let made = match place {
                crate::poolheap::Where::Placed(pool_heap, offset) => {
                    let _zone = luna_tracy::zone!("host texture: CreatePlacedResource2");
                    // SAFETY: as the committed creation below, in a live heap at
                    // an offset of its layout's.
                    unsafe {
                        device.CreatePlacedResource2(
                            pool_heap,
                            *offset,
                            &desc1,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
                crate::poolheap::Where::Tiled(..) => {
                    let _zone = luna_tracy::zone!("host texture: CreateReservedResource2");
                    // A reserved texture is made from the plain description
                    // in 64 KiB tiles of undefined swizzle, no alignment
                    // (`crate::poolheap::reserved_desc`).
                    let reserved = crate::poolheap::reserved_desc(&plain);
                    // SAFETY: as the committed creation below, a texture
                    // in 64 KiB tiles; its tiles are mapped before any
                    // list that uses it runs (`crate::poolheap::map`).
                    unsafe {
                        device.CreateReservedResource2(
                            &reserved,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                            None::<&ID3D12ProtectedResourceSession>,
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
            };
            // Flight trail (loading-crash hunt): this funnel previously
            // had none, leaving the causal window unobserved for the
            // title/pool creations.
            crate::host::trail(|| {
                format!(
                    "title texture made {} {}x{}x{} dim={} mips={} fmt={} layout={state} casts={} -> {:?}",
                    if matches!(place, crate::poolheap::Where::Tiled(..)) {
                        "tiled"
                    } else {
                        "placed"
                    },
                    desc1.Width,
                    desc1.Height,
                    desc1.DepthOrArraySize,
                    desc1.Dimension.0,
                    desc1.MipLevels,
                    desc1.Format.0,
                    casts.len(),
                    made.as_ref().err()
                )
            });
            let held = |t: &ID3D12Resource| match place {
                crate::poolheap::Where::Placed(pool_heap, _) => crate::poolheap::hold(t, pool_heap),
                crate::poolheap::Where::Tiled(pool_heap, tiles) => {
                    crate::poolheap::map(t, pool_heap, tiles)
                }
            };
            match (made, texture.take()) {
                (Ok(()), Some(t)) if held(&t) => {
                    use windows::core::Interface as _;
                    *pool_place.borrow_mut() = Some(match place {
                        crate::poolheap::Where::Placed(pool_heap, offset) => {
                            PoolPlace::Placed(pool_heap.as_raw() as usize, *offset)
                        }
                        crate::poolheap::Where::Tiled(pool_heap, tiles) => PoolPlace::Tiled(
                            pool_heap.as_raw() as usize,
                            std::sync::Arc::clone(tiles),
                        ),
                    });
                    return Ok(Some(t));
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a texture of the alias pool could not be placed in the pool's heap: committed instead (said \
                             once; counted)"
                        );
                    });
                }
            }
        }
        let _zone = luna_tracy::zone!("host texture: CreateCommittedResource3");
        // SAFETY: a description of the host's layout, a clear value of the
        // same (format, then color or depth and stencil), the formats as
        // many as given; the out pointer is ours.
        let made = unsafe {
            device.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                D3D12_BARRIER_LAYOUT(state as i32),
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                None::<&ID3D12ProtectedResourceSession>,
                (!formats.is_empty()).then_some(formats.as_slice()),
                &mut texture,
            )
        };
        crate::host::trail(|| {
            format!(
                "title texture made committed {}x{}x{} dim={} mips={} fmt={} layout={state} casts={} -> {:?}",
                desc1.Width,
                desc1.Height,
                desc1.DepthOrArraySize,
                desc1.Dimension.0,
                desc1.MipLevels,
                desc1.Format.0,
                casts.len(),
                made.as_ref().err()
            )
        });
        made.map(|()| texture)
    };
    let mut made = make(&casts);
    if !casts.is_empty() && !matches!(made, Ok(Some(_))) {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "format views: the host refused a castable texture; made without the list, its views in another \
                 format copied into (said once; counted)"
            );
        });
        casts.clear();
        made = make(&casts);
    }
    match made {
        Ok(Some(t)) => {
            let pool_place = pool_place.into_inner();
            // (One placed in the alias pool's heap is counted with the heap.)
            if pool_place.is_none() {
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &t);
                if let Some(priority) = crate::residency::for_texture_flags(d.flags) {
                    crate::residency::set_resource(&host.device, &t, priority);
                }
            }
            name(&t, !casts.is_empty());
            crate::host::note_texture(what, &t);
            if half || half_depth {
                crate::output_mode::ui_half::halved(&t);
            }
            Some((t, casts.into_boxed_slice(), pool_place))
        }
        made => {
            tracing::warn!(error = ?made.err(), desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_)))
        .then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}
