use super::committed::*;
use super::desc::*;
use super::hosted::*;
use super::memory::*;
use super::*;

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in
/// `LAYOUT_UNORDERED_ACCESS` (via `CreateCommittedResource3` when
/// `ID3D12Device10` is available, or legacy `UNORDERED_ACCESS` otherwise),
/// and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    /// The colour texture.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// Cached copyable footprints for the stencil plane's mips and slices
    /// in [`Twin::through`], computed once at twin creation.
    pub(crate) through_rows:
        Box<[windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT]>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
    /// True iff `colour` (and `plane`, when present) were created via
    /// `ID3D12Device10::CreateCommittedResource3(LAYOUT_UNORDERED_ACCESS)` and
    /// must therefore use purely Enhanced Texture barriers instead of legacy
    /// `ResourceBarrier`.
    pub(crate) enhanced: bool,
    /// Diagnostics: `colour` and `plane` were handed out for an unordered
    /// access view or an unordered access barrier ([`twin_resource`],
    /// [`twin_plane_resource`]) since they were made: what shaders write a
    /// twin through. For the memory line ([`census`]): twins made with
    /// their depth texture that nothing ever asked for.
    #[cfg(feature = "diagnostics")]
    pub(super) asked: [std::sync::atomic::AtomicBool; 2],
}

impl Twin {
    /// Marks this twin's colour (and optional plane) textures as referenced by
    /// a UAV barrier for diagnostics census reporting.
    pub(crate) fn note_uav(&self) {
        #[cfg(feature = "diagnostics")]
        {
            self.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
            if self.plane.is_some() {
                self.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The twin's texture, for the unordered access views of `this`.
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let twin = host_side(this, true)?.twin;
    #[cfg(feature = "diagnostics")]
    if let Some(t) = &twin {
        t.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let twin = host_side(this, true)?.twin;
    let twin = twin?;
    #[cfg(feature = "diagnostics")]
    if twin.plane.is_some() {
        twin.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

#[derive(Clone, Copy)]
pub(super) struct TwinFormat {
    pub(super) colour: u32,
    pub(super) stencil: bool,
}

pub(super) fn twin_format(desc: &ResourceDesc) -> Option<TwinFormat> {
    const DEPTH_AND_UNORDERED: u32 = 6;
    if desc.dimension == BUFFER
        || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED
        || desc.sample_count > 1
    {
        return None;
    }
    match family(pc_format(desc.format)) {
        // R32 and R16 typeless: the families of the single-plane depth formats.
        colour @ (39 | 53) => Some(TwinFormat {
            colour,
            stencil: false,
        }),
        // R32G8X24 and R24G8 typeless: R8-typeless stencil twin.
        19 | 44 => Some(TwinFormat {
            colour: 60,
            stencil: true,
        }),
        _ => None,
    }
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. Without a twin such views stay null.
pub(super) fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    format: TwinFormat,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    let stencil = format.stencil;
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = format.colour;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let device10 = host.device10();
    let enhanced = device10.is_some();
    let make_twin_res = |desc: &ResourceDesc| -> windows::core::Result<Option<ID3D12Resource>> {
        let mut texture: Option<ID3D12Resource> = None;
        if let Some(device10) = device10 {
            // SAFETY: `ResourceDesc` matches `D3D12_RESOURCE_DESC`'s layout (as in `host_texture`).
            let plain = unsafe {
                std::ptr::from_ref(desc)
                    .cast::<D3D12_RESOURCE_DESC>()
                    .read()
            };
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
            // SAFETY: enhanced-barrier texture created directly in LAYOUT_UNORDERED_ACCESS
            // so `barriers.rs`, `twin_copy`, and `twin_out` use purely Enhanced Texture barriers.
            unsafe {
                device10.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc1,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    None,
                    None,
                    None,
                    &mut texture,
                )?;
            }
            return Ok(texture);
        }
        // SAFETY: the description has the host layout, as in `host_texture`;
        // the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                std::ptr::from_ref(desc).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )?;
        }
        Ok(texture)
    };
    let texture = match make_twin_res(&d) {
        Ok(Some(texture)) => texture,
        Ok(None) => {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        }
        Err(e) => {
            tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        }
    };
    crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
    crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    crate::host::note_texture("depth twin", &texture);
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let (through, through_rows) = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
        let mut bytes = 0;
        // SAFETY: a plain query; `rows` has `planes` entries and `bytes` is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                Some(rows.as_mut_ptr()),
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(crate::hostmem::Pool::Textures, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        (Some(buffer), rows.into_boxed_slice())
    } else {
        (None, Vec::new().into_boxed_slice())
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    let plane = if stencil {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let texture = match make_twin_res(&d) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
                None
            }
        };
        texture.map(|texture| {
            crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
            crate::residency::set_resource(
                &host.device,
                &texture,
                crate::residency::Priority::Critical,
            );
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS)),
        through,
        through_rows,
        plane,
        enhanced,
        #[cfg(feature = "diagnostics")]
        asked: Default::default(),
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// Whether `format` is the typeless format of its family (a view of a
/// copy in it may name any format of the family).
pub(crate) fn is_typeless(format: u32) -> bool {
    family(format) == format && family(format + 1) == format
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
pub(super) fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}
