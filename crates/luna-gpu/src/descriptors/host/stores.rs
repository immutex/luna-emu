use super::*;

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (under vkd3d-proton an MMU fault and a submission that
/// never ends; breadcrumbs named a dispatch of CS_MinMaxDilate5x5 with
/// seven unordered access views of two 128x512 textures).
pub(crate) fn in_texture(
    d: &D3D12_RESOURCE_DESC,
    words: &[u32; 10],
    at: usize,
    unordered: bool,
) -> bool {
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let within = |first: u32, count: u32, of: u32| {
        first < of && (count == u32::MAX || (count > 0 && count <= of - first))
    };
    let dimension = words[1];
    let ok = if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            // Texture2DMSArray: slice range (also RTV dim 7 = Texture3D,
            // whose mip/first-W-slice pass the same within()).
            7 => within(words[at], words[at + 1], depth),
            _ => true,
        }
    } else {
        match dimension {
            // Texture1D, Texture2D, Texture3D, a cube.
            2 | 4 | 8 | 9 => within(words[at], words[at + 1], mips),
            // Texture1D and Texture2D arrays.
            3 | 5 => {
                within(words[at], words[at + 1], mips)
                    && within(words[at + 2], words[at + 3], depth)
            }
            // Texture2DMSArray: slice range.
            7 => within(words[at], words[at + 1], depth),
            // TextureCubeArray: mip range, then faces (6 per cube).
            10 => {
                within(words[at], words[at + 1], mips) && {
                    let (first, num) = (words[at + 2], words[at + 3]);
                    first < depth
                        && (num == u32::MAX
                            || (num > 0
                                && u64::from(first) + 6 * u64::from(num) <= u64::from(depth)))
                }
            }
            _ => true,
        }
    };
    if !ok {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                view = ?words,
                width = d.Width,
                height = d.Height,
                depth_or_array = d.DepthOrArraySize,
                mips = d.MipLevels,
                format = d.Format.0,
                "texture view: of a mip or slice its host texture does not have, left null"
            );
        }
    }
    ok
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe {
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(desc).cast::<u8>(),
            words.as_mut_ptr().cast::<u8>(),
            n,
        )
    };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong
/// (counted by pair in the format views' line).
pub(super) fn fits(
    d: &D3D12_RESOURCE_DESC,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
    casts: &[u32],
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "texture view: the host does not allow it for its texture, not made"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = crate::resource::is_typeless(own);
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(
            view,
            own,
            "texture view: its format is of another family than its texture's, not made"
        );
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        #[cfg(feature = "diagnostics")]
        if view != own {
            crate::formatviews::same_family(own, view);
        }
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

/// Whether the host supports typed unordered access views in `format`
/// (asked once per format; a device constant).
pub(super) fn typed_store(format: u32) -> bool {
    fn query(format: u32) -> bool {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: DXGI_FORMAT(format as i32),
            ..Default::default()
        };
        host().is_some_and(|h| {
            // SAFETY: a plain query into a struct of its size.
            unsafe {
                h.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            }
            .is_ok()
                && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        })
    }
    static KNOWN: [std::sync::OnceLock<bool>; 256] = [const { std::sync::OnceLock::new() }; 256];
    match usize::try_from(format) {
        Ok(idx) if idx < 256 => *KNOWN[idx].get_or_init(|| query(format)),
        _ => query(format),
    }
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
pub(super) fn stores(format: u32, unordered: bool) -> bool {
    if !unordered || typed_store(format) {
        return true;
    }
    once!(
        format,
        "unordered texture view: in a format the host cannot store, its writes are dropped"
    );
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
pub(super) fn twin_uav(
    d: &D3D12_RESOURCE_DESC,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
pub(super) fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// A sampler's record in a heap of views: the title's view heap lies in
/// its frame allocator memory, so a slot can hold a sampler record left
/// from earlier use. D3D12 allows `CreateSampler` only in a sampler heap;
/// on AMD (RX 9070 XT) it writes over a CPU descriptor entry in a
/// GPU-invisible heap, and the later copy faults. A sampler is never read
/// through a view-heap slot, so give a null view there instead.
/// Ported from ReVIctory c8e29fa (staticman256, 2026-12-03,
/// victory-gpu/src/descriptor/host.rs).
pub(super) fn sampler_in_views(view: &View, place: &'static str) -> bool {
    if !matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
        return false;
    }
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if seen <= 16 || seen.is_power_of_two() {
        tracing::warn!(
            seen,
            place,
            "a sampler's record in a heap of views: a null view there instead"
        );
    }
    true
}
