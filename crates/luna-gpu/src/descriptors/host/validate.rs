use super::*;

/// Maximum end byte offset for element-placed buffer SRVs on Microsoft's
/// D3D12 runtime (`crate::byteviews`: measured on D3D12Core 10.0.26100.9278
/// and Agility SDK 1.620.2, where views ending at `0xFFFFFFC0` succeed and
/// `0xFFFFFFF0` remove the device; UAVs and vkd3d-proton under Wine are not
/// held to it).
pub(super) const LEGACY_SRV_END: u64 = 0xFFFF_FFC0;

/// Computes clamped `NumElements` for a raw buffer SRV (`unordered = false`)
/// or UAV (`unordered = true`).
///
/// Yields `0` (so `raw_at`/`raw_uav_at` yields a null view) when `len < 4`
/// (previously clamped to at least 1 element) or no 4-byte element fits
/// before the addressable end; all callers pass multiples of 16. Non-Wine
/// non-byte-offset SRVs cap addressable width at [`LEGACY_SRV_END`], while
/// UAVs, byte-offset SRVs, and Wine (`vkd3d-proton`) use full buffer width.
pub(super) fn raw_buffer_elements(
    width: u64,
    offset: u64,
    len: u64,
    unordered: bool,
    byteviews_supported: bool,
    on_wine: bool,
) -> u32 {
    let legacy = !unordered && !byteviews_supported && !on_wine;
    let end_limit = if legacy { LEGACY_SRV_END } else { u64::MAX };
    let capped_width = width.min(end_limit);
    let avail = capped_width.saturating_sub(offset) / 4;
    (len / 4).min(avail).min(u64::from(u32::MAX)) as u32
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
pub(super) fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
    unordered: bool,
) -> bool {
    let byteviews_supported = host().is_some_and(|h| crate::byteviews::supported(&h.device));
    buffer_view_ok_with_limit(
        format,
        first,
        count,
        stride,
        raw,
        width,
        unordered,
        byteviews_supported,
        crate::host::on_wine(),
    ) && (raw || stride > 0 || {
        // Typed views need the device's format support as well as a legal
        // byte range; an element size alone does not imply buffer support.
        // VKD3D-Proton derives the typed UAV bit from storage images, so on
        // Wine buffer UAVs use storage texel buffers (e.g. R32G32B32_FLOAT).
        let required = if unordered && !crate::host::on_wine() {
            D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
        } else {
            D3D12_FORMAT_SUPPORT1_BUFFER
        };
        buffer_format_support(format).0 & required.0 == required.0
    })
}

/// The host device's `D3D12_FORMAT_SUPPORT1` for `format`, queried once per
/// format for the process's host device.
pub(super) fn buffer_format_support(format: DXGI_FORMAT) -> D3D12_FORMAT_SUPPORT1 {
    static FORMATS: [std::sync::OnceLock<D3D12_FORMAT_SUPPORT1>; 256] =
        [const { std::sync::OnceLock::new() }; 256];
    let Some(slot) = FORMATS.get(format.0 as usize) else {
        return D3D12_FORMAT_SUPPORT1_NONE;
    };
    if let Some(&cached) = slot.get() {
        return cached;
    }
    let Some(host) = host() else {
        return D3D12_FORMAT_SUPPORT1_NONE;
    };
    *slot.get_or_init(|| {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: a plain query into our own structure.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if asked.is_ok() {
            support.Support1
        } else {
            D3D12_FORMAT_SUPPORT1_NONE
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn buffer_view_ok_with_limit(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
    unordered: bool,
    byteviews_supported: bool,
    on_wine: bool,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    let legacy = !unordered && !byteviews_supported && !on_wine;
    let end_limit = if legacy { LEGACY_SRV_END } else { u64::MAX };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width && end <= end_limit)
}

/// Bytes a typed buffer view reaches past the last element the title gave
/// it, within its host copy ([`elements_inside`] still bounds it there; owned
/// copies are whole 64 KiB). The console does not stop a typed access at the
/// view's last element: `CS_GenerateRayCoords` (022eb4531da1421b) appends
/// 80 x 46 ray-tile blocks to a two-class list of 80 x 45 entries a class, and
/// the classified reconstructions (d9978c76c746d809, 982f3cccd5c04294) read
/// them back by group. When every block is one class (open sky), 80 entries
/// land past the view. Dropped on the host (and read back as zeros), their
/// blocks were never rebuilt and kept the fog and clouds of two frames before:
/// squares in the sky while the camera turns.
pub(super) const VIEW_SLACK: u64 = 4096;

/// `count` elements of `element` bytes, and [`VIEW_SLACK`] bytes more.
pub(super) fn with_slack(count: u32, element: u64) -> u32 {
    if element == 0 || count == 0 {
        return count;
    }
    count.saturating_add(u32::try_from(VIEW_SLACK / element).unwrap_or(0))
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (and the slot was left null: every read of it zero). A
/// view with no element inside keeps its count (and is refused).
pub(super) fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null, and why (one of [`buffer_null`],
/// named as `crate::nullviews` names it). Told at each doubling of the
/// distinct views of a kind.
pub(super) fn left_null(
    _why: u8,
    _unordered: bool,
    _address: u64,
    _len: u64,
    _element: u64,
    _first: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        type Seen =
            std::collections::BTreeMap<(u8, bool, u64), std::collections::HashSet<(u64, u64)>>;
        static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
        let mut seen = SEEN.lock_or_poison();
        let views = seen.entry((_why, _unordered, _element)).or_default();
        if views.insert((_address, _len)) && views.len().is_power_of_two() {
            tracing::warn!(
                views = views.len(),
                unordered = _unordered,
                element = _element,
                first = _first,
                len = _len,
                address = format_args!("{_address:#x}"),
                "buffer views left null: {}",
                crate::nullviews::name(_why)
            );
        }
    }
}

/// Why a buffer view's host slot reads nothing, as `crate::nullviews`
/// counts it (its names there): no host copy of its memory; a typed view
/// not on an element of its copy, the copy a buffer of its own; the same
/// in the fed heap, with no buffer of those bytes on the
/// element's grid (`crate::shadow::Shadow::on_element`); a typeless typed view of channels under
/// 32 bits; no element; no element inside the copy; a raw view the host
/// refuses; another view the host refuses (format, stride); unordered
/// access to a copy shaders cannot write. Then two that are not made by
/// [`make`]: a structured view made structured as its bytes do not start
/// on 16 of its copy, which is not null but read through raw handles
/// (`crate::nullviews::MISMATCH`); a root view not on 16 bytes whose
/// program adds no bias to its offsets (`crate::draw`, root SRVs).
/// Diagnostics: why the buffer view being made reads nothing
/// (`crate::nullviews`, one of [`buffer_null`]), counted for the path
/// making it.
pub(super) fn null_buffer(_why: u8) {
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made_null(_why);
}

/// Whether a structured view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) is left structured by
/// [`raw_window`] for its start alone: whole dwords, but not starting on
/// 16 bytes.
#[cfg(feature = "diagnostics")]
pub(super) fn structured_off_16(offset: u64, first: u64, count: u32, stride: u32) -> bool {
    let bytes = u64::from(count) * u64::from(stride);
    stride != 0
        && bytes.is_multiple_of(4)
        && u32::try_from(bytes / 4).is_ok()
        && first
            .checked_mul(u64::from(stride))
            .and_then(|b| b.checked_add(offset))
            .is_some_and(|start| !start.is_multiple_of(16))
}

/// Diagnostics: a buffer view made (`crate::nullviews::BUFFER_HOW`), from
/// the title's description `title` with `format`: as a raw view from the
/// 16 bytes at or below an untyped view's bytes, by the bytes it begins
/// early (`shift`, see `raw_window`), a structured view's and the title's
/// raw view's apart; else by the description. A structured view left
/// structured for its start alone (none is: `raw_window` takes any start on
/// 4) is noted as read through raw handles (`crate::nullviews::MISMATCH`)
/// for the stage that reads it.
#[cfg(feature = "diagnostics")]
pub(super) fn made_how(
    unordered: bool,
    format: DXGI_FORMAT,
    title: (u64, u32, u32, bool),
    shift: Option<u32>,
    offset: u64,
) {
    use crate::nullviews as n;
    let (first, count, stride, title_raw) = title;
    let how = if let Some(shift) = shift {
        let by = (shift / 4) as usize;
        if title_raw {
            n::HOW_RAW + by
        } else {
            n::HOW_STRUCTURED_RAW + by
        }
    } else if format == DXGI_FORMAT_UNKNOWN && stride > 0 {
        if structured_off_16(offset, first, count, stride) {
            n::made(n::MISMATCH);
            n::HOW_STRUCTURED_OFF_16
        } else {
            n::HOW_STRUCTURED_OTHER
        }
    } else {
        n::HOW_TYPED
    };
    n::BUFFER_HOW[usize::from(unordered)][how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Diagnostics: which refusal of [`buffer_view_ok`] a view met.
pub(super) fn refusal(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    raw: bool,
    unit: u64,
    width: u64,
) -> u8 {
    use buffer_null as w;
    let f = format.0 as u32;
    if count == 0 {
        w::NO_ELEMENTS
    } else if first.saturating_mul(unit.max(1)) >= width {
        w::PAST_END
    } else if raw {
        w::RAW_REFUSED
    } else if f != 0 && crate::resource::family(f) == f && crate::resource::family(f + 1) == f {
        w::TYPELESS
    } else {
        w::REFUSED
    }
}

/// The typed format a typed shader view of a typeless format is made in,
/// for the typeless formats of 32-bit channels (R32G32B32A32, R32G32B32,
/// R32G32, R32): its float one. The host takes no typeless typed view;
/// translated shaders declare every typed buffer they read with float
/// channels (`luna-shader` `emit/lower.rs`, `buffer_load_format_*`),
/// and a load of 32-bit channels converts nothing whatever the number
/// format, so the float format gives the shader the title's bits as any
/// of the family would. Narrower typeless formats (whose number format
/// changes the values) are left refused.
pub(super) fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}
