use super::*;

/// A null descriptor, as [`null_for`] writes it for a view or the sweep
/// (`sweep_stale_kept`) for a slot's signature ([`null_sig`]).
#[derive(Clone, Copy)]
pub(super) enum NullDesc {
    Constant,
    Shader(D3D12_SHADER_RESOURCE_VIEW_DESC),
    Unordered(D3D12_UNORDERED_ACCESS_VIEW_DESC),
}

/// First signature of a null texture shader view: one per title view
/// dimension 2..=10 ([`null_like_desc`]), so 7..=15.
pub(super) const NULL_SIG_TEX_SRV: u8 = 7;
/// First signature of a null texture unordered view: two (unsigned, float
/// channels) per dimension of [`NULL_UAV_DIMENSIONS`], so 16..=25.
pub(super) const NULL_SIG_TEX_UAV: u8 = 16;
/// The texture unordered view dimensions [`null_uav_texture_desc`] keeps;
/// any other is 2D.
pub(super) const NULL_UAV_DIMENSIONS: [D3D12_UAV_DIMENSION; 5] = [
    D3D12_UAV_DIMENSION_TEXTURE2D,
    D3D12_UAV_DIMENSION_TEXTURE1D,
    D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE3D,
];

/// One byte naming the null descriptor [`null_for`] writes for `view`, so a
/// slot can keep it and have it written later without the view
/// ([`null_desc_of_sig`]): the `NULL_KIND_*` of a constant, buffer or default
/// view, then the texture views' dimensions and channel classes. A texture
/// unordered view of the wrong dimension or class, or a buffer view where
/// the shader reads a texture, is a mismatch GPU-based validation reports.
pub(super) fn null_sig(view: &View) -> u8 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    match view {
        View::Unordered(r, _, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            null_kind_buf_uav(view)
        }
        View::Placed(true, resource, _) if resource[0] == 1 => null_kind_buf_uav(view),
        View::Unordered(_, _, desc) => null_sig_tex_uav(desc.map(|d| d[1]), unordered_format(view)),
        View::Placed(true, _, desc) => null_sig_tex_uav(Some(desc[1]), unordered_format(view)),
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            NULL_KIND_BUF_SRV
        }
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Shader(_, Some(desc)) => null_sig_tex_srv(desc[1]),
        View::Placed(false, _, desc) => null_sig_tex_srv(desc[1]),
        View::Constant(..) => NULL_KIND_CBV,
        _ => NULL_KIND_DEFAULT_SRV,
    }
}

/// [`null_sig`] of a texture shader view of the title's `dimension`.
pub(super) fn null_sig_tex_srv(dimension: u32) -> u8 {
    match dimension {
        2..=10 => NULL_SIG_TEX_SRV + (dimension - 2) as u8,
        _ => NULL_KIND_DEFAULT_SRV,
    }
}

/// [`null_sig`] of a texture unordered view of the title's `dimension` and
/// `format`.
pub(super) fn null_sig_tex_uav(dimension: Option<u32>, format: Option<u32>) -> u8 {
    let at = dimension
        .and_then(|d| NULL_UAV_DIMENSIONS.iter().position(|n| n.0 as u32 == d))
        .unwrap_or(0) as u8;
    NULL_SIG_TEX_UAV + 2 * at + u8::from(null_uav_format(format) == DXGI_FORMAT_R32_FLOAT)
}

/// The null descriptor of signature `sig` ([`null_sig`]); the default null
/// 2D view for one no view has.
pub(super) fn null_desc_of_sig(sig: u8) -> NullDesc {
    const TEX_SRV_END: u8 = NULL_SIG_TEX_SRV + 9;
    const TEX_UAV_END: u8 = NULL_SIG_TEX_UAV + 2 * NULL_UAV_DIMENSIONS.len() as u8;
    match sig {
        NULL_KIND_CBV => NullDesc::Constant,
        NULL_KIND_BUF_SRV => NullDesc::Shader(null_buffer_view_desc()),
        NULL_KIND_BUF_UAV => NullDesc::Unordered(null_uav_typed_buffer_desc(DXGI_FORMAT_R32_UINT)),
        NULL_KIND_BUF_UAV_FLOAT => {
            NullDesc::Unordered(null_uav_typed_buffer_desc(DXGI_FORMAT_R32_FLOAT))
        }
        NULL_KIND_BUF_UAV_RAW => NullDesc::Unordered(null_uav_raw_buffer_desc()),
        NULL_SIG_TEX_SRV..TEX_SRV_END => {
            let mut words = [0; 10];
            words[1] = u32::from(sig - NULL_SIG_TEX_SRV) + 2;
            NullDesc::Shader(null_like_desc(&words).unwrap_or_else(null_view_desc))
        }
        NULL_SIG_TEX_UAV..TEX_UAV_END => {
            let at = sig - NULL_SIG_TEX_UAV;
            let format = if at & 1 == 1 {
                DXGI_FORMAT_R32_FLOAT
            } else {
                DXGI_FORMAT_R32_UINT
            };
            NullDesc::Unordered(null_uav_texture_desc(
                NULL_UAV_DIMENSIONS[usize::from(at / 2)],
                format,
            ))
        }
        _ => NullDesc::Shader(null_view_desc()),
    }
}

/// The `NULL_KIND_*` a slot holding the null of signature `sig` has
/// (`HostHeap::null_kind`): texture nulls are [`NULL_KIND_OTHER`], as
/// [`null_kind_for`] has them.
pub(super) fn null_kind_of_sig(sig: u8) -> u8 {
    if sig <= NULL_KIND_BUF_UAV_FLOAT {
        sig
    } else {
        NULL_KIND_OTHER
    }
}

/// Writes the null descriptor `desc` at `at`.
pub(super) fn write_null(desc: NullDesc, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc,
    // and a zero location makes a null constant view.
    unsafe {
        match desc {
            NullDesc::Constant => {
                host.device.CreateConstantBufferView(
                    Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC::default()),
                    at,
                );
            }
            NullDesc::Shader(desc) => {
                host.device
                    .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
            }
            NullDesc::Unordered(desc) => host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                at,
            ),
        }
    };
    crate::shows::wrote(at, None, "null");
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(crate) fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_null(null_desc(view), at);
}

/// The title object may already have been freed when its staging slot retires.
/// Consult the host resource still owned by the slot if its view needs the dimension.
pub(crate) fn null_for_retired(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    resource: &ID3D12Resource,
) {
    write_null(
        null_desc_with(view, &|_| {
            // SAFETY: the staging slot retains this host reference through the descriptor write.
            unsafe { resource.GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER }
        }),
        at,
    );
}

/// [`null_for`]'s descriptor for `view`.
pub(super) fn null_desc(view: &View) -> NullDesc {
    null_desc_with(view, &|r: &usize| {
        crate::resource::buffer_bytes(*r as crate::object::This).is_some()
    })
}

fn null_desc_with(view: &View, is_buffer: &dyn Fn(&usize) -> bool) -> NullDesc {
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return NullDesc::Shader(null_buffer_view_desc());
        }
        View::Placed(false, resource, _) if resource[0] == 1 => {
            return NullDesc::Shader(null_buffer_view_desc());
        }
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => {
            return NullDesc::Shader(null_like_desc(desc).unwrap_or_else(null_view_desc));
        }
        View::Placed(false, _, desc) => {
            let words = desc[..10].try_into().unwrap_or(&[0; 10]);
            return NullDesc::Shader(null_like_desc(words).unwrap_or_else(null_view_desc));
        }
        View::Constant(..) => return NullDesc::Constant,
        _ => return NullDesc::Shader(null_view_desc()),
    };
    NullDesc::Unordered(if buffer {
        null_uav_buffer_desc(view)
    } else {
        null_uav_desc(dimension, unordered_format(view))
    })
}

/// How a shader takes the channels of a view's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Channels {
    /// Float and normalized formats (`FLOAT`, `UNORM`, `SNORM`, sRGB).
    Float,
    /// `UINT`.
    Unsigned,
    /// `SINT`.
    Signed,
}

/// The channel class of a view in the title's `format`. Depth formats are
/// read as their colour formats and a typeless format as floats (as
/// `twin_uav` and `typeless_as_float` show them); a stencil plane is
/// unsigned. `None` for no format, and for block-compressed, video and
/// other formats no unordered or buffer view has.
pub(super) fn channels(format: u32) -> Option<Channels> {
    Some(match crate::resource::pc_format(format) {
        // UINT, then SINT (as `view_kind`), with the stencil planes.
        3 | 7 | 12 | 17 | 22 | 25 | 30 | 36 | 42 | 47 | 50 | 57 | 62 => Channels::Unsigned,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Channels::Signed,
        // The rest of R32G32B32A32 to A8, R9G9B9E5, B5G6R5 to B8G8R8X8,
        // B4G4R4A4 and the console's 10-bit float colours.
        1..=65 | 67 | 85..=93 | 115..=117 => Channels::Float,
        _ => return None,
    })
}

/// The format the title names for unordered view `view`: its description's,
/// or the resource description's for a placed view that names none. `None`
/// where it names none.
pub(super) fn unordered_format(view: &View) -> Option<u32> {
    let format = match view {
        View::Unordered(_, _, Some(desc)) => desc[0],
        View::Placed(true, resource, desc) if desc[0] == 0 => resource[8],
        View::Placed(true, _, desc) => desc[0],
        _ => 0,
    };
    (format != 0).then_some(format)
}

/// The format of the null typed unordered view (of a buffer or a texture)
/// standing for a view in the title's `format`: of float channels where
/// that format's are float or normalized, R32_UINT for every other and for
/// none. A shader's handle names its channels' class and the view under it
/// must be of that class, a null one too: GPU-based validation reports an
/// R32_UINT null under a float handle ("UAV resource format channel class
/// differs ... Component Type Expected: FLOAT/UNORM/SNORM, Component Type
/// In Descriptor: UINT"). Translated shaders read and write float and
/// normalized views through float handles; their integer handles (atomics,
/// halves) are unsigned, so a signed view's null stays unsigned. Never the
/// title's own format: the host refuses a null view in most of them
/// (typeless, depth, sRGB, formats it cannot store) and removes the device.
pub(super) fn null_uav_format(format: Option<u32>) -> DXGI_FORMAT {
    match format.and_then(channels) {
        Some(Channels::Float) => DXGI_FORMAT_R32_FLOAT,
        _ => DXGI_FORMAT_R32_UINT,
    }
}

/// Whether the null unordered buffer view standing for `view` is raw: it is
/// unless `view` is typed (a format, no stride, not raw). Raw and
/// structured views are made raw on the host (`buffer_uav`) and translated
/// shaders read untyped buffers through raw handles. A view with no
/// description is taken as raw, as most buffer reads are.
pub(super) fn null_uav_buffer_raw(view: &View) -> bool {
    !matches!(view_elements(view), Some((0, false, format)) if format != 0)
}

/// The null unordered buffer view standing for `view`, of the kind its own
/// view would be ([`null_uav_buffer_raw`]): GPU-based validation reports a
/// typed null under a raw handle ("UAV Dimension Expected: RawBuffer,
/// UAV Dimension In Descriptor: TypedBuffer"). A typed one has the channel
/// class of the view's format ([`null_uav_format`]).
pub(super) fn null_uav_buffer_desc(view: &View) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    if null_uav_buffer_raw(view) {
        null_uav_raw_buffer_desc()
    } else {
        null_uav_typed_buffer_desc(null_uav_format(unordered_format(view)))
    }
}

/// A null raw unordered buffer view.
pub(super) fn null_uav_raw_buffer_desc() -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                NumElements: 1,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                ..Default::default()
            },
        },
    }
}

/// A null typed unordered buffer view in `format`.
pub(super) fn null_uav_typed_buffer_desc(format: DXGI_FORMAT) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    }
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth). Its channels are of the
/// class of the title's view `format` ([`null_uav_format`]), unsigned if it
/// names none.
pub(super) fn null_uav_desc(
    dimension: Option<u32>,
    format: Option<u32>,
) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let dimension = dimension
        .map(|d| D3D12_UAV_DIMENSION(d as i32))
        .filter(|d| NULL_UAV_DIMENSIONS.contains(d))
        .unwrap_or(D3D12_UAV_DIMENSION_TEXTURE2D);
    null_uav_texture_desc(dimension, null_uav_format(format))
}

/// A null texture UAV of `dimension` (one of [`NULL_UAV_DIMENSIONS`]) in
/// `format`.
pub(super) fn null_uav_texture_desc(
    dimension: D3D12_UAV_DIMENSION,
    format: DXGI_FORMAT,
) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: dimension,
        ..Default::default()
    };
    match dimension {
        D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        D3D12_UAV_DIMENSION_TEXTURE3D => {
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
pub(super) fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_null(NullDesc::Shader(null_buffer_view_desc()), at);
}

/// [`null_buffer_view`]'s description.
pub(super) fn null_buffer_view_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    }
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; `None` if `words` names no texture
/// dimension. Its channels are normalized whatever the title's format:
/// translated shaders read every texture through a float handle.
pub(super) fn null_like_desc(words: &[u32; 10]) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return None;
    }
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    Some(desc)
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(crate) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_null(NullDesc::Shader(null_view_desc()), at);
}

/// [`null_view`]'s description.
pub(super) fn null_view_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

/// Marks the dynamic slots `at..at + n` (from `base` on in `kept`) free
/// and returns what they kept, for the caller to retire; `given` is told,
/// under `next`'s lock, how many of them were taken.
///
/// Gives back `ranges` of `(at, n)` dynamic slots (offsets from `base`)
/// under a single lock of `next`, emptying any host resources kept in `kept`
/// for slots that were taken, and invokes `given` with the updated bitset and
/// total count of previously-taken slots released (when at least one in-bounds
/// range was touched).
///
/// A list's slots keep nothing (the list holds what they show): what
/// another user of the slots kept goes here, not when the slot is next
/// written. It is taken while the slots still read taken and `next` is
/// held: once they read free, another taker may get them and keep its own
/// resources there, which a later take here would retire from under it.
/// Only slots that were taken are emptied.
pub(super) fn give_back_many<T>(
    next: &Mutex<(u32, Vec<u64>)>,
    kept: &[Mutex<Option<T>>],
    base: u32,
    dynamic: u32,
    ranges: impl IntoIterator<Item = (u32, u32)>,
    given: impl FnOnce(&[u64], u32),
) -> Vec<T> {
    let mut old = Vec::new();
    let mut guard = next.lock_or_poison();
    let mut count = 0u32;
    let mut touched = false;
    let no_kept = kept.is_empty();
    for (at, n) in ranges {
        let end = at.saturating_add(n).min(dynamic) as usize;
        let at = at as usize;
        if at < end && at / 64 < guard.1.len() {
            touched = true;
            for wi in at / 64..=(end - 1) / 64 {
                let base_word = wi * 64;
                let (lo, hi) = (base_word.max(at), (base_word + 64).min(end));
                let mask = super::freerun::range_mask(lo, hi, base_word);
                let mut taken = guard.1[wi] & mask;
                if no_kept {
                    count += taken.count_ones();
                } else {
                    while taken != 0 {
                        let idx = base_word + taken.trailing_zeros() as usize;
                        count += 1;
                        let index = (base as usize).saturating_add(idx);
                        if let Some(slot) = kept.get(index)
                            && let Some(resource) = slot.lock_or_poison().take()
                        {
                            old.push(resource);
                        }
                        taken &= taken - 1;
                    }
                }
                guard.1[wi] &= !mask;
            }
        }
    }
    if touched {
        given(&guard.1, count);
    }
    drop(guard);
    old
}

/// Gives back one `(at, n)` range of dynamic slots ([`give_back_many`]).
#[cfg(test)]
pub(super) fn give_back<T>(
    next: &Mutex<(u32, Vec<u64>)>,
    kept: &[Mutex<Option<T>>],
    base: u32,
    dynamic: u32,
    at: u32,
    n: u32,
    given: impl FnOnce(&[u64], u32),
) -> Vec<T> {
    give_back_many(next, kept, base, dynamic, [(at, n)], given)
}
