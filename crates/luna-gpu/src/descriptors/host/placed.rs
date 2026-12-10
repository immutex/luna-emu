use super::*;

/// Builds the 10-dword `D3D12_UNORDERED_ACCESS_VIEW_DESC` words for a placed
/// 1D, 2D, or 3D texture UAV, inheriting format/dimension from `resource` when
/// omitted in `desc` and rejecting buffers or mismatched dimensions.
pub(crate) fn placed_uav_desc_words(resource: &[u32; 14], desc: &[u32; 16]) -> Option<[u32; 10]> {
    const BUFFER: u32 = 1;
    if resource[0] == BUFFER {
        return None;
    }
    let mut words: [u32; 10] = desc[..10].try_into().ok()?;
    if words[0] == 0 {
        words[0] = resource[8];
    }
    let depth_or_array = (resource[7] & 0xffff).max(1);
    let set_1d_or_2d = |words: &mut [u32; 10], single: u32, array: u32| -> bool {
        if words[1] == 0 {
            if depth_or_array > 1 {
                words[1] = array;
                words[3] = 0;
                words[4] = depth_or_array;
            } else {
                words[1] = single;
            }
            true
        } else {
            words[1] == single || words[1] == array
        }
    };
    match resource[0] {
        2 if set_1d_or_2d(
            &mut words,
            D3D12_UAV_DIMENSION_TEXTURE1D.0 as u32,
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY.0 as u32,
        ) => {}
        3 if set_1d_or_2d(
            &mut words,
            D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32,
        ) => {}
        4 => {
            let mip_depth = (depth_or_array >> words[2].min(31)).max(1);
            if words[1] == 0 {
                words[1] = D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32;
            } else if words[1] != D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32 {
                return None;
            }
            let first_w = words[3];
            if first_w >= mip_depth {
                return None;
            }
            let remaining = mip_depth - first_w;
            if words[4] == 0 || words[4] == u32::MAX {
                words[4] = remaining;
            } else if words[4] > remaining {
                return None;
            }
        }
        _ => return None,
    }
    Some(words)
}

/// Constructs a host `D3D12_UNORDERED_ACCESS_VIEW_DESC` for a placed texture UAV.
#[cfg(test)]
pub(crate) fn placed_uav_desc(
    resource: &[u32; 14],
    desc: &[u32; 16],
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    placed_uav_desc_words(resource, desc).map(|w| uav_desc(&w))
}

/// A shader or unordered view of a texture the title placed in memory itself,
/// as a view of the resource made for that memory (on first use) or of a
/// matching texture the host writes there; for shader views in another format,
/// one that the pair table casts (`crate::formatviews`).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

/// [`placed_texture`]; `making`: for the making of a slot, counted.
pub(super) fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    use crate::formatviews::{N, add};
    let View::Placed(is_uav, resource, desc) = view else {
        return None;
    };
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if resource[0] == BUFFER || crate::texevents::takes(view) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if *is_uav {
        let words = placed_uav_desc_words(resource, desc)?;
        let texture = crate::resource::uav_texture_at(address, resource)?;
        return Some(View::Unordered(texture as usize, 0, Some(words)));
    }
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    match crate::resource::cast_at(address, resource, format) {
        Some(Ok((written, copy))) => {
            if making {
                add(N::Views, 1);
                copy.note_cast_view();
            }
            return Some(View::Shader(written as usize, words));
        }
        Some(Err(why)) if making => add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        ),
        _ => {}
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, words))
}
