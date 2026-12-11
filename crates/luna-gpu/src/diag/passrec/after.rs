use super::alloc::*;
use super::before::*;
use super::config::*;
use super::constants::*;
use super::consts::*;
use super::counts::*;
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
#[cfg(not(feature = "diagnostics"))]
use super::saver::*;
#[cfg(not(feature = "diagnostics"))]
use super::session::*;
#[cfg(not(feature = "diagnostics"))]
use super::writer::*;
use super::*;

/// The title's clear of `resource` on `list` (`what`: its value and
/// rectangles), a line among the list's recorded executions with no copy
/// and no constants. A texture a watched execution reads may have been
/// written by none of them: a clear between two of them is the write the
/// copies cannot show, and its line places it.
pub(crate) fn clear(list: &HostList, resource: usize, what: impl FnOnce() -> String) {
    if config().is_none() {
        return;
    }
    let list_id = list.id();
    let mut exec = Exec {
        id: NEXT.fetch_add(1, Relaxed),
        program: format!("clear:{resource:#x}"),
        what: what(),
        list: list_id,
        pos: 0,
        record_frame: crate::queue::presented() + 1,
        toggle: TOGGLE.load(Relaxed),
        submission: 0,
        in_submission: 0,
        frame: 0,
        full: true,
        copies: Vec::new(),
        consts: Vec::new(),
    };
    let mut pending = lock(&PENDING);
    let execs = pending
        .get_or_insert_with(HashMap::new)
        .entry(list_id)
        .or_default();
    exec.pos = execs.len() as u32;
    execs.push(exec);
}

/// After the execution [`before`] gave `token` for: copies of what it wrote.
pub(crate) fn after(list: &HostList, token: Option<Token>) {
    let Some(token) = token else { return };
    let Some(c) = config() else { return };
    if token.outputs.is_empty() {
        return;
    }
    let copies: Vec<TexCopy> = token
        .outputs
        .iter()
        .map(|(tex, place, resource)| {
            texture(
                list,
                c,
                tex,
                "out",
                place.clone(),
                *resource,
                token.id,
                token.record_frame,
            )
        })
        .collect();
    let mut pending = lock(&PENDING);
    if let Some(e) = pending
        .as_mut()
        .and_then(|p| p.get_mut(&token.list))
        .and_then(|v| v.iter_mut().rev().find(|e| e.id == token.id))
    {
        e.copies.extend(copies);
    }
}

pub(super) fn file_word(place: &str) -> String {
    place
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect()
}

/// Block-compressed formats (4x4 texel blocks).
pub(super) fn compressed(format: u32) -> bool {
    matches!(format, 70..=84 | 94..=99)
}

/// The box of a texture `w` x `h` the crop takes: x, y, w, h.
pub(super) fn crop_box(c: &Config, w: u32, h: u32, block: bool, depth_stencil: bool) -> [u32; 4] {
    let Some(f) = c.crop else { return [0, 0, w, h] };
    if depth_stencil || w < CROP_MIN || h < CROP_MIN {
        return [0, 0, w, h];
    }
    let mut x = ((f[0] * w as f32) as u32).min(w - 1);
    let mut y = ((f[1] * h as f32) as u32).min(h - 1);
    let mut bw = ((f[2] * w as f32).ceil() as u32).clamp(1, w - x);
    let mut bh = ((f[3] * h as f32).ceil() as u32).clamp(1, h - y);
    if block {
        x &= !3;
        y &= !3;
        bw = bw.next_multiple_of(4).min(w - x);
        bh = bh.next_multiple_of(4).min(h - y);
    }
    [x, y, bw, bh]
}

/// Records a copy of subresource 0 of `tex` (in the layout the list's last
/// use of it needs, `crate::barriers::read_first`) on `list`, into the
/// ring or the pool.
#[allow(clippy::too_many_arguments)]
pub(super) fn texture(
    list: &HostList,
    c: &Config,
    tex: &Arc<crate::resource::HostTexture>,
    role: &'static str,
    place: String,
    resource: usize,
    exec: u64,
    record_frame: u64,
) -> TexCopy {
    let host = Arc::as_ptr(tex) as usize;
    // SAFETY: a live texture.
    let d = unsafe { tex.texture.GetDesc() };
    let three = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let depth = if three {
        u32::from(d.DepthOrArraySize)
    } else {
        1
    };
    let mut copy = TexCopy {
        role,
        place,
        resource,
        host,
        format: d.Format.0 as u32,
        footprint: 0,
        size: [d.Width as u32, d.Height, u32::from(d.DepthOrArraySize)],
        boxed: [0, 0, d.Width as u32, d.Height],
        pitch: 0,
        rows: 0,
        state: 0,
        outcome: Outcome::Refused("not copied"),
    };
    let refuse = |mut copy: TexCopy, why: &'static str, counter: usize| {
        add(counter, 1);
        copy.outcome = Outcome::Refused(why);
        copy
    };
    if d.SampleDesc.Count > 1 || d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return refuse(copy, "multisampled or a buffer", at::KIND);
    }
    let Some(state) = list.last_use(tex) else {
        return refuse(copy, "the list has no use of it", at::STATE);
    };
    copy.state = state;
    let toggle = TOGGLE.load(Relaxed);
    // Copied once a frame as an input, once a session as an asset texture
    // (one the host neither renders to nor writes) in the toggle.
    let asset = toggle && tex.title_written();
    {
        let earlier = with_alloc(|a| {
            frame_turn(a, record_frame);
            if asset && let Some(s) = a.assets.get(&(resource, host)) {
                return Some((s.clone(), true));
            }
            if role == "in"
                && let Some(s) = a.inputs.get(&host)
            {
                return Some((s.clone(), false));
            }
            None
        });
        if let Some(((e, p), was_asset)) = earlier {
            add(if was_asset { at::ASSET } else { at::SAME }, 1);
            copy.outcome = Outcome::Same(e, p);
            return copy;
        }
    }
    const DEPTH_STENCIL: u32 = 0x2;
    let depth_stencil = d.Flags.0 as u32 & DEPTH_STENCIL != 0;
    // A depth texture is copied whole (the crop cannot take a box of one):
    // tens of megabytes a copy, left out with `LARP_RECORD_DEPTH=0`.
    if depth_stencil && !c.depth {
        return refuse(copy, "depth textures are left out", at::KIND);
    }
    copy.boxed = crop_box(
        c,
        d.Width as u32,
        d.Height,
        compressed(copy.format),
        depth_stencil,
    );
    let whole = copy.boxed == [0, 0, d.Width as u32, d.Height];
    let Some(host_device) = crate::host::host() else {
        return refuse(copy, "no host", at::KIND);
    };
    let shape = D3D12_RESOURCE_DESC {
        Width: u64::from(copy.boxed[2]),
        Height: copy.boxed[3],
        DepthOrArraySize: if three { d.DepthOrArraySize } else { 1 },
        MipLevels: 1,
        Alignment: 0,
        ..d
    };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_bytes = 0u64;
    let mut total = 0u64;
    // SAFETY: outputs for one subresource of a description.
    unsafe {
        host_device.device.GetCopyableFootprints(
            &shape,
            0,
            1,
            0,
            Some(&mut fp),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut total),
        )
    };
    if total == 0 || total == u64::MAX || rows == 0 {
        return refuse(copy, "no footprint", at::KIND);
    }
    copy.footprint = fp.Footprint.Format.0 as u32;
    copy.pitch = fp.Footprint.RowPitch;
    copy.rows = rows * depth;
    let len = u64::from(copy.pitch) * u64::from(copy.rows);
    let tail = copy.tail(exec);
    let header = copy.header();
    let got = with_alloc(|a| {
        frame_turn(a, record_frame);
        if a.copies >= c.copies {
            return Err(("the frame's copies were at the cap", at::CAP));
        }
        let got = alloc(a, len, record_frame, tail, Some(header)).map_err(|why| {
            let counter = match why {
                "the ring was being saved" => at::FROZEN,
                "the frame's copies were dropped"
                | "the writer was behind"
                | "the pool was empty" => at::DROPPED,
                _ => at::ROOM,
            };
            (why, counter)
        })?;
        a.copies += 1;
        // An input is copied again after a watched execution wrote it.
        if role == "in" {
            a.inputs.insert(host, (exec, copy.place.clone()));
        } else {
            a.inputs.remove(&host);
        }
        if asset {
            a.assets
                .insert((resource, host), (exec, copy.place.clone()));
        }
        Ok(got)
    });
    let (into, offset, dest) = match got {
        Ok(got) => got,
        Err((why, counter)) => return refuse(copy, why, counter),
    };
    fp.Offset = offset;
    let boxed = D3D12_BOX {
        left: copy.boxed[0],
        top: copy.boxed[1],
        front: 0,
        right: copy.boxed[0] + copy.boxed[2],
        bottom: copy.boxed[1] + copy.boxed[3],
        back: depth,
    };
    let l = &list.list;
    // Where the title's use that is recorded has it in a layout a copy
    // does not read, there and back around the copy.
    let moved = crate::barriers::read_first(&tex.texture, state, depth_stencil);
    // SAFETY: an open list; live resources; the destination range is the
    // copy's own (`alloc`), the box inside the subresource.
    unsafe {
        if let Some([read, _]) = &moved {
            crate::barriers::record_textures(l, std::slice::from_ref(read));
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&into),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: fp,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&tex.texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let source_box = if whole {
            None
        } else {
            Some(&boxed as *const D3D12_BOX)
        };
        l.CopyTextureRegion(&to, 0, 0, 0, &from, source_box);
        if let Some([_, back]) = &moved {
            crate::barriers::record_textures(l, std::slice::from_ref(back));
        }
    }
    add(at::COPIES, 1);
    add(at::COPY_BYTES, len);
    copy.outcome = Outcome::Copied(dest);
    copy
}
