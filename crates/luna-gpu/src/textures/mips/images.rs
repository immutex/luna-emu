use super::counts::*;
use super::detile::*;
use super::loaded::Land;
use super::notes::*;
use super::ops::*;
use super::plan::*;
use super::types::*;
use super::*;

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture: tight rows (of blocks), slices in order. From its
/// upload memory while the drain has not sent its upload; else copied on
/// the card into a read-back buffer by a list of the layer's own on the
/// graphics queue, behind the upload, with a fence of its own, which this
/// thread waits for (`Host::read_now`). The texture is in its resting
/// state, which a copy reads, as no list moves a texture with no object.
/// None, with the premise said: not a live loaded handle, a texture with a
/// resource object (its state is the title's lists'), a level not held.
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    let _zone = luna_tracy::zone!("mips: a loaded level's image");
    enum Got {
        Image(CpuImage),
        Card(Arc<Hosted>, Plan),
    }
    let got = loop {
        let looked = with_mips(|m| -> Result<Option<Got>, Arc<Land>> {
            let r = match record(m, handle) {
                Ok(r) => r,
                Err(kind) => {
                    premise(kind, || format!("level_image({handle:#x}, {level})"));
                    return Ok(None);
                }
            };
            let texinfo = r.range.texinfo;
            let Some(l) = r.loaded.as_ref() else {
                premise(OTHER_KIND, || {
                    format!("level_image({handle:#x}, {level}) of a mip handle")
                });
                return Ok(None);
            };
            if l.objects > 0 {
                premise(READ_OBJECT, || {
                    format!(
                        "level {level} of loaded texture {texinfo:#x} (handle {handle:#x}) asked for: it has a resource object"
                    )
                });
                return Ok(None);
            }
            let Some((_, shape, hosted)) = r.shown.clone() else {
                premise(NOT_READ, || {
                    format!(
                        "level {level} of loaded handle {handle:#x} asked for: it has no texture"
                    )
                });
                return Ok(None);
            };
            let Some(plan) = plan(&shape, &hosted, level) else {
                premise(NOT_READ, || {
                    format!(
                        "level {level} of loaded handle {handle:#x} asked for: it does not hold it"
                    )
                });
                return Ok(None);
            };
            // A deferred detile (`hand_out_loaded`) may still be running:
            // take its landing out and wait for it outside the handles'
            // lock, then look again.
            if let Some(land) = l.landing.clone() {
                return Err(land);
            }
            if l.failed {
                premise(NOT_READ, || {
                    format!(
                        "level {level} of loaded handle {handle:#x} asked for: its detile failed"
                    )
                });
                return Ok(None);
            }
            match &l.unsent {
                Some(u) => {
                    // Each piece where the detiling put it.
                    let mut at = Vec::with_capacity(plan.parts.len());
                    for &(sub, _) in &plan.parts {
                        let Some(&(_, f)) = u.copies.iter().find(|c| c.0 == sub) else {
                            premise(NOT_READ, || {
                                format!(
                                    "level {level} of loaded handle {handle:#x} asked for: subresource {sub} was not detiled"
                                )
                            });
                            return Ok(None);
                        };
                        at.push((sub, f));
                    }
                    // SAFETY: the upload memory's mapping holds each footprint
                    // (the buffer is kept under the lock held here).
                    let bytes = unsafe { tight_upload(u.base, &at, plan.rows, plan.row_bytes) };
                    add(IMAGES_UPLOAD, 1);
                    Ok(Some(Got::Image(plan.image(bytes))))
                }
                None if l.sent => Ok(Some(Got::Card(hosted, plan))),
                None => {
                    premise(NOT_READ, || {
                        format!(
                            "level {level} of loaded handle {handle:#x} asked for: it had no upload memory"
                        )
                    });
                    Ok(None)
                }
            }
        });
        match looked {
            Ok(got) => break got,
            Err(land) => {
                // The wait is unbounded on purpose: a job always lands (its
                // thread tells every end of every job — landed, skipped, or
                // lost to a panic), and a timeout here would hand `None` to
                // front-end readers that take a live shown handle's `None`
                // as unreachable.
                land.wait();
            }
        }
    }?;
    let (hosted, plan) = match got {
        Got::Image(image) => return Some(image),
        Got::Card(hosted, plan) => (hosted, plan),
    };
    let began = std::time::Instant::now();
    let read = crate::host::host()
        .zip(hosted.made())
        .and_then(|(host, texture)| host.read_now(texture, &plan.parts, plan.total));
    add(WAIT_US, began.elapsed().as_micros() as u64);
    let Some(bytes) = read else {
        premise(NOT_READ, || {
            format!(
                "level {level} of loaded handle {handle:#x} could not be read back from the card"
            )
        });
        return None;
    };
    add(IMAGES_CARD, 1);
    // SAFETY: the read-back buffer's bytes hold each footprint.
    let bytes = unsafe { tight(bytes.as_ptr(), &plan.parts, plan.rows, plan.row_bytes) };
    Some(plan.image(bytes))
}

/// Share the original row prefix if it covers the request (or the entire
/// placement, for a short texture). A resource object permanently invalidates
/// this snapshot even after its last Release. Readers keep their own reference.
pub fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips(|m| {
        let r = record(m, handle).ok()?;
        let bytes = r.loaded.as_ref()?.row_prefix.as_ref()?;
        (bytes.len() >= len.min(r.range.size as usize)).then(|| bytes.clone())
    })
}

/// The first `len` bytes of loaded handle `handle`'s memory as the title
/// placed them (fewer where the texture is smaller), for title code that
/// reads a texture's memory itself, with no layout object (`apps/larp`
/// `mips.rs` `rows_from_memory`): the plain images ([`level_image`]) of the
/// levels that begin there, each put back by the layout the bytes came in
/// (`luna_formats::texture::Layout::tile`). What the layout leaves
/// between levels is zero. None, with the premise said: not a live loaded
/// handle, a level's image not to be had, a layout with no address for an
/// element.
pub fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let _zone = luna_tracy::zone!("mips: a loaded texture's memory rebuilt");
    let layout = with_mips(|m| match record(m, handle) {
        Ok(r) if r.loaded.is_some() => r.shown.as_ref().map(|(_, shape, _)| shape.layout().clone()),
        _ => None,
    });
    let Some(layout) = layout else {
        premise(NOT_READ, || {
            format!("the memory of loaded handle {handle:#x} asked for: it has no texture")
        });
        return None;
    };
    let len = len.min(layout.size as usize);
    let three_d = layout.desc.dimension == luna_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let mut tiled = vec![0u8; layout.size as usize];
    for level in 0..layout.desc.mips.min(layout.mips.len() as u32) {
        let mut image = None;
        for slice in 0..slices {
            if place(&layout, level, slice).0 >= len as u64 {
                continue;
            }
            if image.is_none() {
                image = Some(level_image(handle, level)?);
            }
            let i = image.as_ref()?;
            let slice_bytes = i.row_bytes as usize * i.rows as usize;
            let rows = if three_d {
                i.bytes.get(..)
            } else {
                i.bytes.get(slice as usize * slice_bytes..)
            };
            let put = rows.map(|rows| {
                layout.tile(
                    &mut tiled,
                    level,
                    slice,
                    rows,
                    i.row_bytes as usize,
                    slice_bytes,
                )
            });
            if !matches!(put, Some(Ok(()))) {
                premise(NOT_READ, || {
                    format!(
                        "the memory of loaded handle {handle:#x} asked for: level {level} of slice {slice} is not put back by its layout ({put:?})"
                    )
                });
                return None;
            }
        }
    }
    tiled.truncate(len);
    Some(tiled)
}
