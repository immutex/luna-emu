use super::entries::*;
use super::views::*;
use super::*;

/// The texture's loaded handle: its address ([`texture_address`]) when
/// that is one.
pub(super) fn loaded_handle(texture: usize) -> Option<u64> {
    if texture == 0 {
        return None;
    }
    let address = texture_address(texture);
    layer::is_loaded(address).then_some(address)
}

/// The block formats, as the title tests a format byte (70..84, 94..99,
/// 121..124).
pub(super) fn block_format(format: u8) -> bool {
    format.wrapping_sub(70) < 15 || format.wrapping_sub(94) < 6 || format.wrapping_sub(121) < 4
}

/// The plain image of a texture's level, as the title lays one out
/// (`tex_cpu_detile_copy_q`): rows of `row` bytes (of blocks for a block
/// format) at a pitch of `row`, `rows` of them, `depth` slices at a pitch of
/// `slice`.
#[derive(Clone, Copy)]
pub(super) struct Measures {
    pub(super) row: u32,
    pub(super) slice: u32,
    pub(super) rows: u32,
    pub(super) depth: u32,
}

/// Copies `image` into `len` bytes at `to` laid out by `m`; `what` names the
/// reader. Measures that differ from the image's are said; what lies in
/// both is copied.
///
/// # Safety
/// `to` is writable for `len` bytes.
pub(super) unsafe fn lay_out(
    image: &layer::CpuImage,
    m: Measures,
    to: *mut u8,
    len: usize,
    what: &str,
) {
    let slice = image.row_bytes as usize * image.rows as usize;
    let slices = image.bytes.len().checked_div(slice).unwrap_or(0);
    if image.row_bytes != m.row || image.rows != m.rows || slices < m.depth as usize {
        warn(Warn::LoadedImage, || {
            format!(
                "{what}: the level's image has rows of {} bytes, {} a slice, {slices} slices; its layout {} bytes, {} \
                 rows, {} slices",
                image.row_bytes, image.rows, m.row, m.rows, m.depth
            )
        });
    }
    let copy = image.row_bytes.min(m.row) as usize;
    for z in 0..(m.depth as usize).min(slices) {
        for y in 0..m.rows.min(image.rows) as usize {
            let from = z * slice + y * image.row_bytes as usize;
            let at = z * m.slice as usize + y * m.row as usize;
            if at + copy <= len
                && let Some(bytes) = image.bytes.get(from..from + copy)
            {
                // SAFETY: inside the caller's `len` bytes.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.add(at), copy) };
            }
        }
    }
}
