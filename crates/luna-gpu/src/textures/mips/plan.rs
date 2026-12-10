use super::detile::*;
use super::*;

/// A level's subresources, one per slice, and their footprints packed in a
/// read-back buffer of `total` bytes; the rows of each depth slice of a
/// subresource and the bytes of a row with no padding; the level's size.
pub(super) struct Plan {
    pub(super) parts: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    pub(super) total: u64,
    pub(super) rows: u32,
    pub(super) row_bytes: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
}

impl Plan {
    pub(super) fn image(&self, bytes: Vec<u8>) -> CpuImage {
        CpuImage {
            bytes: bytes.into(),
            width: self.width,
            height: self.height,
            depth: self.depth,
            row_bytes: self.row_bytes,
            rows: self.rows,
        }
    }
}

/// The [`Plan`] of title level `level` of `hosted` (of `shape`).
pub(super) fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let host = crate::host::host()?;
    let d = hosted.desc();
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d {
        1
    } else {
        u32::from(d.DepthOrArraySize).max(1)
    };
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0u64;
        total = total.next_multiple_of(PLACEMENT);
        // SAFETY: outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                sub,
                1,
                total,
                Some(&mut f),
                Some(&mut rows),
                Some(&mut row_bytes),
                Some(&mut bytes),
            );
        }
        if bytes == u64::MAX || bytes == 0 {
            return None;
        }
        total += bytes;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d {
        (u32::from(d.DepthOrArraySize) >> host_level).max(1)
    } else {
        slices
    };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.Width >> host_level).max(1)).ok()?,
        height: (d.Height >> host_level).max(1),
        depth,
    })
}

/// The pieces `parts` (footprints from `base`) as one plain image: per
/// piece, per depth slice, `rows` rows of `row_bytes`.
///
/// # Safety
/// `base` holds every footprint.
pub(super) unsafe fn tight(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    // SAFETY: the caller's footprints.
    unsafe { tight_rows(base, parts, rows, row_bytes, Vec::extend_from_slice) }
}

/// Packs unsent rows directly from the write-combined UPLOAD mapping.
///
/// # Safety
/// `base` holds every footprint as in [`tight`].
pub(super) unsafe fn tight_upload(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    if row_bytes >= 32
        && std::arch::is_x86_feature_detected!("avx2")
        && parts.iter().all(|(_, f)| {
            base.wrapping_add(f.Offset as usize)
                .addr()
                .is_multiple_of(32)
                && f.Footprint.RowPitch.is_multiple_of(32)
        })
    {
        // SAFETY: AVX2 is available and each row starts at a 32-byte boundary.
        return unsafe { tight_upload_avx2(base, parts, rows, row_bytes) };
    }
    // SAFETY: the caller's footprints.
    unsafe { tight(base, parts, rows, row_bytes) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn tight_upload_avx2(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    use std::arch::x86_64::{_mm_mfence, _mm256_storeu_si256, _mm256_stream_load_si256};
    // SAFETY: the caller supplies live, aligned rows. Reserve the current row before
    // writing it; each complete vector and the scalar tail stay within the row.
    unsafe {
        let out = tight_rows(base, parts, rows, row_bytes, |out, from| {
            let n = from.len();
            let end = n - n % 32;
            let src = from.as_ptr();
            out.reserve(n);
            let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
            for at in (0..end).step_by(32) {
                _mm256_storeu_si256(
                    dst.add(at).cast(),
                    _mm256_stream_load_si256(src.add(at).cast()),
                );
            }
            std::ptr::copy_nonoverlapping(src.add(end), dst.add(end), n - end);
            out.set_len(out.len() + n);
        });
        _mm_mfence();
        out
    }
}

/// As in [`tight`]; `append` writes one row of exactly `from.len()` bytes.
pub(super) unsafe fn tight_rows(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
    mut append: impl FnMut(&mut Vec<u8>, &[u8]),
) -> Vec<u8> {
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let mut out = Vec::with_capacity(
        parts
            .iter()
            .map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes)
            .sum(),
    );
    for (_, f) in parts {
        let pitch = f.Footprint.RowPitch as usize;
        for row in 0..f.Footprint.Depth as usize * rows {
            // SAFETY: the caller's.
            let from = unsafe {
                std::slice::from_raw_parts(base.add(f.Offset as usize + row * pitch), row_bytes)
            };
            append(&mut out, from);
        }
    }
    out
}
