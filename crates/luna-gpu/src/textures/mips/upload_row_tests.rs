use super::counts::*;
use super::detile::*;
use super::handed::*;
use super::handles::*;
use super::images::*;
use super::kept::*;
use super::landed::*;
use super::loaded::*;
use super::notes::*;
use super::objects::*;
use super::ops::*;
use super::pages::*;
use super::plan::*;
use super::records::*;
use super::store::*;
use super::trim::*;
use super::types::*;
use super::*;

#[test]
fn upload_rows_keep_slice_order_and_exclude_padding() {
    #[repr(align(32))]
    struct Mapped([u8; 512]);
    let mapped = Mapped(std::array::from_fn(|i| (i ^ (i >> 4)) as u8));
    for (offset, pitch) in [(32, 64), (33, 64), (32, 65)] {
        let footprint = |at| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: at as u64,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                RowPitch: pitch as u32,
                Depth: 2,
                ..Default::default()
            },
            ..Default::default()
        };
        let parts = [(5, footprint(256 + offset)), (1, footprint(offset))];
        for width in [31, 32, 49] {
            // SAFETY: both footprints hold two rows wholly inside the mapping.
            let got = unsafe { tight_upload(mapped.0.as_ptr(), &parts, 1, width as u32) };
            let expected: Vec<_> = [256 + offset, 256 + offset + pitch, offset, offset + pitch]
                .into_iter()
                .flat_map(|at| mapped.0[at..at + width].iter().copied())
                .collect();
            assert_eq!(
                got, expected,
                "offset={offset}, pitch={pitch}, width={width}"
            );
        }
    }
}
