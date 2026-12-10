use super::hookstable::*;
use super::hookstructs::*;
use super::*;

/// The title's first-person view, which no control of its reaches
/// (`luna_hle::firstperson`). Seen working in this build on foot and in a
/// car (2026-12-04, under another layer, from the same hook). What did not
/// work there: asking for the camera's hash at the camera switch
/// (title+0x1DBBD50) or holding the director's phone flags (+0xBEB to
/// +0xBEE) leaves the camera at the hips; the class
/// `camFirstPersonOrFreeCam` (factory title+0x3236360) ships no metadata.
///
/// Its field of view stays the title's (issue #490): the hook holds a view
/// mode and reaches nothing of the camera picked. The one field of view
/// the layer knows is the drawn frame's in [`Viewports`] (`perspective`),
/// a copy the title has made by then: nothing is known to make a
/// projection from it, and a value there other than the upscaler
/// dispatch's has frame generation leave the frame out
/// (`luna_gpu::dlssfg` `View::of`). Not found yet: where the picked camera,
/// or its metadata, holds the field of view its frame is made from, on the
/// camera thread; and whether on foot and at the wheel it is the same
/// field (`luna_hle::vehicle` `seat` tells the two apart, while one of its
/// own options is on). Written there, the record and the dispatch follow
/// by the title's own path.
#[derive(Debug, Clone, Copy)]
pub struct FirstPerson {
    /// The camera selector, on the title's camera thread: it picks the
    /// first-person camera (metadata hash 0xE7F48565, the one the phone
    /// uses in a car) when the title's own test (title+0xB79480) finds the
    /// view mode 2. Its arguments are not known: the hook keeps every
    /// register.
    pub select: Function,
    /// Offset in the image of the accessor (no arguments) of the object
    /// that holds the view mode, a u32 at `view_mode_at` in it.
    pub view_state: usize,
    pub view_mode_at: usize,
}

/// Population density getter functions in the title executable (`luna_hle::population`),
/// scaled on return to adjust ambient pedestrian crowds and road/parked traffic live.
#[derive(Debug, Clone, Copy)]
pub struct Population {
    /// `CPedPopulation` desired active ped count fraction (`0..=1.0` returned in `xmm0`).
    pub ped_desired_scale: Function,
    /// `CPedPopulation` ambient/zone ped density multiplier (leaf returning `f32` in `xmm0`).
    pub ped_density: Function,
    /// `CPedPopulation` scenario cluster ped density multiplier (leaf returning `f32` in `xmm0`).
    pub ped_scenario_density: Function,
    /// `CVehiclePopulation` road vehicle density multiplier (leaf returning `f32` in `xmm0`).
    pub vehicle_density: Function,
    /// `CVehiclePopulation` parked/ambient vehicle density multiplier (leaf returning `f32` in `xmm0`).
    pub vehicle_parked_density: Function,
}

/// The hooks of the build with this BLAKE3 hash, if we have any for it.
pub fn hooks(blake3_hex: &str) -> Option<&'static Hooks> {
    HOOKS
        .iter()
        .find(|h| h.blake3.eq_ignore_ascii_case(blake3_hex))
}
