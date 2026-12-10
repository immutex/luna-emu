use super::inputs::*;
use super::running::*;
use super::view::*;
use super::*;

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    pub(super) projection: StreamlineProjection,
    pub(super) jitter: [f32; 2],
    pub(super) vectors_scale: [f32; 2],
    pub(super) reset: bool,
    pub(super) depth_inverted: bool,
    pub(super) vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

pub(super) struct StreamlineProjection {
    pub(super) to_clip: [[f32; 4]; 4],
    pub(super) from_clip: [[f32; 4]; 4],
    pub(super) near: f32,
    pub(super) far: f32,
    pub(super) fov: f32,
    pub(super) aspect: f32,
}

impl StreamlineProjection {
    pub(super) fn new(
        planes: [f32; 2],
        fov: f32,
        render: [u32; 2],
        depth_inverted: bool,
    ) -> Option<Self> {
        const FAR_LIMIT: f32 = 1e30;
        // The title can list the two planes in reverse order. Keep the
        // far-plane constant finite when the projection extends to infinity.
        let near = planes[0].min(planes[1]);
        let far = planes[0].max(planes[1]);
        if planes.iter().any(|plane| plane.is_nan())
            || !(0.0 < near && near < far.min(FAR_LIMIT) && 0.01 < fov && fov < 3.1)
            || render.contains(&0)
        {
            return None;
        }
        // Left-handed perspective in Streamline's row-vector layout.
        // Keep intermediate calculations in f64 for close or large planes.
        let aspect = f64::from(render[0]) / f64::from(render[1]);
        let y = 1.0 / (f64::from(fov) * 0.5).tan();
        let x = y / aspect;
        let (n, f) = (f64::from(near), f64::from(far));
        let (a, b) = match (far >= FAR_LIMIT, depth_inverted) {
            (false, false) => (f / (f - n), -n * f / (f - n)),
            (false, true) => (-n / (f - n), n * f / (f - n)),
            (true, false) => (1.0, -n),
            (true, true) => (0.0, n),
        };
        let to_clip = single(&[
            [x, 0.0, 0.0, 0.0],
            [0.0, y, 0.0, 0.0],
            [0.0, 0.0, a, 1.0],
            [0.0, 0.0, b, 0.0],
        ]);
        let from_clip = single(&[
            [1.0 / x, 0.0, 0.0, 0.0],
            [0.0, 1.0 / y, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / b],
            [0.0, 0.0, 1.0, -a / b],
        ]);
        if !to_clip
            .iter()
            .chain(&from_clip)
            .flatten()
            .all(|v| v.is_finite())
        {
            return None;
        }
        Some(Self {
            to_clip,
            from_clip,
            near,
            far: far.min(FAR_LIMIT),
            fov,
            aspect: aspect as f32,
        })
    }
}

#[cfg(test)]
#[test]
pub(super) fn streamline_projection_maps_depth_and_inverts_clip_space() {
    let near = 0.2;
    for far in [900.0, f32::INFINITY, f32::MAX] {
        for inverted in [false, true] {
            let planes = if inverted { [far, near] } else { [near, far] };
            let projection =
                StreamlineProjection::new(planes, 1.0, [2560, 1080], inverted).unwrap();
            let m = projection.to_clip;
            let depth = |z: f32| m[2][2] + m[3][2] / z;
            let near_depth = if inverted { 1.0 } else { 0.0 };
            assert!((depth(near) - near_depth).abs() < 1e-6);
            assert!((depth(far) - (1.0 - near_depth)).abs() < 1e-6);
            assert!((m[1][1] / m[0][0] - 2560.0 / 1080.0).abs() < 1e-6);
            assert!(projection.far.is_finite());

            let to_double = |m: [[f32; 4]; 4]| m.map(|row| row.map(f64::from));
            let round_trip = mul(&to_double(m), &to_double(projection.from_clip));
            for (i, row) in round_trip.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert!((value - f64::from(i == j)).abs() < 1e-6);
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
pub(super) fn streamline_projection_rejects_invalid_inputs() {
    for planes in [
        [f32::NAN, 20.0],
        [1.0, f32::NAN],
        [1.0, 1.0],
        [0.0, 20.0],
        [f32::INFINITY; 2],
    ] {
        assert!(StreamlineProjection::new(planes, 1.0, [1280, 720], true).is_none());
    }
    assert!(StreamlineProjection::new([1.0, 20.0], f32::INFINITY, [1280, 720], true).is_none());
    assert!(StreamlineProjection::new([1.0, 20.0], 1.0, [0, 720], true).is_none());
}

/// Why a submitted frame is not given to Streamline ([`for_streamline`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamlineRejected {
    /// The render or motion-vector size is 0 or beyond our copy of the texture.
    Size = 0,
    /// A jitter or motion-vector scale that is not finite.
    NotFinite = 1,
    /// Planes or a field of view no projection is made of.
    Projection = 2,
}

impl StreamlineRejected {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Size => {
                "the render or motion-vector size is 0 or beyond the depth or motion-vector copy"
            }
            Self::NotFinite => "a jitter or motion-vector scale is not finite",
            Self::Projection => "no projection from the dispatch's planes and field of view",
        }
    }
}

/// The checks of [`for_streamline`], in its order.
pub(super) fn streamline_rejection(
    render: [u32; 2],
    vectors_size: [u32; 2],
    made_for: [(u64, u32, i32); 2],
    mut scales: impl Iterator<Item = f32>,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Option<StreamlineRejected> {
    for (size, (width, height, _)) in [render, vectors_size].into_iter().zip(made_for) {
        if size.contains(&0) || u64::from(size[0]) > width || size[1] > height {
            return Some(StreamlineRejected::Size);
        }
    }
    if !scales.all(f32::is_finite) {
        return Some(StreamlineRejected::NotFinite);
    }
    StreamlineProjection::new(planes, fov, render, depth_inverted)
        .is_none()
        .then_some(StreamlineRejected::Projection)
}

#[cfg(test)]
#[test]
pub(super) fn streamline_rejections_are_named_in_check_order() {
    let copies = [(1920, 1080, 0), (1920, 1080, 0)];
    let ok = |s: [f32; 4]| s.into_iter();
    let rejection = |render, vectors, scales: [f32; 4], planes| {
        streamline_rejection(render, vectors, copies, ok(scales), planes, 1.0, true)
    };
    let fine = [0.25, -0.25, 1.0, 1.0];
    assert_eq!(
        rejection([1920, 1080], [1920, 1080], fine, [0.1, 1000.0]),
        None
    );
    assert_eq!(
        rejection([0, 1080], [1920, 1080], fine, [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
    assert_eq!(
        rejection([1920, 1080], [1920, 1200], fine, [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
    assert_eq!(
        rejection([2560, 1440], [1920, 1080], fine, [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
    assert_eq!(
        rejection(
            [1920, 1080],
            [1920, 1080],
            [f32::NAN, 0.0, 1.0, 1.0],
            [0.1, 1000.0]
        ),
        Some(StreamlineRejected::NotFinite)
    );
    assert_eq!(
        rejection([1920, 1080], [1920, 1080], fine, [0.0, 1000.0]),
        Some(StreamlineRejected::Projection)
    );
    // a size problem is named before a non-finite scale, as for_streamline checks them
    assert_eq!(
        rejection([0, 0], [1920, 1080], [f32::NAN; 4], [0.1, 1000.0]),
        Some(StreamlineRejected::Size)
    );
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation. Consume the frame even with generation off.
pub(crate) fn for_streamline(enabled: bool) -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take()?;
    if !enabled {
        return None;
    }
    if let Some(why) = streamline_rejection(
        inputs.render,
        inputs.vectors_size,
        inputs.copies.made_for,
        inputs.jitter.iter().chain(&inputs.vectors_scale).copied(),
        inputs.planes,
        inputs.fov,
        inputs.depth_inverted,
    ) {
        // A frame not given to Streamline leaves frame generation off, and nothing
        // else in play.log says why (#3280).
        // Each reason counted; said the first time and every 1000th, with its values.
        static REJECTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
        let count = REJECTED[why as usize].fetch_add(1, Relaxed) + 1;
        if count % 1000 == 1 {
            tracing::warn!(
                count,
                render = ?inputs.render,
                motion_vectors = ?inputs.vectors_size,
                copies = ?inputs.copies.made_for.map(|(w, h, _)| [w, u64::from(h)]),
                jitter = ?inputs.jitter,
                vectors_scale = ?inputs.vectors_scale,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "Streamline: a frame not given to frame generation: {}",
                why.name()
            );
        }
        if why == StreamlineRejected::Projection {
            NO_CAMERA.fetch_add(1, Relaxed);
        }
        return None;
    }
    // (`streamline_rejection` made the same projection; it is `Some` here)
    let projection = StreamlineProjection::new(
        inputs.planes,
        inputs.fov,
        inputs.render,
        inputs.depth_inverted,
    )?;
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        projection,
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset,
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

impl ForStreamline {
    /// Leave camera motion to the title's vectors, as in Darner. Using the
    /// title's clip-to-clip transforms here produced ghosting on object edges.
    pub(crate) fn constants(&self, reset_history: bool) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: self.projection.to_clip,
            clip_to_camera_view: self.projection.from_clip,
            clip_to_lens_clip: identity,
            clip_to_prev_clip: identity,
            prev_clip_to_clip: identity,
            jitter_offset: self.jitter,
            mvec_scale: [0, 1].map(|i| scale(self.vectors_scale[i]) / self.vectors_size[i] as f32),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: [0.0, 0.0, 0.0],
            camera_up: [0.0, 1.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            camera_fwd: [0.0, 0.0, 1.0],
            camera_near: self.projection.near,
            camera_far: self.projection.far,
            camera_fov: self.projection.fov,
            camera_aspect_ratio: self.projection.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset || reset_history),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}
