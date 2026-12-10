use super::camera::*;
use super::*;

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    /// The `FfxApiResourceState` reported by the title for `depth` and `vectors`.
    pub depth_state: u32,
    pub vectors_state: u32,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
pub(super) struct InputCopies {
    pub(super) depth: ID3D12Resource,
    pub(super) vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    pub(super) made_for: [(u64, u32, i32); 2],
}

/// A frame's inputs, from its dispatch to its present.
pub(super) struct Inputs {
    pub(super) copies: Arc<InputCopies>,
    pub(super) render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    pub(super) vectors_size: [u32; 2],
    pub(super) vectors_scale: [f32; 2],
    pub(super) jitter: [f32; 2],
    pub(super) reset: bool,
    pub(super) planes: [f32; 2],
    pub(super) fov: f32,
    pub(super) depth_inverted: bool,
    pub(super) vectors_jittered: bool,
    pub(super) vectors_at_output: bool,
    pub(super) camera: Option<Camera>,
}

pub(super) static COPIES: Mutex<Option<Arc<InputCopies>>> = Mutex::new(None);

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
pub(super) static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
pub(super) static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
pub(super) static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
pub(super) static GENERATED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static PRESENTED: AtomicU64 = AtomicU64::new(0);
pub(super) static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
pub(super) static FAILED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
pub(super) static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
pub(super) static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
pub(super) static RESETS: AtomicU64 = AtomicU64::new(0);
pub(super) static LATE: AtomicU64 = AtomicU64::new(0);
pub(super) static DROPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static COPIED: AtomicU64 = AtomicU64::new(0);
pub(super) static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
pub(super) static FEATURES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static COPIES_MADE: AtomicU64 = AtomicU64::new(0);
