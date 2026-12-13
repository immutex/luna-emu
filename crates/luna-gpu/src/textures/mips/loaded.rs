use super::*;

/// A loaded texture at its place (`tex_init_loaded_q`, replaced whole in
/// the front end): what [`hand_out_loaded`] takes.
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (its address: a name for the
    /// diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, whole there (a resource's
    /// chunks are read before its place), and their size.
    pub memory: usize,
    pub size: u64,
    /// Maximum prefix the title's CPU row reader can address for this width.
    pub row_prefix_len: usize,
}

/// A loaded handle's own part of its record.
pub(super) struct Loading {
    /// The texture's memory field names the handle ([`field_names`]), and
    /// whether the front end has said so once (before that the handle lives
    /// whatever names it: the title is creating its resource).
    pub(super) field: bool,
    pub(super) told: bool,
    /// The layer's resource objects at the handle that live
    /// (`crate::resource` `at_handle`).
    pub(super) objects: u32,
    /// Original bytes, including tile padding that no GPU readback can supply.
    /// Discarded when a resource object can start changing the texture.
    pub(super) row_prefix: Option<Arc<[u8]>>,
    /// Its upload while the drain has not sent it ([`sent`]): where
    /// [`level_image`] reads its levels; and whether the drain has sent its
    /// upload and exchange (its texture is in its resting state from then).
    pub(super) unsent: Option<Unsent>,
    pub(super) sent: bool,
    /// Its detile failed or was incomplete ([`publish_detiled`]): no texture
    /// is read from it any more, and no object is made at it.
    pub(super) failed: bool,
    /// Its detile is on the detile thread (`super::detile::send_detile`)
    /// and has not landed: [`level_image`] waits for that landing (outside
    /// the handles' lock) before it reads. None when the detile ran on the
    /// placing thread, or once it has landed.
    pub(super) landing: Option<Arc<Land>>,
}

/// A deferred detile's landing: its thread sets the flag once its job is
/// over — landed, skipped, or lost to a panic — and every waiter is woken.
/// A waiter takes its own `Arc` of this out of the record and waits
/// without the handles' lock (`level_image`), so the record can go before
/// the job does without a lost wake.
pub(super) struct Land(std::sync::Mutex<bool>, std::sync::Condvar);

impl Land {
    pub(super) fn fresh() -> Self {
        Land(std::sync::Mutex::new(false), std::sync::Condvar::new())
    }

    /// Tells the landing. Idempotent: the job's thread and its loop may
    /// both tell it.
    pub(super) fn land(&self) {
        let mut done = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.1.notify_all();
    }

    /// Waits for the landing. Unbounded on purpose: a detile always lands
    /// (the thread signals every end of every job), and a timeout here
    /// would hand `None` to front-end readers that take a live shown
    /// handle's `None` as unreachable.
    pub(super) fn wait(&self) {
        let mut done = self.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.1.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// A loaded handle's upload memory, kept until its upload is on the queue.
pub(super) struct Unsent {
    /// Keeps the memory mapped.
    pub(super) _buffer: ID3D12Resource,
    /// The mapping's start: the footprints' offsets are from there.
    pub(super) base: *const u8,
    pub(super) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: the mapping of a live upload buffer the card only reads; it is
// read under the handles' lock.
unsafe impl Send for Unsent {}
