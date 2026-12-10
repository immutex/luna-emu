use super::at::*;
use super::*;

/// A class table entry (56 bytes).
#[derive(Clone, Copy)]
pub(super) struct Class(pub(super) usize);

impl Class {
    pub(super) fn word(self, offset: usize) -> u16 {
        // SAFETY: inside the title's class entry.
        unsafe { get(self.0 + offset) }
    }
    pub(super) fn key(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0) }
    }
    pub(super) fn d1(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 4) }
    }
    pub(super) fn n(self) -> u32 {
        (self.d1() >> 24) & 7
    }
    /// Description flag 0x8000000: the view of a whole swap moves at the
    /// release, not at the swap-in.
    pub(super) fn late_view(self) -> bool {
        self.d1() & 0x800_0000 != 0
    }
    /// `E`: the class's level entries.
    pub(super) fn entries(self) -> u32 {
        (self.d1() & 7) + u32::from(self.key() >= 0x1000_0000)
    }
    /// The entry where a count of `k` levels starts.
    pub(super) fn first(self, k: u32) -> u32 {
        self.entries().wrapping_sub(k)
    }
    /// The level entry's offset and pages in the full layout (4 KiB units).
    pub(super) fn offset(self, entry: u32) -> u16 {
        self.word(24 + 2 * entry as usize)
    }
    pub(super) fn pages(self, entry: u32) -> u16 {
        self.word(32 + 2 * entry as usize)
    }
    pub(super) fn slices(self) -> u16 {
        self.word(40)
    }
    pub(super) fn stride(self) -> u16 {
        self.word(42)
    }
    /// The full texture's bytes (+44) and the in-place base (+48).
    pub(super) fn size(self) -> u32 {
        // SAFETY: inside the class entry.
        unsafe { get(self.0 + 44) }
    }
    pub(super) fn base(self) -> u16 {
        self.word(48)
    }
    pub(super) fn desc(self) -> usize {
        self.0 + 8
    }
}

/// A mip slot (16 bytes): +0 the texture, +8 a dword, +11 the loads
/// pending, +12 the levels requested, +14 the levels resident.
#[derive(Clone, Copy)]
pub(super) struct Slot(pub(super) usize);

impl Slot {
    pub(super) fn texture(self) -> u64 {
        // SAFETY: the title's slot.
        unsafe { get(self.0) }
    }
    pub(super) fn set_texture(self, texture: u64) {
        // SAFETY: as above.
        unsafe { put(self.0, texture) }
    }
    pub(super) fn dword8(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    pub(super) fn pending(self) -> &'static AtomicU8 {
        // SAFETY: the title's byte, which it changes with locked
        // instructions.
        unsafe { &*((self.0 + 11) as *const AtomicU8) }
    }
    pub(super) fn requested(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 12) }
    }
    pub(super) fn set_requested(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 12, levels as u8) }
    }
    pub(super) fn resident(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 14) }
    }
    pub(super) fn set_resident(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 14, levels as u8) }
    }
    /// The first level the view shows: of min(requested, resident) levels,
    /// 15 (the coarsest only) for none.
    pub(super) fn shown(self, class: Class) -> u32 {
        let levels = self.requested().min(self.resident());
        if levels != 0 {
            class.first(u32::from(levels))
        } else {
            15
        }
    }
}

/// A job entry (16 bytes): the levels and the texinfo, then the memory.
#[derive(Clone, Copy)]
pub(super) struct Entry(pub(super) usize);

impl Entry {
    pub(super) fn levels(self) -> u64 {
        // SAFETY: the title's job entry.
        unsafe { get(self.0) }
    }
    pub(super) fn texinfo(self) -> usize {
        (self.levels() & TEXINFO) as usize
    }
    pub(super) fn cur(self) -> u32 {
        (self.levels() & 7) as u32
    }
    pub(super) fn wanted(self) -> u32 {
        (self.levels() >> 61) as u32
    }
    pub(super) fn memory(self) -> u64 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    pub(super) fn set_memory(self, memory: u64) {
        // SAFETY: as above.
        unsafe { put(self.0 + 8, memory) }
    }
}

/// A texture's memory field.
pub(super) fn memory(texture: u64) -> u64 {
    // SAFETY: the title's texture.
    unsafe { get(texture as usize + 0x18) }
}

pub(super) fn set_memory(texture: u64, value: u64) {
    // SAFETY: the title's texture.
    unsafe { put(texture as usize + 0x18, value) }
}

/// What a premise of these replacements that turns out wrong looks like;
/// each said once (a release build prints them).
#[derive(Clone, Copy)]
pub(super) enum Warn {
    /// A value the title gives back, or asks about, as a handle is not one.
    NotHandle,
    /// A small handle given back with no size counted for it, or at another
    /// size than it was counted at.
    SmallCount,
    /// `tex_get_gpu_address` asked of a texture whose memory is a mip
    /// handle.
    AddressOfHandle,
    /// A view at a handle through the alias-format path.
    ViewOfHandle,
    /// The CPU reader's texture: none, its memory no handle, or a handle
    /// not handed out for a CPU reader.
    Reader,
    /// The reader's plain image does not fit the item.
    ReaderImage,
    /// A loaded texture placed with no memory, or with a handle already in
    /// its memory field: no handle is handed out for it.
    LoadedMemory,
    /// A level's plain image from the layer does not have the measures of
    /// the layout it is laid out by.
    LoadedImage,
    /// A readback item of a loaded texture with a GPU copy destination
    /// (+0x50): the title recorded a copy from the handle.
    LoadedCopy,
    /// A CPU sampler view's layout from the title (`g_tex_cpu_view_layouts_q`)
    /// missing, or for other measures than its texture's level.
    ViewLayout,
    /// The colour ramp's texture is no loaded handle's, or has no plain
    /// image (a resource object).
    RampTexture,
}

pub(super) static WARNED: [AtomicBool; 11] = [const { AtomicBool::new(false) }; 11];

pub(super) fn warn(kind: Warn, what: impl FnOnce() -> String) {
    if !WARNED[kind as usize].swap(true, Ordering::Relaxed) {
        tracing::warn!("mips: {}", what());
    }
}

/// A branch of the title's function that is not transcribed (each named
/// where it stands): one its callers cannot reach, or one where the title
/// itself stops at a breakpoint. Said, then the process stops.
pub(super) fn unreached(address: u64, what: &str) -> ! {
    tracing::error!(
        "mips: the title's branch at {address:#x} was reached ({what}), which is not transcribed; stopping"
    );
    std::process::abort()
}
