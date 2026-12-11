use super::detile::*;
use super::loaded::*;
use super::store::*;
use super::*;

/// What a handle stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own (the title's fresh
    /// range): the levels from `first` on, laid out from offset 0.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, per slice, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key (the class table entry's first qword).
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// `tex_desc_to_d3d_desc_thunk(class + 8, bind 8, allow_swizzle 1)`
    /// writes it and as the title's views of the texture carry it.
    pub desc: [u32; 14],
    /// The first title level (of `desc`'s levels) the range will hold when
    /// its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level
    /// ([`cpu_image`]): a plain image of level 0 is kept when it is detiled.
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted
    /// to start at `first` (width and height halved `first` times, `first`
    /// levels fewer), not a prefix of the full description's image: the
    /// title's cube view of a whole range (`desc_rewrite_texture_srv_mip_range`
    /// 0x144ECC6C6), whose faces lie one such image apart.
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]); none where
    /// the front end found no file record for the texinfo.
    pub content: Option<Content>,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path (the file record's +36) and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's texture: its content and the first title level
/// it holds (module comment, "Kept textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Name {
    pub(super) path: u32,
    pub(super) index: u32,
    pub(super) first: u32,
}

/// With [`kept_check`]: a hash of the detiled bytes of each (level, slice)
/// piece of a texture, with the kind and `shifted` of the handle whose read
/// brought it.
pub(super) type Hashes = BTreeMap<(u32, u32), (u64, Kind, bool)>;

/// A change of a handle's level set ([`hand_out`], [`set_levels`]).
pub(super) struct Change {
    /// Its number in the handle's changes.
    pub(super) id: u64,
    /// The first title level the handle holds once it is complete.
    pub(super) first: u32,
    /// The title levels it brings, `[from, to)`: those the handle did not
    /// hold before it (none for a drop).
    pub(super) new: (u32, u32),
    /// Whether `first` was clamped down the mip chain (`first > requested`) by
    /// the tex-dim cap when this change opened: detiling then does not flag a
    /// read covering only the skipped top levels as misplaced.
    pub(super) capped: bool,
    /// The texture of its levels; none where the layout library does not
    /// know the description, or the host makes no such texture.
    pub(super) shape: Option<Arc<Shape>>,
    pub(super) hosted: Option<Arc<Hosted>>,
    /// Its buffers not yet landed and detiled.
    pub(super) open: u32,
    pub(super) issued: bool,
    /// At least one of its storage reads failed.
    pub(super) read_failed: bool,
    /// The new levels' pieces detiled from its buffers, (level, slice).
    pub(super) done: BTreeSet<(u32, u32)>,
    /// With `range.cpu_read`: level 0's slices detiled for this change.
    pub(super) cpu_slices: BTreeMap<u32, Vec<u8>>,
    /// The name of its texture, if the handle's content has one.
    pub(super) name: Option<Name>,
    /// Its texture was found in the store ([`Store::find`]): the change is
    /// one of its users and reads nothing (but with [`kept_check`]); with
    /// the texture's hashes.
    pub(super) found: bool,
    pub(super) found_hashes: Option<Arc<Hashes>>,
    /// With [`kept_check`]: the hashes of the pieces its reads brought.
    pub(super) hashes: Hashes,
}

/// A handle's record.
pub(super) struct Record {
    pub(super) range: Range,
    /// `range.desc` as the views' descriptions are compared
    /// (`crate::resource::placed_desc_key`).
    pub(super) key: [u32; 14],
    /// The texture the handle shows (the registry's entry at the handle):
    /// its first title level, shape and texture. None before the first
    /// change is complete.
    pub(super) shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    /// The name under which the store has the texture shown, if it is the
    /// store's (the handle is one of its users); with [`kept_check`], its
    /// pieces' hashes.
    pub(super) shown_name: Option<Name>,
    pub(super) shown_hashes: Option<Arc<Hashes>>,
    /// The first level the title last requested (`range.first` at hand-out,
    /// updated on each [`set_levels`]). While `requested_target` is below
    /// the last change's first level, `[requested_target, first)` was
    /// skipped by an earlier cap and never read; even if the cap later
    /// relaxes, [`set_levels`] keeps `first` clamped there until the title
    /// drops to `requested >= first`.
    pub(super) requested_target: u32,
    /// Changes not resolved, oldest first.
    pub(super) changes: VecDeque<Change>,
    pub(super) next_change: u64,
    /// With `range.cpu_read`: the first successfully uploaded image of
    /// level 0.
    pub(super) cpu_image: Option<CpuImage>,
    /// A loaded handle's own ([`hand_out_loaded`]); none for a mip handle.
    /// A loaded handle's `range` is its texture as one load: the texture
    /// object for the texinfo, no class, kind [`Kind::Whole`] from level 0,
    /// its bytes' size; it has no changes, and shows its one texture from
    /// its hand-out on.
    pub(super) loaded: Option<Box<Loading>>,
}

/// A transient buffer: the destination of one read of a handle.
pub(super) struct Buffer {
    pub(super) handle: u64,
    /// The change it was asked for; none: its bytes are dropped (a handle
    /// not known, or with no change open).
    pub(super) change: Option<u64>,
    /// Its place in the range's image (from the value of the memory field).
    pub(super) offset: u64,
    /// Its bytes: the map's reference, given up when every byte has landed
    /// (module comment, "Release").
    pub(super) memory: Arc<Memory>,
    /// The pieces said landed ([`landed`]): disjoint ranges from its start,
    /// start to end, those that meet or touch joined; the bytes they cover;
    /// whether a request into it failed.
    pub(super) landed: BTreeMap<usize, usize>,
    pub(super) covered: usize,
    pub(super) failed: bool,
    /// With [`kept_check`], a read of a change answered from the store:
    /// what its bytes are compared with.
    pub(super) check: Option<Box<Check>>,
}

/// A transient buffer's bytes, freed with the last reference to them: the
/// map's, and one per storage request that names memory in them, from the
/// request's enqueue to its end ([`Hold`]).
pub(super) struct Memory {
    pub(super) at: *mut u8,
    pub(super) len: usize,
}

// SAFETY: plain heap memory, written by the storage workers through their
// requests' destinations (each request its own bytes) and read by the
// detiling once every byte has landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

impl Memory {
    /// `len` zeroed bytes.
    pub(super) fn zeroed(len: usize) -> Arc<Memory> {
        let at = Box::into_raw(vec![0u8; len].into_boxed_slice()).cast::<u8>();
        Arc::new(Memory { at, len })
    }

    /// The bytes, to read.
    ///
    /// # Safety
    /// Every byte has landed: no request writes them but one that brings
    /// bytes already landed again (said, [`OUTSIDE`]).
    pub(super) unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: `zeroed`'s allocation, live while `self` is; the caller's.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: the box `zeroed` made, freed only here.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.len)) });
    }
}

/// What a storage request whose destination lies in a transient buffer
/// holds, from its enqueue ([`destination`]) to its end ([`landed`], or the
/// request dropped unrun): the buffer's memory, and the bytes of it the
/// request writes, `[from, from + len)` from its start.
pub struct Hold {
    pub(super) memory: Arc<Memory>,
    pub(super) from: usize,
    pub(super) len: usize,
}

/// A read made only for [`kept_check`]: the found texture and what filled
/// it, and what the read brings had the change not been found.
pub(super) struct Check {
    pub(super) name: Name,
    pub(super) key: [u32; 14],
    pub(super) kind: Kind,
    pub(super) shifted: bool,
    pub(super) first: u32,
    pub(super) new: (u32, u32),
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    pub(super) expected: Option<Arc<Hashes>>,
}

/// An index of handles: its next handle's generation and its record.
pub(super) struct Slot {
    pub(super) generation: u16,
    pub(super) record: Option<Record>,
}

#[derive(Default)]
pub(super) struct Mips {
    pub(super) slots: Vec<Slot>,
    pub(super) free: VecDeque<u32>,
    /// By the address of their bytes.
    pub(super) buffers: BTreeMap<usize, Buffer>,
    pub(super) store: Store,
}

pub(super) static MIPS: Mutex<Option<Mips>> = Mutex::new(None);

pub(super) fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let mut g = MIPS.lock_or_poison();
    f(g.get_or_insert_with(Mips::default))
}

/// Buffers registered and not landed: with none, a request's destination
/// is title memory, with no look at the map ([`destination`]).
pub(super) static BUFFERS: AtomicU64 = AtomicU64::new(0);
