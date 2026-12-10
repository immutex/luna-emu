use super::kept::*;
use super::*;

/// The kept views of table entries, by the entry's index, in pages made at
/// their first use.
#[derive(Default)]
pub(super) struct Entry {
    /// The record words it answers and its slot: the generation (with
    /// [`TEXTURE`] for what it views) above, the heap slot below; 0 none.
    pub(super) key: AtomicU64,
    /// The frame of its last use plus one (written at most once a frame,
    /// [`touch`]); 0: it holds no view.
    pub(super) used: AtomicU64,
    /// Its kept view, made and let go under this lock.
    pub(super) kept: Mutex<Option<Arc<Kept>>>,
    /// Where `kept` is, for a bind to read with no lock ([`kept_answering`]):
    /// stored before the key that names its slot, and cleared or replaced
    /// before the view is let go ([`retire`]); null none.
    pub(super) view: AtomicPtr<Kept>,
    /// Of an entry of [`PLACED_TABLE`]: the generation it is given out at
    /// (0: never given), moved when it ends ([`left`]).
    pub(super) generation: AtomicU32,
}
pub(super) const PAGE: usize = 1 << 12;
pub(super) const PAGES: usize = 1 << 10;

/// Entries by index, in pages made at their first use.
pub(super) struct Table(pub(super) [OnceLock<Box<[Entry]>>; PAGES]);

impl Table {
    /// Entry `i`, its page made now if it is not yet; none past the table.
    pub(super) fn entry(&self, i: u32) -> Option<&Entry> {
        let page = self
            .0
            .get(i as usize / PAGE)?
            .get_or_init(|| (0..PAGE).map(|_| Entry::default()).collect());
        page.get(i as usize % PAGE)
    }

    /// Entry `i`, if its page is made.
    pub(super) fn made(&self, i: u32) -> Option<&Entry> {
        self.0.get(i as usize / PAGE)?.get()?.get(i as usize % PAGE)
    }
}

pub(super) static TABLE: Table = Table([const { OnceLock::new() }; PAGES]);
/// The entries of the views of placed memory whose end is told (shader
/// views of placed textures and of mip handles, views of the pieces of
/// streamed buffers), by the number their records carry ([`named`]).
pub(super) static PLACED_TABLE: Table = Table([const { OnceLock::new() }; PAGES]);
/// The flag of [`Entry::key`] in the generation's kind bits (0 for a
/// table entry): the view is of a texture.
pub(super) const TEXTURE: u32 = 1 << 31;

/// The table's entry `i`, its page made now if it is not yet; none past the
/// table.
pub(super) fn entry(i: u32) -> Option<&'static Entry> {
    TABLE.entry(i)
}

/// The table's entry `i`, if its page is made.
pub(super) fn entry_made(i: u32) -> Option<&'static Entry> {
    TABLE.made(i)
}

/// Whether the entry key `key` answers for records of `generation`.
pub(super) fn answers(key: u64, generation: u32) -> bool {
    key != 0 && (key >> 32) as u32 & !TEXTURE == generation
}
