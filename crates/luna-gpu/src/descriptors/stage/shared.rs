use super::kept::*;
use super::live::*;
use super::ranged::*;
use super::*;

/// The kept views of placed memory, in [`SHARDS`] maps by the record's
/// hash. A record's map is locked while its view is made, so it is made
/// once.
pub(super) const SHARDS: usize = 64;
pub(super) type Map<T> = HashMap<u64, T, BuildHasherDefault<KeyHasher>>;
pub(super) static SHARED: [Mutex<Option<Map<Arc<Kept>>>>; SHARDS] =
    [const { Mutex::new(None) }; SHARDS];
/// The views of [`SHARED`] with a range: by the record's words, with the
/// view. A view is put here and taken out with its map locked, where it is
/// put into and taken out of the map (the map's lock first, then this one;
/// [`changed`] takes this one alone). A view taken out is let go once this
/// lock is let go, after it ended out of its map ([`retire`]).
pub(super) static RANGED_PLACED: Mutex<Option<Ranged<u64, Arc<Kept>>>> = Mutex::new(None);

/// Takes the view kept under record words `key` out of [`RANGED_PLACED`],
/// for the caller to let go. Called with the record's map locked.
pub(super) fn unranged(key: u64) -> Option<Arc<Kept>> {
    RANGED_PLACED.lock_or_poison().as_mut()?.remove(key)
}

/// The map of [`SHARED`] the record `key` is in.
pub(super) fn shard(key: u64) -> &'static Mutex<Option<Map<Arc<Kept>>>> {
    let mut h = KeyHasher::default();
    h.write_u64(key);
    &SHARED[(h.finish() >> 40) as usize % SHARDS]
}

/// Diagnostics: where the memory `[start, end)` of a placed buffer view
/// lies, by whose lifetime it has in the title: 0 the transient pool (a
/// page is used again only once the GPU passed the submission that
/// released it), 1 elsewhere in the graphics heap (`heap`, its runs: the
/// frame heaps, dead at the flip that selects their buffer again, and the
/// pools and record regions beside them, which stay), 2 anywhere else
/// (buffer objects' memory, streamed data).
#[cfg(feature = "diagnostics")]
pub(super) fn memory_class(heap: &[(u64, u64)], (start, end): (u64, u64)) -> usize {
    if crate::regions::in_execute_read(start as usize, (end - start) as usize) {
        0
    } else if within(heap, start, end) {
        1
    } else {
        2
    }
}

/// Whether `[start, end)` lies in one of `runs`.
pub(super) fn within(runs: &[(u64, u64)], start: u64, end: u64) -> bool {
    runs.iter().any(|&(from, to)| start >= from && end <= to)
}
