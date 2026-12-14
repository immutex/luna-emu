use super::*;

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
pub(crate) struct Counted {
    /// Not reset since it was made.
    pub(super) fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    pub(crate) fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    pub(super) fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
pub(crate) struct Chunk {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
    pub(super) gpu: u64,
    /// In a GPU upload heap ([`SCRATCH_ON_CARD`]): the card may copy into it
    /// ([`fill_late`]); an upload heap's buffer may only be read.
    pub(super) card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
pub(crate) struct Scratch {
    pub(in crate::host) chunks: Vec<(Chunk, u64)>,
    pub(in crate::host) current: usize,
    pub(in crate::host) used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

pub(crate) const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk: most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
pub(super) const SCRATCH_FIRST: u64 = 256 << 10;
pub(super) const SCRATCH_MIDDLE: u64 = 1 << 20;

/// A list can grow through one intermediate chunk before taking full-sized
/// chunks. The caller handles requests larger than SCRATCH_CHUNK separately.
pub(super) fn scratch_chunk_size(previous: Option<u64>, len: u64) -> u64 {
    if previous.is_none() && len <= SCRATCH_FIRST {
        SCRATCH_FIRST
    } else if previous.unwrap_or(0) < SCRATCH_MIDDLE && len <= SCRATCH_MIDDLE {
        SCRATCH_MIDDLE
    } else {
        SCRATCH_CHUNK
    }
}

#[cfg(test)]
#[test]
pub(super) fn scratch_chunks_grow_without_undersizing_a_request() {
    assert_eq!(scratch_chunk_size(None, SCRATCH_FIRST), SCRATCH_FIRST);
    assert_eq!(
        scratch_chunk_size(None, SCRATCH_FIRST + 256),
        SCRATCH_MIDDLE
    );
    assert_eq!(
        scratch_chunk_size(Some(SCRATCH_FIRST), SCRATCH_MIDDLE),
        SCRATCH_MIDDLE,
    );
    assert_eq!(scratch_chunk_size(Some(SCRATCH_MIDDLE), 256), SCRATCH_CHUNK);
    assert_eq!(
        scratch_chunk_size(None, SCRATCH_MIDDLE + 256),
        SCRATCH_CHUNK
    );
    assert_eq!(scratch_chunk_size(Some(SCRATCH_CHUNK), 256), SCRATCH_CHUNK);
}

#[cfg(test)]
#[test]
#[ignore = "requires a D3D12 device and mapped scratch buffers"]
pub(super) fn table_words_pack_between_aligned_scratch_views() {
    let list = host().expect("a D3D12 device").new_list().unwrap();
    let (first, offset, _) = list.scratch_words(1).unwrap();
    assert_eq!(offset, 0);
    let (second, offset, _) = list.scratch_words(3).unwrap();
    assert_eq!(first.as_raw(), second.as_raw());
    assert_eq!(offset, 4);

    let (cbv, offset, gpu, _) = list.scratch_view(1).unwrap();
    assert_eq!(cbv.as_raw(), first.as_raw());
    assert_eq!((offset, gpu % 256), (256, 0));
    // Keep the full CBV reservation. Leave one dword at the chunk's end.
    let words = (SCRATCH_FIRST - 512 - 4) / 4;
    assert_eq!(list.scratch_words(words as usize).unwrap().1, 512);
    let (last, offset, _) = list.scratch_words(1).unwrap();
    assert_eq!(last.as_raw(), first.as_raw());
    assert_eq!(offset, SCRATCH_FIRST - 4);
    let (next, offset, gpu, _) = list.scratch_view(1).unwrap();
    assert_ne!(next.as_raw(), first.as_raw());
    assert_eq!((offset, gpu % 256), (0, 0));
}

/// The most bytes of chunks kept while no list holds them.
pub(super) const SPARE_MOST: u64 = 128 << 20;

// Lists share their scratch chunks: a list takes a chunk when it first
// needs one, a small one first, and gives all of them back when it is
// reset or dropped, for the next list ([`SPARE`]). A list that kept every
// chunk it ever took (4 MiB each) for as long as it lived, used or not,
// and the host lists of held submissions, which live for one submission,
// each making theirs anew: some 57 upload buffers of 4 MiB made, zeroed
// and freed per frame of gameplay.

/// The lists' scratch memory (what draws read of constant buffer views
/// filled at submission, root views not on a 256-byte line, made
/// rectangles, replay tables) is in the card's memory, mapped for the CPU
/// to write, where the host has such heaps.
///
/// Upload memory is where vkd3d-proton chooses: in the card's memory
/// through the large BAR, within a budget of a sixteenth of the card, as
/// long as nothing was ever made in a GPU upload heap; from the first such
/// buffer on (the walks' page directory, `crate::memory`, or windows with
/// [`crate::shadow`]'s mapped windows) every upload buffer made is in the
/// PC's memory ("UPLOAD_HEAP memory will not use ReBar memory because the
/// game has allocated memory from the GPU_UPLOAD_HEAP in the past",
/// `libs/vkd3d/memory.c`), and every draw's constants are read over the
/// bus. A buffer asked for in a GPU upload heap is in the card's memory
/// whatever was made before. The CPU only writes scratch memory (fills at
/// submission, tables when recording); nothing reads it back.
///
/// Scratch chunks made in the card's memory, and their bytes.
pub(crate) static SCRATCH_ON_CARD: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes for scratch memory: in the card's memory
/// ([`SCRATCH_ON_CARD`]) if the host can, else upload memory.
#[track_caller]
pub(super) fn scratch_buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    if let Some((buffer, data)) = host.card_mapped_buffer(Pool::Bind, size) {
        crate::made::at("card-mapped buffer", size);
        SCRATCH_ON_CARD[0].fetch_add(1, Ordering::Relaxed);
        SCRATCH_ON_CARD[1].fetch_add(size, Ordering::Relaxed);
        return Some((buffer, data, true));
    }
    host.upload_buffer(Pool::Bind, size)
        .map(|(buffer, data)| (buffer, data, false))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same (or fitting) size, with the return timestamp for idle trimming.
pub(crate) struct Spare<T> {
    pub(super) kept: Vec<(T, u64, u64)>,
    pub(crate) bytes: u64,
}

impl<T> Spare<T> {
    pub(crate) const fn new() -> Self {
        Spare {
            kept: Vec::new(),
            bytes: 0,
        }
    }

    /// A kept thing of `size` bytes, the one given last.
    pub(crate) fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s, _)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// A kept thing fitting `[needed, max_bytes * 2]` (prefers exact `max_bytes`,
    /// else smallest size >= `needed` within `2x max_bytes`), returning `(item, cap)`.
    pub(crate) fn take_bucket(&mut self, needed: u64, max_bytes: u64) -> Option<(T, u64)> {
        if let Some(at) = self.kept.iter().rposition(|(_, s, _)| *s == max_bytes) {
            let (item, size, _) = self.kept.remove(at);
            self.bytes -= size;
            return Some((item, size));
        }
        let limit = max_bytes.saturating_mul(2);
        let at = self
            .kept
            .iter()
            .enumerate()
            .filter(|(_, (_, s, _))| *s >= needed && *s <= limit)
            .min_by_key(|(i, (_, s, _))| (*s, usize::MAX - *i))
            .map(|(i, _)| i)?;
        let (item, size, _) = self.kept.remove(at);
        self.bytes -= size;
        Some((item, size))
    }

    /// Most recently returned item regardless of size.
    pub(crate) fn take_any(&mut self) -> Option<T> {
        let (item, size, _) = self.kept.pop()?;
        self.bytes -= size;
        Some(item)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    pub(crate) fn give(&mut self, thing: T, size: u64, most: u64, now_ms: u64) -> Option<T> {
        if self.bytes.saturating_add(size) > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size, now_ms));
        None
    }

    /// Drains items idle for at least `idle_ms`, returning them to drop outside the lock.
    pub(crate) fn trim_idle(&mut self, now_ms: u64, idle_ms: u64) -> Vec<T> {
        let mut trimmed = Vec::new();
        let mut keep = 0usize;
        for i in 0..self.kept.len() {
            if now_ms.saturating_sub(self.kept[i].2) >= idle_ms {
                continue;
            }
            if keep != i {
                self.kept.swap(keep, i);
            }
            keep += 1;
        }
        if keep < self.kept.len() {
            for (item, size, _) in self.kept.drain(keep..) {
                self.bytes -= size;
                trimmed.push(item);
            }
        }
        trimmed
    }
}

pub(crate) struct BudgetBuffers {
    pub(super) mapped: (ID3D12Resource, usize),
    pub(super) card: Option<ID3D12Resource>,
}

// SAFETY: D3D12 resources are free-threaded; `mapped.1` is accessed only by
// the list holding this pair while idle/recording/after completion.
unsafe impl Send for BudgetBuffers {}

pub(super) fn budget_pair_bytes(pair: &BudgetBuffers) -> u64 {
    if pair.card.is_some() {
        128 << 10
    } else {
        64 << 10
    }
}

pub(super) fn indirect_bucket(bytes: u64) -> u64 {
    let needed = bytes.max(64 << 10);
    if needed <= (16 << 20) {
        needed.next_power_of_two()
    } else {
        needed.next_multiple_of(64 << 10)
    }
}

pub(super) const SPARE_BUDGET_MOST: u64 = 16 << 20;
pub(super) const SPARE_CARD_CONSTANTS_MOST: u64 = 64 << 20;
pub(super) const SPARE_INDIRECT_MOST: u64 = 32 << 20;
pub(super) const HOST_LIST_SPARE_IDLE_MS: u64 = 10_000;

/// Scratch chunks no list holds.
pub(super) static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());
/// Idle indirect budget pairs returned by `HostList::clear`.
pub(super) static SPARE_BUDGET: Mutex<Spare<BudgetBuffers>> = Mutex::new(Spare::new());
/// Idle 1 MiB card constant buffers returned by `HostList::clear`.
pub(super) static SPARE_CARD_CONSTANTS: Mutex<Spare<ID3D12Resource>> = Mutex::new(Spare::new());
/// Idle indirect argument scratch buffers returned by `HostList::clear`.
pub(super) static SPARE_INDIRECT: Mutex<Spare<ID3D12Resource>> = Mutex::new(Spare::new());

pub(crate) fn trim_host_list_spares(now_ms: u64) {
    let dropped_budget = SPARE_BUDGET
        .lock_or_poison()
        .trim_idle(now_ms, HOST_LIST_SPARE_IDLE_MS);
    let dropped_constants = SPARE_CARD_CONSTANTS
        .lock_or_poison()
        .trim_idle(now_ms, HOST_LIST_SPARE_IDLE_MS);
    let dropped_indirect = SPARE_INDIRECT
        .lock_or_poison()
        .trim_idle(now_ms, HOST_LIST_SPARE_IDLE_MS);
    drop((dropped_budget, dropped_constants, dropped_indirect));
}

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
pub(crate) fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if let Some(chunk) = SPARE.lock_or_poison().take(size) {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data, card) = scratch_buffer(host, size)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
pub(crate) fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let now = now_ms();
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock_or_poison();
        for (chunk, size) in chunks {
            match spare.give(chunk, size, SPARE_MOST, now) {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}
