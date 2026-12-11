use super::livestats::*;
use super::mapped::*;
use super::pieces::*;
use super::winlookup::*;
use super::*;

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later. A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
pub(super) const IDLE_SHADOW_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Groups retired items into `<= IDLE_SHADOW_BATCH_BYTES` chunks so `retire_release`
/// locks are amortized while oversized evictions stay bounded in `bury`.
pub(super) fn batch_shadow_chunks<T>(
    items: Vec<T>,
    len_of: impl Fn(&T) -> u64,
    mut emit: impl FnMut(usize, Vec<T>),
) {
    let mut batch: Vec<T> = Vec::new();
    let mut batch_bytes: usize = 0;
    for item in items {
        let len = usize::try_from(len_of(&item)).unwrap_or(usize::MAX);
        if !batch.is_empty() && batch_bytes.saturating_add(len) > IDLE_SHADOW_BATCH_BYTES {
            emit(batch_bytes, std::mem::take(&mut batch));
            batch_bytes = 0;
        }
        batch_bytes = batch_bytes.saturating_add(len);
        batch.push(item);
    }
    if !batch.is_empty() {
        emit(batch_bytes, batch);
    }
}

/// How long a window has to have been idle before [`let_go_idle`] lets it
/// go: the shortest wait when the host refused memory a moment ago
/// (`crate::host::relieve`), whatever the PC's free memory says (`by_ram`,
/// not asked then).
pub(super) fn idle_wait_ms(relieving: bool, by_ram: impl FnOnce() -> u64) -> u64 {
    if relieving { 2_000 } else { by_ram() }
}

/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    if LOOSE_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let idle_ms = idle_wait_ms(crate::host::relieving(), || {
        crate::host::ram_idle_ms(crate::host::available_physical_ram())
    });
    // With the card's memory at its target, a window whose copy is in
    // it goes after the shortest wait, whatever the PC's memory says.
    let vram_tight = crate::cardmem::figures().is_some_and(|f| f.used + f.reserve() >= f.target());
    let vram_idle_ms = if vram_tight {
        idle_ms.min(2_000)
    } else {
        idle_ms
    };
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.lock_or_poison();
        if map.is_empty() {
            LOOSE_LEN.store(0, Ordering::Release);
            return;
        }
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                // A window of memory the GPU owns holds its bytes alone:
                // kept.
                let limit_ms = if s.mapped || s.card.is_some() {
                    vram_idle_ms
                } else {
                    idle_ms
                };
                !s.owned
                    && Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), limit_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        let gone: Vec<Arc<Shadow>> = idle
            .into_iter()
            .filter_map(|key| map.remove(&key))
            .collect();
        LOOSE_LEN.store(map.len(), Ordering::Release);
        gone
    };
    if gone.is_empty() {
        return;
    }
    let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
    crate::host::trail(|| {
        format!(
            "sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot",
            bytes >> 10
        )
    });
    for shadow in &gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
    }
    // Hand off release-only Shadow drops in <=16 MiB batches to bounded
    // larp-reaper once in-flight submissions complete.
    batch_shadow_chunks(
        gone,
        |s| s.len,
        |batch_bytes, batch| {
            crate::host::retire_release(batch_bytes, batch);
        },
    );
    // Periodically reap dropped Weak<Shadow> entries from CARDED even when
    // card_dirty takes its lock-free fast path.
    if let Ok(mut carded) = super::cardmem::CARDED.try_lock() {
        carded.retain(|weak| weak.strong_count() > 0);
    }
}

/// Of windows outside buffers, each given as its copy (the `Arc`'s
/// address), its bytes, the holders of the `Arc` and the references on its
/// host buffer, each copy once: how many there are and their bytes; those
/// something holds beside their table (a list not yet reset, a pass over
/// the heap, a numbering of `crate::memory`) and their bytes; those a view
/// slot shows (a slot keeps the buffer it views) and their bytes. The last
/// two are what [`let_go_idle`] leaves however long nothing asked for them.
pub(super) fn windows_held(windows: impl Iterator<Item = (usize, u64, usize, u32)>) -> [u64; 6] {
    let mut seen = crate::host::FastSet::default();
    let mut out = [0u64; 6];
    for (copy, bytes, holders, references) in windows {
        if !seen.insert(copy) {
            continue;
        }
        out[0] += 1;
        out[1] += bytes;
        if holders > 1 {
            out[2] += 1;
            out[3] += bytes;
        }
        if references > 1 {
            out[4] += 1;
            out[5] += bytes;
        }
    }
    out
}

/// Every build's memory line, once a minute and at the first report: the
/// process's memory beside what of the layer's grows with the time played
/// and what keeps it (a run whose memory grows for hours says here which of
/// these grew with it).
pub(crate) fn memory_line() {
    const EVERY_MS: u64 = 60_000;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now < next
        || NEXT
            .compare_exchange(next, now + EVERY_MS, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let windows = {
        let loose = LOOSE.lock_or_poison();
        windows_held(loose.values().map(|s| {
            (
                Arc::as_ptr(s) as usize,
                s.len,
                Arc::strong_count(s),
                crate::host::references(&s.buffer),
            )
        }))
    };
    let kept: u64 = POOL
        .lock_or_poison()
        .iter()
        .map(|v| v.capacity() as u64)
        .sum();
    let numbered = crate::memory::held();
    let (started, finished) = crate::host::submissions();
    let waiting = crate::host::retired_waiting();
    tracing::info!(
        "memory: process {} MB private and resident; host copies of title memory {} alive {} MB; placed textures kept \
         {}; snapshot buffers kept {} MB; submissions started and not finished {}; objects waiting for one to finish {}{}",
        crate::host::private_resident() >> 20,
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed) >> 20,
        crate::resource::placed_textures(),
        kept >> 20,
        started.saturating_sub(finished),
        waiting,
        crate::host::commit_fields(crate::host::private_bytes(), crate::host::system_commit()),
    );
    tracing::info!(
        "  windows of title memory outside buffers {} alive {} MB ({} MB mapped in the card's memory), {} of them {} MB \
         held beside their table, {} of them {} MB shown by a view slot, {} let go so far {} MB",
        windows[0],
        windows[1] >> 20,
        MAPPED[0].load(Ordering::Relaxed) >> 20,
        windows[2],
        windows[3] >> 20,
        windows[4],
        windows[5] >> 20,
        LET_GO[0].load(Ordering::Relaxed),
        LET_GO[1].load(Ordering::Relaxed) >> 20,
    );
    tracing::info!(
        "  copies numbered for shaders that read title memory by address {} alive {} MB, {} of them {} MB named by \
         none lately, {} held by nothing else let go so far {} MB",
        numbered[0],
        numbered[1] >> 20,
        numbered[2],
        numbered[3] >> 20,
        numbered[4],
        numbered[5] >> 20,
    );
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.lock_or_poison();
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock_or_poison();
        (
            pool.len() as u64,
            pool.iter().map(|v| v.capacity() as u64).sum::<u64>(),
        )
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
