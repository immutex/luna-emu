use super::counters::*;
#[cfg(feature = "diagnostics")]
use super::passes::*;
use super::pool::*;
use super::shown::*;
use super::slabs::*;
use super::*;

/// The layer's record of a host structure, by its name in [`MAP`].
pub(super) struct Structure {
    /// The buffer it lies in: the [`Block`] of the title's structure memory its name lies in, or
    /// its [`Slab`]'s ([`lease`](Structure::lease)).
    pub(super) resource: ID3D12Resource,
    /// Its card address: its name for one the title allocates, its range's for a prebuilt one.
    pub(super) gpu: u64,
    /// The host's size of it.
    pub(super) size: u64,
    /// Its range of a [`Slab`]: a prebuilt structure's (made by a rehydrate). `None`: one the
    /// title allocates.
    pub(super) lease: Option<Arc<Lease>>,
    /// One the title allocates in a reserved [`Block`]: the span of its bytes ([`placed`]), held
    /// by the record, the top levels built over it ([`Holds`]) and every list and heap slot that
    /// names it. `None` in a slab or a block made whole.
    pub(super) span: Option<Arc<Span>>,
    pub(super) top: bool,
    /// Built with `ALLOW_UPDATE`.
    pub(super) updatable: bool,
    /// Host build flags (without `PERFORM_UPDATE`) used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE`.
    pub(super) build_flags: u32,
    /// Stable signature of the geometry/instance layout used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE`.
    pub(super) geom_sig: u64,
    /// A top level: the bottom levels alive when it was built (what its instances may name).
    pub(super) holds: Option<Arc<Holds>>,
    /// A bottom level's copy of its positions, a top level's instance
    /// array (none for a bottom level whose copy was refused, or with no triangles).
    pub(super) range: Option<OwnedRange>,
    /// A top level: the copies of the bottom levels alive when it was built.
    pub(super) ranges: Option<Arc<Vec<Arc<Range>>>>,
    /// Built with `ALLOW_COMPACTION` (a clone keeps the flag; a compacted structure is not
    /// compacted again).
    pub(super) compactable: bool,
    /// Where the card writes the compacted size of the full build it stands on (a [`PostBuild`]
    /// and its qword), kept through its updates: the size the title is given (only a full build
    /// asks) and sizes a compaction copy's destination from.
    pub(super) compacted: Option<(Arc<PostBuild>, u32)>,
    /// An updated structure: where the card writes its newest update's compacted size.
    pub(super) updated: Option<(Arc<PostBuild>, u32)>,
}

impl Structure {
    /// The qword of `slot` as the card wrote it; 0 until then (volatile: written behind the
    /// CPU's back).
    pub(super) fn qword(slot: &(Arc<PostBuild>, u32)) -> u64 {
        // SAFETY: the mapping of a buffer of at least `slot + 1` qwords, alive while `post` is;
        // the card writes it whole.
        unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) }
    }

    /// The size a compaction copy recorded now compacts it to, if the card has written it: not
    /// 0 and no more than the structure. The copy reads the structure as its newest update left
    /// it: that update's compacted size once the card has run the update, else its full
    /// build's. The title compacts two fills after the build and updates the structure every
    /// fill in between, so the copy is recorded before the card has run the last update; the
    /// build's size is written whenever the title has read it (its readback is that qword, put
    /// into title memory after the list that wrote it has run, [`size_copied`]). D3D12 keeps an
    /// update's bytes ("the memory requirement for the output acceleration structure is the
    /// same as in the input") and does not say an update keeps the compacted size; the title
    /// takes it to, sizing the copy's destination from the build's. An update's size, written,
    /// that is larger than that range refuses the copy, counted ([`placed`]); one the card
    /// writes after the copy's recording is not seen here, and the card's copy takes that size:
    /// whether updates change it at all is counted ([`Structure::resized`]).
    pub(super) fn compacted_size(&self) -> Option<u64> {
        let n = [&self.updated, &self.compacted]
            .into_iter()
            .flatten()
            .map(Self::qword)
            .find(|&n| n != 0)?;
        (n <= self.size).then_some(n)
    }

    /// Its newest update's compacted size, written, is not its full build's.
    pub(super) fn resized(&self) -> bool {
        let written = |slot: &Option<(Arc<PostBuild>, u32)>| {
            slot.as_ref().map(Self::qword).filter(|&n| n != 0)
        };
        matches!((written(&self.updated), written(&self.compacted)), (Some(update), Some(build)) if update != build)
    }
}

/// A layer buffer the host builds of one call write their compacted sizes into
/// (D3D12 post-build information), a qword a structure built with `ALLOW_COMPACTION`: mapped,
/// zero until the card has written it. Held by the structures whose sizes it has (read at a
/// compaction copy) and by the list that writes it.
pub(super) struct PostBuild {
    pub(super) resource: ID3D12Resource,
    pub(super) data: *mut u8,
}

// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping only read.
unsafe impl Send for PostBuild {}
// SAFETY: as above.
unsafe impl Sync for PostBuild {}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Structure {}

/// The host structures by name, in address order: a card address in a [`Block`] for one the
/// title allocates, a title address of streamed memory for a prebuilt one (the two never meet:
/// [`structure_buffer`]). A range of streamed memory taken back finds the prebuilt structures
/// named in it ([`released`]); a block released, the structures in it ([`freed`]).
pub(super) static MAP: std::sync::RwLock<Option<BTreeMap<u64, Structure>>> =
    std::sync::RwLock::new(None);

/// The last answer of each post-build slot of the title's staging buffer (its
/// address): the layer buffer holding the compacted size and where in its mapping. The title
/// numbers the slots from 0 in every build call, so at most its per-call limit of them exist.
pub(super) static SLOTS: Mutex<BTreeMap<u64, (Arc<PostBuild>, usize)>> =
    Mutex::new(BTreeMap::new());

/// The title copies `len` bytes from `from` to `to` on `l` (its `CopyBufferRegion`). True if
/// `from` is a post-build slot the host answered ([`give_sizes`]): the title's copy of a
/// compacted size into the entry's readback buffer, which its CPU reads through `Map`
/// (`tex_readback_first_qword_q`). The host's size is stored at `to` when this list has run, in
/// place of the copy (the slot's bytes in title memory are not the answer when the copy is
/// recorded).
pub(crate) fn size_copied(l: &HostList, to: usize, from: usize, len: u64) -> bool {
    if len != 8 {
        return false;
    }
    let Some((post, at)) = SLOTS.lock_or_poison().get(&(from as u64)).cloned() else {
        return false;
    };
    l.defer_write(to as *mut u8, crate::queue::Written::Mapped(at), 8);
    l.hold(Box::new(post));
    C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
    true
}

pub(super) fn map() -> std::sync::RwLockWriteGuard<'static, Option<BTreeMap<u64, Structure>>> {
    MAP.write_or_poison()
}

#[inline]
pub(super) fn map_read() -> std::sync::RwLockReadGuard<'static, Option<BTreeMap<u64, Structure>>> {
    MAP.read_or_poison()
}

/// Changes of what a top level's instance pass reads of the bottom levels in [`MAP`] (their
/// name, card address, buffer and copy), counted under the map's lock: [`live`] makes its
/// table again only after one.
pub(super) static BOTTOMS: AtomicU64 = AtomicU64::new(1);

/// What the instance pass reads of a bottom level, with the chunks of its span (what a top
/// level built over it holds of its memory); `None` for a top level.
#[allow(clippy::type_complexity)]
pub(super) fn bottom(s: &Structure) -> Option<(u64, usize, usize, Option<(u64, u32, u32)>)> {
    use windows::core::Interface;
    (!s.top).then(|| {
        (
            s.gpu,
            s.resource.as_raw() as usize,
            s.range
                .as_ref()
                .map_or(0, |r| Arc::as_ptr(r.arc()) as usize),
            s.span.as_ref().map(|p| p.chunks()),
        )
    })
}

/// Maps `s` at `at`.
pub(super) fn put(m: &mut BTreeMap<u64, Structure>, at: u64, s: Structure) {
    let new = bottom(&s);
    #[cfg(feature = "diagnostics")]
    with(&ENDED, |e| e.remove(&at));
    let old = m.insert(at, s);
    if new != old.as_ref().and_then(bottom) {
        BOTTOMS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Takes the structure mapped at `at` out.
pub(super) fn gone(m: &mut BTreeMap<u64, Structure>, at: u64) -> Option<Structure> {
    let old = m.remove(&at);
    if old.as_ref().is_some_and(|s| !s.top) {
        BOTTOMS.fetch_add(1, Ordering::Relaxed);
    }
    old
}

/// Appends bottom-level entries and their optional holds. The table and offsets have one
/// item per bottom level; the hold lists and ranges contain only present values.
pub(super) fn live_parts<'a, I, B, L, S, R>(
    items: I,
    count: usize,
) -> (Vec<u64>, Vec<u32>, Vec<B>, Vec<L>, Vec<S>, Vec<R>)
where
    I: IntoIterator<
        Item = (
            bool,
            u64,
            u64,
            u32,
            &'a B,
            Option<&'a L>,
            Option<&'a S>,
            Option<&'a R>,
        ),
    >,
    B: Clone + 'a,
    L: Clone + 'a,
    S: Clone + 'a,
    R: Clone + 'a,
{
    let mut table = Vec::with_capacity(count * 2);
    let mut offsets = Vec::with_capacity(count);
    let mut buffers = Vec::with_capacity(count);
    let mut leases = Vec::with_capacity(count);
    let mut spans = Vec::with_capacity(count);
    let mut ranges = Vec::with_capacity(count);
    for (top, address, gpu, offset, buffer, lease, span, range) in items {
        if top {
            continue;
        }
        table.extend_from_slice(&[address, gpu]);
        offsets.push(offset);
        buffers.push(buffer.clone());
        if let Some(lease) = lease {
            leases.push(lease.clone());
        }
        if let Some(span) = span {
            spans.push(span.clone());
        }
        if let Some(range) = range {
            ranges.push(range.clone());
        }
    }
    (table, offsets, buffers, leases, spans, ranges)
}

/// The bottom levels alive, as a top level's instance pass reads them: the table of (name,
/// card address) in the order of the names (the two equal for a structure the title
/// allocates; the pass puts a prebuilt one's card address in place of its title address),
/// beside each entry the pool offset of its copy, what a top level built from the table holds
/// ([`Holds`]), and the copies' ranges.
pub(super) struct Live {
    pub(super) table: Vec<u64>,
    pub(super) offsets: Vec<u32>,
    /// The cached GPU upload of `table`/`offsets` ([`upload_live`]), with
    /// the offsets' byte offset in it; none when no buffer could be made
    /// (the instance pass uploads per build, as before).
    pub(super) upload: Option<(Arc<LiveBuffer>, u64)>,
    pub(super) holds: Arc<Holds>,
    pub(super) ranges: Arc<Vec<Arc<Range>>>,
}

/// Reusable mapped GPU buffer (`GPU_UPLOAD` VRAM when supported, else upload heap) holding a
/// packed `(table, offsets)` snapshot for [`Live`]. Returned to [`LIVE_SPARES`] when the last
/// holder (`Live` and every command list that bound it) drops it.
pub(super) struct LiveBuffer {
    pub(super) resource: Option<ID3D12Resource>,
    pub(super) gpu: u64,
    pub(super) data: *mut u8,
    pub(super) cap: u64,
}
// SAFETY: D3D12 objects are free-threaded; `data` is written only while uniquely owned before
// sharing inside `Arc<LiveBuffer>`.
unsafe impl Send for LiveBuffer {}
// SAFETY: as above.
unsafe impl Sync for LiveBuffer {}

const LIVE_SPARES_MAX: usize = 8;
/// Idle [`LiveBuffer`]s (their resource is `Some`), reused by [`upload_live`].
static LIVE_SPARES: Mutex<Vec<LiveBuffer>> = Mutex::new(Vec::new());

impl Drop for LiveBuffer {
    fn drop(&mut self) {
        let Some(resource) = self.resource.take() else {
            return;
        };
        let excess = {
            let mut spares = LIVE_SPARES.lock_or_poison();
            if spares.len() < LIVE_SPARES_MAX {
                spares.push(LiveBuffer {
                    resource: Some(resource),
                    gpu: self.gpu,
                    data: self.data,
                    cap: self.cap,
                });
                None
            } else {
                Some(resource)
            }
        };
        drop(excess);
    }
}

/// Packed layout of `table` (`u64` pairs) followed by `offsets` (`u32`) in one GPU buffer:
/// returns `(offsets_byte_offset, total_bytes)`, both 256-byte aligned and at least 16 bytes
/// per section so empty tables still bind a valid GPU address.
pub(super) fn live_upload_layout(table_len: usize, offsets_len: usize) -> (u64, u64) {
    let table_bytes = (table_len as u64 * 8).max(16).next_multiple_of(256);
    let offsets_bytes = (offsets_len as u64 * 4).max(16);
    let total = (table_bytes + offsets_bytes).next_multiple_of(256);
    (table_bytes, total)
}

/// Uploads `table` and `offsets` once into a cached [`LiveBuffer`] (`GPU_UPLOAD` VRAM when
/// supported, else upload heap) so consecutive TLAS builds while [`BOTTOMS`] is unchanged reuse
/// the exact same GPU virtual addresses with zero per-build scratch copies.
pub(super) fn upload_live(table: &[u64], offsets: &[u32]) -> Option<(Arc<LiveBuffer>, u64)> {
    let (offsets_at, need) = live_upload_layout(table.len(), offsets.len());
    let max_cap = need.saturating_mul(4).max(256 << 10);
    let reused = {
        let mut spares = LIVE_SPARES.lock_or_poison();
        let idx = spares
            .iter()
            .enumerate()
            .filter(|(_, s)| s.cap >= need && s.cap <= max_cap)
            .min_by_key(|(_, s)| s.cap)
            .map(|(i, _)| i);
        idx.map(|i| spares.swap_remove(i))
    };
    let buffer = match reused {
        Some(s) => s,
        None => {
            let host = crate::host::host()?;
            let cap = need.next_power_of_two().max(64 << 10);
            let (resource, data) = host
                .card_mapped_buffer(crate::hostmem::Pool::RayTracing, cap)
                .or_else(|| host.upload_buffer(crate::hostmem::Pool::RayTracing, cap))?;
            crate::host::name(&resource, || {
                "host ray tracing: live bottom-level table".into()
            });
            // SAFETY: a live buffer we own.
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            LiveBuffer {
                resource: Some(resource),
                gpu,
                data,
                cap,
            }
        }
    };
    let data = buffer.data;
    // SAFETY: `data` maps `cap >= need` bytes of uniquely owned upload/GPU_UPLOAD memory.
    unsafe {
        if table.is_empty() {
            std::ptr::write_bytes(data, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), data, table.len() * 8);
        }
        let offsets_dst = data.add(offsets_at as usize);
        if offsets.is_empty() {
            std::ptr::write_bytes(offsets_dst, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(
                offsets.as_ptr().cast::<u8>(),
                offsets_dst,
                offsets.len() * 4,
            );
        }
    }
    Some((Arc::new(buffer), offsets_at))
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Live {}
// SAFETY: as above.
unsafe impl Sync for Live {}

/// [`Live`]s made, for the report.
pub(super) static TABLES: AtomicU64 = AtomicU64::new(0);

/// The last [`Live`] made and the count of [`BOTTOMS`] it was made at.
pub(super) static LIVE: Mutex<Option<(u64, Arc<Live>)>> = Mutex::new(None);

/// The bottom levels alive now ([`Live`]): the one made last while no bottom level changed
/// since, else made here (the map is locked for the reading of its entries only).
pub(super) fn live() -> Arc<Live> {
    let mut kept = LIVE.lock_or_poison();
    let (at, table, offsets, mut buffers, leases, spans, ranges) = {
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Relaxed);
        if let Some((made_at, live)) = kept.as_ref()
            && *made_at == at
        {
            return live.clone();
        }
        // Build the persistent arrays directly from the map. The old
        // intermediate tuple Vec cloned every resource and Arc, then
        // cloned the Arcs again into the arrays below.
        let count = m
            .as_ref()
            .map_or(0, |m| m.values().filter(|s| !s.top).count());
        let items = m
            .as_ref()
            .into_iter()
            .flat_map(|m| m.iter())
            .map(|(&address, s)| {
                (
                    s.top,
                    address,
                    s.gpu,
                    s.range.as_ref().map_or(NONE, |r| r.arc().at as u32),
                    &s.resource,
                    s.lease.as_ref(),
                    s.span.as_ref(),
                    s.range.as_ref().map(OwnedRange::arc),
                )
            });
        let (table, offsets, buffers, leases, spans, ranges) = live_parts(items, count);
        (at, table, offsets, buffers, leases, spans, ranges)
    };
    // (in the order of the title addresses: the map's)
    buffers.sort_unstable_by_key(|r| r.as_raw() as usize);
    buffers.dedup_by_key(|r| r.as_raw() as usize);
    let upload = upload_live(&table, &offsets);
    let live = Arc::new(Live {
        table,
        offsets,
        upload,
        ranges: Arc::new(ranges),
        holds: Arc::new(Holds {
            buffers,
            leases,
            spans,
        }),
    });
    TABLES.fetch_add(1, Ordering::Relaxed);
    let old = kept.replace((at, live.clone()));
    drop(kept);
    drop(old);
    live
}

/// What a top level holds of the bottom levels alive when it was built ([`Live`]): the buffers
/// they lie in, each once (the arena's [`Block`], the [`Slab`]s), the prebuilt ones'
/// ranges ([`Lease`]) and the spans of the others' bytes in a reserved block ([`Span`]), so
/// that no buffer a top level's instances may name is released, no slab range is another
/// structure's, and no chunk of a bottom level's memory is unmapped, while the top level stands
/// or a list that built or used it is not reset (a top-level build may read its bottom levels).
/// (A range of the arena is the title's to hand out again, by its own order.)
pub(super) struct Holds {
    #[allow(dead_code)]
    pub(super) buffers: Vec<ID3D12Resource>,
    #[allow(dead_code)]
    pub(super) leases: Vec<Arc<Lease>>,
    #[allow(dead_code)]
    pub(super) spans: Vec<Arc<Span>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Holds {}
// SAFETY: as above.
unsafe impl Sync for Holds {}

/// What a top level holds, held by a list as one thing.
pub(super) struct Held(#[allow(dead_code)] Arc<Holds>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Held {}

/// `list` keeps what a top level holds until it is reset: the set once, whatever its
/// length.
pub(super) fn keep_holds(list: &HostList, holds: &Arc<Holds>) {
    if list.first(Arc::as_ptr(holds) as usize) {
        list.hold(Box::new(Held(holds.clone())));
    }
}

/// `list` keeps the span of a structure's bytes (if it has one) until it is reset: once.
pub(super) fn keep_span(list: &HostList, span: &Option<Arc<Span>>) {
    if let Some(span) = span
        && list.first(Arc::as_ptr(span) as usize)
    {
        list.hold(Box::new(span.clone()));
    }
}

/// The record at `at` ends, as the title gives the memory there back (counted: a structure
/// was there, or none was).
pub(super) fn end_at(at: u64) {
    let gone = map().as_mut().and_then(|m| gone(m, at));
    C[if gone.is_some() {
        C_FREED
    } else {
        C_FREED_OTHER
    }]
    .fetch_add(1, Ordering::Relaxed);
    ended(at, gone);
}

/// The structure at `at`, taken out of the map, ends: the heap slots that show it stop, and the
/// diagnostics' records of it. Dropped here, with no lock of this module held: its buffer, and
/// its range of a [`Slab`], live on while a top level or a list holds them.
pub(super) fn ended(at: u64, gone: Option<Structure>) {
    // The heap slots that show it keep it until the title writes them again.
    if let Some(old) = heap_slots().as_mut().and_then(|s| s.built.remove(&at)) {
        crate::host::retire(old);
    }
    #[cfg(feature = "diagnostics")]
    {
        with(&MADE, |m| m.remove(&at));
        with(&TOPS, |m| m.remove(&at));
    }
    drop(gone);
}

/// The streaming allocator takes back `[at, at + len)` of its arena (`crate::pager`, a block or
/// a small page's slots, beside `crate::pieces::released`): the structures named in it end, as
/// [`freed`] ends one. On the console a prebuilt structure is bytes of its resource's memory
/// and goes with it; the title frees none. A structure the title
/// allocates is named by a card address, which never lies in streamed memory's range
/// ([`structure_buffer`]), so only prebuilt ones are found here (any other is counted).
///
/// Called under the title's pager lock and the allocator's, from a title thread: this module's
/// locks are taken one at a time here ([`MAP`], then [`HEAP_SLOTS`], the diagnostics' maps, and
/// [`SLABS`] and the positions' pool as the structures drop), and no lock of this module is held
/// where the pager's are taken.
pub(crate) fn released(at: usize, len: usize) {
    if made().is_none() || len == 0 {
        return;
    }
    let (from, to) = (at as u64, at as u64 + len as u64);
    let ended_here: Vec<(u64, Structure)> = {
        let mut m = map();
        let Some(m) = m.as_mut() else { return };
        let names: Vec<u64> = m.range(from..to).map(|(&a, _)| a).collect();
        names
            .into_iter()
            .filter_map(|a| gone(m, a).map(|s| (a, s)))
            .collect()
    };
    for (name, s) in ended_here {
        C[C_ENDED_WITH_MEMORY].fetch_add(1, Ordering::Relaxed);
        if s.lease.is_none() {
            C[C_ENDED_UNLEASED].fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        with(&ENDED, |e| e.insert(name, ()));
        ended(name, Some(s));
    }
}

/// The host GPU address of the top level a structure view names, for a translated query
/// (`draw.rs`): the host structure mapped at `title`, else our empty one; kept alive with
/// what it holds until `list` is reset. `None` before [`Ready`] is made, and for a top level
/// in the title's structure memory whose first build has not been recorded yet: the dispatch
/// is dropped. Counted for the program `hash` (as logs name it), whose structure view `view`
/// (its slot: `sites::view_slot` for a program of the table, the `k` a replacement's
/// declaration gives otherwise) this is.
///
/// Beside it, from the same look-up, the address of that top level's instance array
/// ([`SLOT_INSTANCES`]): for the empty top level, or one with no instances, the pool's start
/// (a top level with no instances has no hit, so it is not read).
pub(crate) fn structure(
    list: &HostList,
    title: Option<u64>,
    hash: &str,
    view: u32,
) -> Option<(u64, u64)> {
    #[cfg(feature = "diagnostics")]
    if let (Some(t), Some(k)) = (
        title,
        u64::from_str_radix(hash, 16)
            .ok()
            .and_then(luna_shader::emit::sites::program),
    ) {
        with(&BOUND_TOPS, |m| m.insert((k, view), t));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = view;
    let ready = made();
    let Some(ready) = ready else {
        count(hash, P_DROPPED);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "host ray tracing: a program translated with ray queries is dispatched before the host side is ready \
                 (no builder call yet, the builder not hooked, or the tier refused): its dispatches are dropped until it is"
            );
        });
        return None;
    };
    list.note_rt_read();
    let pool = ready.copies.gpu;
    if let Some(title) = title
        && let Some(s) = map_read()
            .as_ref()
            .and_then(|m| m.get(&title))
            .filter(|s| s.top)
    {
        list.keep(&s.resource);
        keep_span(list, &s.span);
        if let Some(holds) = &s.holds {
            keep_holds(list, holds);
        }
        if let Some(r) = &s.ranges {
            list.hold(Box::new(r.clone()));
        }
        let array = match &s.range {
            Some(r) => {
                list.hold(Box::new(r.arc().clone()));
                pool + r.arc().at
            }
            None => pool,
        };
        count(hash, P_BOUND_HOST);
        return Some((s.gpu, array));
    }
    // A top level in the title's structure memory whose first build has not
    // been recorded yet: the dispatch is dropped until it has been, not
    // bound to the empty one. With a warm driver cache the title's first
    // builds are recorded before the first dispatches that trace them, and
    // no such view is bound to the empty one. With a cold cache (the driver
    // making pipelines as they are first used) the builds are recorded
    // seconds later, and a program that traces the empty top level there
    // never ends: 3592426e3e9142d8 (Primary_GatherVBuffer_WithFar), the first
    // world frames after a driver cache rebuild, device removed
    // 0x887A0006. One frame's dispatches are dropped. A view of an address
    // outside that memory still gets the empty one.
    if let Some(t) = title.filter(|&t| t != 0 && in_structure_memory(t)) {
        count(hash, P_DROPPED);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                hash,
                title = format_args!("{t:#x}"),
                "host ray tracing: a program traces a top level the title has not built yet: its dispatches are \
                 dropped until the first build is recorded (not given the empty one)"
            );
        });
        return None;
    }
    list.keep(&ready.empty);
    count(hash, P_BOUND_EMPTY);
    Some((ready.empty_gpu, pool))
}

/// Whether `at` lies in a block of the title's structure memory ([`Block`],
/// named by its card address): a top level the title allocated, built or not.
fn in_structure_memory(at: u64) -> bool {
    let b = blocks();
    b.by_gpu
        .range(..=at)
        .next_back()
        .is_some_and(|(&gpu, block)| at < gpu + block.width)
}

#[cfg(test)]
mod structure_memory_tests {
    use super::in_structure_memory;

    #[test]
    fn empty_structure_memory_contains_no_address() {
        // No blocks are made in a test process that never built RT structures:
        // every address is outside the title's structure memory.
        assert!(!in_structure_memory(0));
        assert!(!in_structure_memory(0x0000_0001_0000_0000));
    }
}

// ---- the prebuilt structures' buffers ----
