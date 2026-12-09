use super::build::*;
use super::counters::*;
use super::passes::*;
use super::record::*;
use super::registry::*;
use super::shown::*;
use super::slabs::*;
use super::*;

/// The pool's size, `LARP_RT_POSITIONS_MB` (MiB, 1 to 4095: a pool offset is a dword),
/// default [`POOL_MB`]. The triangles alive are not known before a run counts them; the report
/// says the pool's most used.
pub(super) fn pool_bytes() -> u64 {
    let mb = luna_core::config::env_var_result("RT_POSITIONS_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(POOL_MB);
    mb << 20
}

/// [`pool_bytes`] by default. Not measured: the triangles alive (a copy is 36 bytes a
/// triangle). Host structures were 144.1 MB in one run and 229.4 MB in another.
pub(super) const POOL_MB: u64 = 512;

/// The pool's chunk where it is a reserved buffer ([`Sparse`]): its ranges are taken first fit
/// ([`Runs`]), so what is in use lies low, and a chunk of several tiles is mapped in one go.
pub(super) const POOL_CHUNK: u64 = 1 << 20;

/// A chunk of a block of the title's structure memory where it is a reserved buffer: one tile
/// (where the title's allocators put a structure in a block was not read).
pub(super) const BLOCK_CHUNK: u64 = 64 << 10;

/// The root UAV `u<SLOT_POOL> space1` of a replacement that declares positions: the pool
/// ([`Range`]), read only.
pub(crate) const SLOT_POOL: u8 = 254;
/// The root UAV `u<SLOT_INSTANCES + k> space1`: the instance array of the top level bound at
/// `t<SLOT_RTAS + k>` (in the pool, read only), beside the structure view `k`.
pub(crate) const SLOT_INSTANCES: u8 = luna_shader::emit::sites::SLOT_RTAS;

/// The structure view whose instance array root UAV `slot` is.
pub(crate) fn instances_view(slot: u8) -> Option<usize> {
    let k = slot.checked_sub(SLOT_INSTANCES)?;
    (k < luna_shader::emit::sites::RTAS_VIEWS).then_some(usize::from(k))
}

/// Whether root UAV `slot` is one of the positions' ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
pub(crate) fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

/// An instance array's dword for an instance whose bottom level has no copy.
pub(super) const NONE: u32 = u32::MAX;

/// What the host side needs, made once: the device's ray-tracing interface, our passes,
/// the empty top level and the counters' buffer.
pub(super) struct Ready {
    pub(super) device: ID3D12Device5,
    pub(super) decode: Pass,
    pub(super) positions: Pass,
    /// The empty top level (built and run before anything could bind it),
    /// and its cached GPU virtual address.
    pub(super) empty: ID3D12Resource,
    pub(super) empty_gpu: u64,
    /// The sites' counters (`luna_shader::emit::sites::RT_COUNTS` dwords), then the
    /// instance misses: written by shaders, read here, plus its cached GPU address.
    pub(super) counts: ID3D12Resource,
    pub(super) counts_gpu: u64,
    #[cfg(feature = "diagnostics")]
    pub(super) counts_data: usize,
    pub(super) copies: Copies,
}

/// The positions' pool and passes.
pub(super) struct Copies {
    /// The pool, held for the process's life (the passes and binds use `gpu`): a reserved
    /// buffer mapped where its ranges lie ([`Range`]), or one made whole.
    pub(super) _pool: ID3D12Resource,
    pub(super) gpu: u64,
    /// Our pass that writes a bottom level's copy ([`TRIANGLES`]).
    pub(super) triangles: Pass,
    /// Our pass that copies a range of the pool to another ([`COPY`]).
    pub(super) copy: Pass,
    /// [`INSTANCES`], which also writes the instance array.
    pub(super) instances: Pass,
}

// SAFETY: D3D12 objects are free-threaded; `counts_data` is a persistent mapping only read.
unsafe impl Send for Ready {}
// SAFETY: as above.
unsafe impl Sync for Ready {}

pub(super) static READY: OnceLock<Option<Ready>> = OnceLock::new();

/// [`Ready`], made at the first ask (from a builder hook, the prebuild's or the structure
/// memory's detour: no lock of the layer is held there, and making it runs a list of ours);
/// `None` without the builder's hooks or below ray-tracing tier 1.1.
pub(super) fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_none() {
                tracing::warn!(
                    "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the \
                     dispatches of the programs translated with host queries are dropped"
                );
            }
            r
        })
        .as_ref()
}

/// [`Ready`] if it is made, without making it.
pub(super) fn made() -> Option<&'static Ready> {
    READY.get().and_then(Option::as_ref)
}

pub(super) fn make_ready() -> Option<Ready> {
    let _zone = luna_tracy::zone!("ray tracing: set-up");
    let host = host()?;
    let tier = crate::host::raytracing_tier(&host.device).unwrap_or(0);
    TIER.store(tier as u64, Ordering::Relaxed);
    tracing::info!(tier = %crate::host::tier_text(tier), "host ray tracing: the device's ray-tracing tier");
    if tier < D3D12_RAYTRACING_TIER_1_1.0 {
        tracing::warn!(
            "host ray tracing: needs tier 1.1 (inline ray queries, the tier-1.1 vertex formats)"
        );
        return None;
    }
    let device = host.device.cast::<ID3D12Device5>().ok()?;
    let decode = pass(&host.device, "packed indices", DECODE, &DECODE_ROOT)?;
    let positions = pass(&host.device, "quantised positions", POSITIONS, &DECODE_ROOT)?;
    let size = pool_bytes();
    let Some(copies) = make_copies(&host.device, size) else {
        tracing::warn!(
            mb = size >> 20,
            "host ray tracing: the positions' pool or passes could not be made (its size: LARP_RT_POSITIONS_MB)"
        );
        return None;
    };
    tracing::info!(
        mb = size >> 20,
        "host ray tracing: on, the triangles' positions are copied into a pool"
    );
    let dwords = COUNTS_DWORDS;
    let (counts, data) =
        host.shared_buffer(crate::hostmem::Pool::RayTracing, u64::from(dwords) * 4)?;
    crate::host::name(&counts, || "host ray tracing counts".into());
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, dwords as usize * 4) };
    let empty = make_empty(host, &device)?;
    // SAFETY: live buffers owned by `Ready` for the process lifetime.
    let empty_gpu = unsafe { empty.GetGPUVirtualAddress() };
    let counts_gpu = unsafe { counts.GetGPUVirtualAddress() };
    Some(Ready {
        device,
        decode,
        positions,
        empty,
        empty_gpu,
        counts,
        counts_gpu,
        #[cfg(feature = "diagnostics")]
        counts_data: data as usize,
        copies,
    })
}

/// The pool (in unordered access for good: it is written on some lists and read on others,
/// on both queues, and no list knows at its recording what state another left it in; a buffer
/// is promoted to it from the common state at its first use in a list) and its passes. The
/// pool is a reserved buffer ([`Sparse`], chunks of [`POOL_CHUNK`]): a run uses what its
/// triangles need of it, and its offsets stay where they are. Where one cannot be made it is
/// made whole.
pub(super) fn make_copies(device: &ID3D12Device, size: u64) -> Option<Copies> {
    let triangles = pass(device, "triangle positions", TRIANGLES, &TRIANGLES_ROOT)?;
    let copy = pass(device, "copies of positions", COPY, &COPY_ROOT)?;
    let instances = pass(
        device,
        "instances with their copies",
        INSTANCES,
        &INSTANCES_ROOT,
    )?;
    const WHAT: &str = "ray tracing positions' pool";
    let sparse = Sparse::new(
        size,
        POOL_CHUNK,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        Class::Positions,
    );
    let pool = match &sparse {
        Some(s) => {
            crate::host::note_buffer(WHAT, s.resource(), size);
            s.resource().clone()
        }
        None => {
            crate::sparse::whole(Class::Positions);
            buffer(size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WHAT)?
        }
    };
    crate::host::name(&pool, || "host ray tracing: the positions' pool".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { pool.GetGPUVirtualAddress() };
    *ranges() = Some(Pool::new(size, sparse));
    Some(Copies {
        _pool: pool,
        gpu,
        triangles,
        copy,
        instances,
    })
}

/// The first dwords of the counts buffer: the sites' counters, the instance misses, then the
/// samples of the committed hits (`luna_shader::emit::sites::SAMPLES_AT`).
pub(super) const COUNT_DWORDS: u32 =
    luna_shader::emit::sites::SAMPLES_AT + luna_shader::emit::sites::SAMPLES;

/// The counts buffer has [`POSITION_COUNTS`] dwords from here: what a
/// replacement that reads positions counts (`shaders/replace/README.md`, "Ray tracing"): per
/// block b (0 to 3) at 3b lanes at the block's position test, lanes with positions, normals of
/// length 0; at 12 lanes at the facing test, lanes passing it. The replacement writes them at
/// byte 4 x this (34000), which its sources state (`RT_COUNTS_AT`); the dwords between
/// [`COUNT_DWORDS`] and it are unused.
pub(crate) const POSITION_COUNTS_AT: u32 = 34000 / 4;
pub(super) const POSITION_COUNTS: u32 = 16;
pub(super) const _: () = assert!(COUNT_DWORDS <= POSITION_COUNTS_AT);

/// Dwords of the counts buffer.
pub(super) const COUNTS_DWORDS: u32 = POSITION_COUNTS_AT + POSITION_COUNTS;

// ---- the pool ----

/// A range of the pool: a bottom level's copy of its triangles' positions, or a top level's
/// instance array. Its bytes go back to the pool when the last holder lets it go: the host
/// structure it belongs to, the top levels built while it was alive, and each list that wrote
/// or bound it (until that list is reset), as for a structure's buffer. Those are every list
/// that names its bytes (a pass that writes it, a copy from or into it, a bind of the top level
/// whose array it is or whose instances' copies it holds), so the range holds the span of its
/// bytes in a reserved pool ([`Span`]): they are mapped while it lives. A pass writes a copy or
/// an array before anything reads it, so a chunk mapped anew holds nothing that is read.
///
/// A copy: dword 0 the geometries G, dwords 1 to G the first triangle of each geometry, dword
/// G + 1 the triangles; from byte 4 (G + 2) 36 bytes a triangle, its three vertices' float3 in
/// the order of its indices, after the geometry's Transform3x4 (the bottom level's space). An
/// array: one dword an instance, in the top level's instance order: the pool offset of the
/// copy of the bottom level the instance names, or [`NONE`].
pub(crate) struct Range {
    pub(super) at: u64,
    pub(super) len: u64,
    /// A copy's triangles; 0 for an array.
    pub(super) triangles: u64,
    pub(super) array: bool,
    /// Its bytes' memory in a reserved pool ([`allocate`]); `None` in a whole one.
    pub(super) span: Option<Span>,
    /// Number of live [`Structure`] owners currently referencing this range via [`OwnedRange`].
    /// Independent of `LIVE.ranges`, TLAS `Structure::ranges`, and in-flight `HostList` holds so
    /// CoW in-place reuse checks exclusive BLAS ownership accurately.
    pub(super) blas_owners: std::sync::atomic::AtomicU32,
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            p.give(self);
        }
    }
}

/// Exclusive/shared BLAS ownership handle for a pool [`Range`] held only by [`Structure::range`].
pub(super) struct OwnedRange(Arc<Range>);

impl OwnedRange {
    #[inline]
    pub(super) fn new_exclusive(r: Arc<Range>) -> Self {
        r.blas_owners.fetch_add(1, Ordering::AcqRel);
        Self(r)
    }

    #[inline]
    pub(super) fn share(&self) -> Self {
        self.0.blas_owners.fetch_add(1, Ordering::AcqRel);
        Self(self.0.clone())
    }

    #[inline]
    pub(super) fn is_exclusive(&self) -> bool {
        self.0.blas_owners.load(Ordering::Acquire) == 1
    }

    #[inline]
    pub(super) fn arc(&self) -> &Arc<Range> {
        &self.0
    }
}

impl Drop for OwnedRange {
    fn drop(&mut self) {
        self.0.blas_owners.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Free runs of a range of bytes, taken first fit: offset to length, none touching another. The
/// positions' pool ([`Pool`]) and each buffer of the prebuilt structures ([`Slab`]) are one.
pub(super) struct Runs(BTreeMap<u64, u64>);

impl Runs {
    /// `len` bytes, all free.
    pub(super) fn new(len: u64) -> Runs {
        Runs(BTreeMap::from([(0, len)]))
    }

    /// The first free run of `len` bytes.
    pub(super) fn take(&mut self, len: u64) -> Option<u64> {
        let (&at, &free) = self.0.iter().find(|e| *e.1 >= len)?;
        self.0.remove(&at);
        if free > len {
            self.0.insert(at + len, free - len);
        }
        Some(at)
    }

    /// `len` bytes at `at` free again, joined with the free runs beside them.
    pub(super) fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.0.range(..at).next_back()
            && before + l == at
        {
            self.0.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.0.remove(&(at + len)) {
            n += l;
        }
        self.0.insert(from, n);
    }
}

/// The pool's ranges: free ones by offset, and what is in use (for the report).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) struct Pool {
    pub(super) size: u64,
    /// The pool's buffer where it is reserved.
    pub(super) sparse: Option<Arc<Sparse>>,
    pub(super) free: Runs,
    pub(super) used: u64,
    pub(super) most: u64,
    pub(super) copies: u64,
    pub(super) copy_bytes: u64,
    pub(super) triangles: u64,
    pub(super) arrays: u64,
    pub(super) array_bytes: u64,
}

impl Pool {
    pub(super) fn new(size: u64, sparse: Option<Arc<Sparse>>) -> Pool {
        Pool {
            size,
            sparse,
            free: Runs::new(size),
            used: 0,
            most: 0,
            copies: 0,
            copy_bytes: 0,
            triangles: 0,
            arrays: 0,
            array_bytes: 0,
        }
    }

    /// The first free range of `len` bytes (a multiple of 16).
    pub(super) fn take(&mut self, len: u64, triangles: u64, array: bool) -> Option<Range> {
        let at = self.free.take(len)?;
        self.used += len;
        self.most = self.most.max(self.used);
        if array {
            self.arrays += 1;
            self.array_bytes += len;
        } else {
            self.copies += 1;
            self.copy_bytes += len;
            self.triangles += triangles;
        }
        Some(Range {
            at,
            len,
            triangles,
            array,
            span: None,
            blas_owners: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// `r`'s bytes free again, joined with the free ranges beside them.
    pub(super) fn give(&mut self, r: &Range) {
        self.free.give(r.at, r.len);
        self.used -= r.len;
        if r.array {
            self.arrays -= 1;
            self.array_bytes -= r.len;
        } else {
            self.copies -= 1;
            self.copy_bytes -= r.len;
            self.triangles -= r.triangles;
        }
    }
}

pub(super) static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The pool's ranges (taken inside [`map`]'s lock where both are held, never the reverse; the
/// reserved pool's lock, `crate::sparse`, is taken after this one, never before).
pub(super) fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock_or_poison()
}

/// A range of `len` bytes (on 16), or `None` when the pool has no room. In a reserved pool the
/// range takes the span of its bytes now (memory for its chunks that have none): where no heap
/// memory can be had it is refused as with no room.
pub(super) fn allocate(len: u64, triangles: u64, array: bool) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let (taken, sparse) = {
        let mut p = ranges();
        let p = p.as_mut()?;
        (p.take(len, triangles, array), p.sparse.clone())
    };
    // (a range refused here drops, outside the pool's lock, and gives its bytes back)
    let r = taken.and_then(|mut r| {
        if let Some(s) = &sparse {
            r.span = Some(s.span(r.at, r.len)?);
        }
        Some(Arc::new(r))
    });
    if r.is_none() {
        POS[if array { X_ARRAYS_REFUSED } else { X_REFUSED }].fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// The triangles of a geometry as the host builds it (D3D12's primitive indices run below it).
pub(super) fn triangles_of(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: triangle descriptions (`geometry` makes only those).
    let t = unsafe { d.Anonymous.Triangles };
    if t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0 {
        0
    } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

/// The bytes of a copy of `geometries`, with their triangles.
pub(super) fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let triangles: u64 = geometries.iter().map(|g| u64::from(triangles_of(g))).sum();
    (
        4 * (geometries.len() as u64 + 2) + 36 * triangles,
        triangles,
    )
}
