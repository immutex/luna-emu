//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged; the title uses only XMA contexts.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::{LockOrPoison as _, RwLockOrPoison as _};
use std::alloc::Layout;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

/// Measures how long `Sleep(1)` takes in diagnostics builds (1 ms vs 15.6 ms).
#[cfg(feature = "diagnostics")]
pub fn timing_probe() {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp timing probe".into())
        .spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let at = Instant::now();
                // SAFETY: plain wait.
                unsafe { windows_sys::Win32::System::Threading::Sleep(1) };
                let ms = at.elapsed().as_secs_f32() * 1000.0;
                tracing::trace!(ms, "Sleep(1): took");
            }
        });
}

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock_or_poison()
}

/// `LARP_AUDIO_ASYNC` (default on): audio work on our own threads,
/// off the title's. One switch for the decoder, the converter and
/// the DSP; off in tests (they switch per connection/stream).
pub(crate) fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !cfg!(test) && luna_core::switch::on_unless_zero("AUDIO_ASYNC"))
}

/// This thread's own priority, raised: our audio threads run above
/// the title's helpers so a burst does not starve them.
pub(crate) fn raise_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: this thread's own pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
}

/// `count` worker threads named `{prefix}-{i}`, each raising its
/// priority and running `run` for every job sent to it. The senders
/// are in thread order; a caller picks one per stream so a stream's
/// jobs keep their order on one thread.
pub(crate) fn spawn_workers<T: Send + 'static>(
    count: usize,
    prefix: &str,
    run: Arc<dyn Fn(T) + Send + Sync>,
) -> Vec<std::sync::mpsc::Sender<T>> {
    (0..count)
        .map(|i| {
            let (tx, rx) = std::sync::mpsc::channel::<T>();
            let run = Arc::clone(&run);
            std::thread::Builder::new()
                .name(format!("{prefix}-{i}"))
                .spawn(move || {
                    raise_priority();
                    while let Ok(job) = rx.recv() {
                        run(job);
                    }
                })
                .expect("audio worker thread");
            tx
        })
        .collect()
}

/// Sends `job` to the worker shard for `key` when `asynchronous` is true and a
/// pool is available, falling back to running `run(job)` inline otherwise.
pub(crate) fn dispatch_worker<T: 'static>(
    asynchronous: bool,
    key: usize,
    workers: impl FnOnce() -> &'static [std::sync::mpsc::Sender<T>],
    run: impl FnOnce(T),
    job: T,
) {
    if asynchronous {
        let workers = workers();
        if workers.is_empty() {
            // No pool: run here, in this stream's order, as a send would.
            run(job);
        } else if let Err(back) = workers[key % workers.len()].send(job) {
            run(back.0);
        }
    } else {
        run(job);
    }
}

/// Waits until nothing is in flight, at most 5 s; false (warned)
/// when the wait ran out, so the caller keeps its memory/stream.
pub(crate) fn wait_in_flight(in_flight: &AtomicU32, what: &str) -> bool {
    let started = Instant::now();
    while in_flight.load(Ordering::Acquire) != 0 {
        if started.elapsed() > std::time::Duration::from_secs(5) {
            tracing::warn!(what, "audio work still running after 5 s; kept in place");
            return false;
        }
        std::thread::yield_now();
    }
    true
}

// The APU heap.

/// Reference-counted ownership of a heap-allocated APU buffer so concurrent
/// `ApuFree` calls cannot deallocate backing memory while a worker or submit
/// handler is still accessing a slice inside it.
struct Backing {
    ptr: *mut u8,
    layout: Layout,
    /// Held in the process's working set (`LARP_AUDIO_LOCK`).
    locked: bool,
}

// SAFETY: `Backing` exclusively owns the `alloc_zeroed` allocation until the
// last `Arc<Backing>` drops, and APU buffers are shared across audio threads.
unsafe impl Send for Backing {}
// SAFETY: as above.
unsafe impl Sync for Backing {}

impl Drop for Backing {
    fn drop(&mut self) {
        if self.locked {
            unlock_audio_pages(self.ptr, self.layout.size());
        }
        // SAFETY: allocated by `heap_alloc` with `self.layout`.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

struct Block {
    size: usize,
    apu: u32,
    backing: Arc<Backing>,
    /// From the non-cached heap (`APU_ALLOC_NONCACHED`).
    non_cached: bool,
}

#[derive(Default)]
struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
    /// The cached and non-cached sizes `ApuCreateHeap` was given (0 for a
    /// heap made by the first allocation).
    sizes: [u32; 2],
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
    sizes: [0; 2],
});

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges, reserved without allocating: the
    /// range is taken out of `free` (remainders kept), but `created`
    /// is set only on a fit, so a failed reserve leaves a bare heap
    /// bare. Roll back with [`Heap::rollback`] (via `give_back`) when
    /// the host allocation then fails; insert the block with
    /// [`Heap::commit`] when it succeeds.
    fn reserve(&mut self, size: u32, align: u32) -> Option<u32> {
        let fits = |start: u32, end: u32| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        };
        // A heap nobody created yet has the one virtual range from
        // `APU_BASE`; seeding it only on a fit keeps a failed reserve
        // from creating the heap.
        let (start, end, apu) = if self.free.is_empty() && !self.created {
            fits(APU_BASE, u32::MAX)?
        } else {
            self.free.iter().find_map(|(&s, &e)| fits(s, e))?
        };
        self.created = true;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    /// Gives a reserved range back, merging with its neighbours.
    fn rollback(&mut self, apu: u32, size: u32) {
        let end = apu.saturating_add(size);
        self.give_back(apu, end);
    }

    /// Inserts a successfully allocated block at its reserved address.
    fn commit(&mut self, block: Block) {
        let host = block.backing.ptr as usize;
        self.by_apu.insert(block.apu, host);
        self.blocks.insert(host, block);
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Why the APU heap could not give a block.
#[derive(Debug)]
enum HeapRefusal {
    /// No free device-address range fits the request.
    NoDeviceRange { size: usize, align: usize },
    /// The host allocator returned null for the block.
    HostAllocator { len_bytes: usize },
}

impl HeapRefusal {
    /// Reports the refusal. Called with no lock held: a host refusal is
    /// written to `crashes.log`, so its cause is on record if the title fails
    /// after it.
    fn report(&self) {
        match *self {
            Self::NoDeviceRange { size, align } => tracing::warn!(
                size,
                align,
                "no free APU device-address range fits the request"
            ),
            Self::HostAllocator { len_bytes } => {
                tracing::warn!(len_bytes, "host allocator refused APU heap allocation")
            }
        }
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize, non_cached: bool) -> Result<(*mut u8, u32), HeapRefusal> {
    // Drive-by: the device alignment is `layout.align()` (the >= 16
    // floor applied here), not the raw `align` argument.
    let Some(layout) = Layout::from_size_align(size.max(1), align.max(16)).ok() else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    let apu = {
        let mut heap = HEAP.lock_or_poison();
        u32::try_from(layout.size())
            .ok()
            .and_then(|len| heap.reserve(len, u32::try_from(layout.align()).ok()?))
    };
    let Some(apu) = apu else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    // Unlocked from here: `alloc_zeroed` and `lock_audio_pages` can
    // be slow, and the reservation alone keeps the range ours.
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        HEAP.lock_or_poison().rollback(apu, layout.size() as u32);
        return Err(HeapRefusal::HostAllocator {
            len_bytes: layout.size(),
        });
    }
    let locked = lock_audio_pages(ptr, layout.size());
    let mut heap = HEAP.lock_or_poison();
    heap.commit(Block {
        size,
        apu,
        backing: Arc::new(Backing {
            ptr,
            layout,
            locked,
        }),
        non_cached,
    });
    // The big ones are named in the log: they are the title's audio memory
    // given out of our allocator, which the memory line counts as ours.
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Ok((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let block = {
        let mut heap = HEAP.lock_or_poison();
        let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
            return;
        };
        heap.by_apu.remove(&block.apu);
        heap.give_back(block.apu, block.apu + block.backing.layout.size() as u32);
        block
    };
    // Dropped outside `HEAP`; deallocation runs only once all retained
    // `HeapSlice` accesses finish.
    drop(block);
}

/// Whether APU heap blocks stay in the process's working set
/// (`LARP_AUDIO_LOCK=1`: yes). The title's XMA input and rings live on this
/// heap; when a long session has paged most of larp's committed memory out,
/// a burst of new voices (a camera move) waits on those pages and the mixer
/// misses its deadline, which is heard as crackle. Locking the heap keeps
/// those pages resident. Off until asked; at most 1 GiB is locked.
/// The `LARP_AUDIO_LOCK` switch's name, so its test names what it reads.
const AUDIO_LOCK_ENV: &str = "AUDIO_LOCK";

fn audio_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| luna_core::switch::on(AUDIO_LOCK_ENV))
}

/// Locked APU heap bytes so far (`LARP_AUDIO_LOCK`).
static AUDIO_LOCKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const AUDIO_LOCK_CAP: usize = 1 << 30;

/// Holds a newly allocated APU heap block in the working set; false if the
/// switch is off, the cap is full, or Windows refused.
fn lock_audio_pages(ptr: *mut u8, size: usize) -> bool {
    if !audio_lock() || size == 0 {
        return false;
    }
    let held = AUDIO_LOCKED.load(std::sync::atomic::Ordering::Relaxed);
    if held.saturating_add(size) > AUDIO_LOCK_CAP {
        tracing::warn!(size, held, "audio heap block not locked: 1 GiB cap");
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualLock;
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetProcessWorkingSetSize, SetProcessWorkingSetSize,
        };
        // Grow the working-set quota so VirtualLock can keep these pages.
        let process = unsafe { GetCurrentProcess() };
        let (mut min, mut max) = (0usize, 0usize);
        // SAFETY: this process, and two outputs for its working-set quota.
        let got = unsafe { GetProcessWorkingSetSize(process, &mut min, &mut max) } != 0;
        if got {
            let need = size.saturating_mul(2).max(64 << 20);
            let min = min.saturating_add(need);
            let max = max.max(min).saturating_add(need);
            // SAFETY: this process; the sizes are the current quota plus the block.
            unsafe { SetProcessWorkingSetSize(process, min, max) };
        }
        // SAFETY: a heap block we just allocated, of `size` bytes.
        let ok = unsafe { VirtualLock(ptr.cast(), size) } != 0;
        if ok {
            AUDIO_LOCKED.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
            if size >= 1 << 20 {
                tracing::info!(
                    mb = size >> 20,
                    "audio heap kept in the working set (LARP_AUDIO_LOCK)"
                );
            }
        } else {
            tracing::warn!(size, "VirtualLock of an audio heap block was refused");
        }
        ok
    }
    #[cfg(not(windows))]
    {
        let _ = ptr;
        false
    }
}

fn unlock_audio_pages(ptr: *mut u8, size: usize) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        // SAFETY: a block `lock_audio_pages` held with VirtualLock.
        unsafe { VirtualUnlock(ptr.cast(), size) };
        AUDIO_LOCKED.fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(windows))]
    {
        let _ = (ptr, size);
    }
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = HEAP.lock_or_poison();
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.sizes = [cached, non_cached];
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = HEAP.lock_or_poison();
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The block at or before `apu` (by device address), with its host
/// address and the offset of `apu` in the block.
fn block_before(heap: &Heap, apu: u32) -> Option<(usize, usize, &Block)> {
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    Some((host, (apu - start) as usize, block))
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = HEAP.lock_or_poison();
    let (host, offset, block) = block_before(&heap, apu)?;
    (offset < block.size.max(1)).then(|| (host + offset) as *mut u8)
}

fn heap_range_fits(size: usize, offset: usize, len: usize) -> bool {
    offset.checked_add(len).is_some_and(|end| end <= size)
}

/// A retained sub-slice of a live APU heap allocation. Holding this keeps the
/// backing host memory allocated even if `ApuFree` runs concurrently.
struct HeapSlice {
    _backing: Arc<Backing>,
    ptr: *mut u8,
    len: usize,
}

impl HeapSlice {
    /// Borrows the retained range for reading, tied to `&self` so callers can
    /// never outlive `self._backing`.
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self._backing` keeps `[self.ptr, self.ptr + self.len)` live
        // and within the allocation (`heap_range_fits`).
        unsafe { std::slice::from_raw_parts(self.ptr.cast_const(), self.len) }
    }

    fn copy_into(&self, dst: &mut [u8]) {
        assert_eq!(self.len, dst.len());
        // SAFETY: `self._backing` keeps `self.ptr` live for `self.len` bytes and
        // `dst` is a distinct caller buffer.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.cast_const(), dst.as_mut_ptr(), self.len) };
    }

    fn write_at(&self, offset: usize, src: &[u8]) {
        assert!(heap_range_fits(self.len, offset, src.len()));
        // SAFETY: `self._backing` keeps `self.ptr` live and `offset + src.len() <= self.len`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len()) };
    }
}

/// `len` bytes of title memory at a device address, if one heap block holds
/// them all, keeping the backing allocation alive until the returned handle drops.
fn heap_slice(apu: u32, len: usize) -> Option<HeapSlice> {
    let heap = HEAP.lock_or_poison();
    let (_host, offset, block) = block_before(&heap, apu)?;
    heap_range_fits(block.size, offset, len).then(|| HeapSlice {
        _backing: Arc::clone(&block.backing),
        // SAFETY: `heap_range_fits` guarantees `offset <= block.size <= layout.size()`.
        ptr: unsafe { block.backing.ptr.add(offset) },
        len,
    })
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    const NON_CACHED: u32 = 2;
    let (ptr, address) = match heap_alloc(size as usize, align as usize, flags & NON_CACHED != 0) {
        Ok(block) => block,
        Err(refusal) => {
            refusal.report();
            return E_OUTOFMEMORY;
        }
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

/// `ApuHeapState`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApuHeapState {
    pub bytes_free: u32,
    pub bytes_allocated: u32,
    pub bytes_lost: u32,
    pub largest_free_block: u32,
    pub allocations: u32,
}

/// `ApuHeapGetState(state out, APU_ALLOC_CACHED or _NONCACHED)`: what the
/// title allocated from that heap; free is what is left of the size it
/// created the heap with (nothing for a heap made by the first
/// allocation), lost what blocks were rounded up by.
// shortcut: blocks are separate host allocations, so the free space is one
// block, as large as all of it.
pub extern "system" fn ApuHeapGetState(state: *mut ApuHeapState, flags: u32) -> HRESULT {
    const NOT_ALLOCATED: HRESULT = 0x8ACA_0002_u32 as i32;
    let non_cached = match flags {
        1 => false,
        2 => true,
        _ => return E_INVALIDARG,
    };
    if state.is_null() {
        return E_INVALIDARG;
    }
    let heap = HEAP.lock_or_poison();
    if !heap.created {
        return NOT_ALLOCATED;
    }
    let mut s = ApuHeapState::default();
    let mut used = 0u64;
    for block in heap.blocks.values().filter(|b| b.non_cached == non_cached) {
        s.allocations += 1;
        s.bytes_allocated = s.bytes_allocated.saturating_add(block.size as u32);
        s.bytes_lost = s
            .bytes_lost
            .saturating_add((block.backing.layout.size() - block.size) as u32);
        used += block.backing.layout.size() as u64;
    }
    s.bytes_free = u64::from(heap.sizes[usize::from(non_cached)]).saturating_sub(used) as u32;
    s.largest_free_block = s.bytes_free;
    // SAFETY: checked non-null.
    unsafe { state.write(s) };
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context: rate conversion, DMA and XMA as fmod clears them;
/// the others (not seen yet) get a generous upper bound.
const CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = CONTEXTS.lock_or_poison();
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    // Reserve the XMA slots before any allocation: a count the host
    // cannot hold fails here, before heap blocks are taken (and the
    // slots are also before the loop, ready to publish after it).
    let mut slots: Vec<Slot> = Vec::new();
    if slots.try_reserve_exact(counts[4] as usize).is_err() {
        return E_OUTOFMEMORY;
    }
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let (ptr, apu) = match heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256, false) {
            Ok(block) => block,
            Err(refusal) => {
                arrays.iter().for_each(|&p| heap_free(p.cast()));
                drop(allocated);
                refusal.report();
                return E_OUTOFMEMORY;
            }
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    slots.resize_with(counts[4] as usize, Slot::default);
    let mut xma = XMA.write_or_poison();
    xma.array = arrays[4] as usize;
    xma.slots = slots;
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match CONTEXTS.lock_or_poison().take() {
        Some(arrays) => {
            *XMA.write_or_poison() = Xma::EMPTY;
            CARRIES.lock_or_poison().kept.clear();
            SEEN_FLOWGRAPHS.lock_or_poison().clear();
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// The overlap buffer (word 8) is how one voice's consecutive contexts go
// on from each other: the title copies it from one to the next. A context
// with one keeps what its decoder carries when its input runs out, instead
// of flushing it into the output; a context enabled with one written so
// goes on from it, so the seam is not decoded from a cold state.
//
// The title sizes the buffer for the hardware's own state, which need not
// hold our decoder's carry (half a frame per channel, 2 KiB stereo):
// writing it all could run past the buffer into the title's memory, or not
// fit the buffer's heap block and be lost. So the carry itself stays with
// us, and the buffer holds only a small marker naming it
// (`CARRY_MARK_BYTES`): whether the title passes the buffer's address on or
// copies its bytes, the marker reaches the next context.
//
// shortcut: a voice that ends on a context with an overlap buffer loses
// its last half frame (5 ms at 48 kHz), which the next context would have
// added to.

use luna_formats::xma;

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;

/// The marker in an overlap buffer: a tag, the channel count, three bytes
/// unused, then the key of the carry we keep for it.
const CARRY_TAG: [u8; 4] = *b"VXO2";
const CARRY_MARK_BYTES: usize = 16;
/// Carries kept at most; past this the oldest go (a voice that never went
/// on from its buffer).
const CARRIES_KEPT: usize = 1024;

/// The carries named by overlap-buffer markers, by key; keys only grow, so
/// the first is the oldest.
struct Carries {
    next: u64,
    kept: BTreeMap<u64, xma::Carry>,
}

static CARRIES: Mutex<Carries> = Mutex::new(Carries {
    next: 1,
    kept: BTreeMap::new(),
});

/// The key a marker names, if `bytes` hold one for `channels`.
fn carry_mark(bytes: &[u8], channels: usize) -> Option<u64> {
    (bytes[..4] == CARRY_TAG && usize::from(bytes[4]) == channels)
        .then(|| u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
}

/// Keeps what `decoder` carries for the context's overlap buffer: whether
/// it was kept (there is a buffer, in the heap, with room for the marker).
fn save_carry(context: ContextWords, decoder: &xma::Decoder) -> bool {
    let address = context.get(8);
    let channels = decoder.channels();
    if address == 0 {
        return false;
    }
    let Some(out) = heap_slice(address, CARRY_MARK_BYTES) else {
        return false;
    };
    let mut buf = [0u8; CARRY_MARK_BYTES];
    out.copy_into(&mut buf);
    let mut carries = CARRIES.lock_or_poison();
    // A marker already there names a carry nobody went on from: replaced.
    if let Some(old) = carry_mark(&buf, channels) {
        carries.kept.remove(&old);
    }
    let key = carries.next;
    carries.next += 1;
    carries.kept.insert(key, decoder.carry());
    while carries.kept.len() > CARRIES_KEPT {
        carries.kept.pop_first();
    }
    buf[..4].copy_from_slice(&CARRY_TAG);
    buf[4] = channels as u8;
    buf[5..8].fill(0);
    buf[8..16].copy_from_slice(&key.to_le_bytes());
    out.write_at(0, &buf);
    true
}

/// A decoder that goes on from the carry the context's overlap buffer
/// names, if a context of the same channels kept one there; the marker is
/// cleared and the carry dropped, so a buffer is gone on from once.
fn resume_carry(context: ContextWords, channels: usize, rate: u32) -> Option<xma::Decoder> {
    let address = context.get(8);
    if address == 0 {
        return None;
    }
    let bytes = heap_slice(address, CARRY_MARK_BYTES)?;
    let mut buf = [0u8; CARRY_MARK_BYTES];
    bytes.copy_into(&mut buf);
    let key = carry_mark(&buf, channels)?;
    bytes.write_at(0, &[0u8; 4]);
    let carry = CARRIES.lock_or_poison().kept.remove(&key)?;
    let mut decoder = xma::Decoder::new(channels, rate);
    decoder.resume(&carry).then_some(decoder)
}

struct Voice {
    decoder: Option<xma::Decoder>,
    pcm: VecDeque<i16>,
    /// Persistent scratch buffers reused across decoded frames and flushes.
    scratch: Vec<i16>,
    frame_buf: Vec<u8>,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    trace: Trace,
}

const SLOT_INACTIVE: u8 = 0;
const SLOT_ACTIVE: u8 = 1;
const SLOT_DRAINED: u8 = 2;

/// What a voice did, for the debug log when it is disabled.
struct Trace {
    since: Instant,
    /// Samples per channel written to the ring.
    produced: usize,
    frames: u32,
    bad_frames: u32,
    /// The loudest sample written.
    peak: i16,
    /// Milliseconds after enabling when the input ran out.
    ended_ms: Option<u128>,
}

/// Counts read commands independently of the decoder's state.
#[derive(Clone, Copy, Default)]
struct Taken {
    blocks: usize,
    takes: u32,
    partial_takes: u32,
}

/// The mixer's read command must not wait for decoding: it only takes
/// `ring`, held only for live context snapshots and masked word updates.
/// All Rust accesses to shared context words use it; volatile alone does
/// not synchronize a read with the mixer's writes. Decoding uses a local
/// snapshot. A decoder pass takes `voice` for one block before moving to
/// the next context, so an empty voice gets a turn before another is filled.
/// When both locks are needed, take `voice` before `ring`.
/// Scheduling ported from the 67a25de source snapshot; decoder semantics,
/// overlap carry, input refill and ring-boundary fixes remain ours.
#[derive(Default)]
struct Slot {
    voice: Mutex<Option<Voice>>,
    ring: Mutex<Taken>,
    /// Lock-free state (`SLOT_INACTIVE` / `SLOT_ACTIVE` / `SLOT_DRAINED`) so
    /// `pump` and `voice_log` skip idle slots without locking `voice`.
    state: AtomicU8,
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// One entry per context, with separate decoding and ring locks.
    slots: Vec<Slot>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        slots: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read_or_poison()
}

/// A context's words, however they are held: live in the title's
/// memory ([`Context`]), a private snapshot ([`ContextWords`]), or a
/// decoder's snapshot merged back field by field ([`DecoderContext`]).
/// `field` has the one default reading of `get`; each holder says
/// what `set_field` means.
trait WordAccess {
    fn get(&self, word: usize) -> u32;

    fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn channels(&self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }

    fn rate(&self) -> u32 {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        RATES[self.field(1, 27, 2) as usize]
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32);
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl WordAccess for Context {
    fn get(&self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }
}

impl Context {
    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    /// The caller holds this slot's ring lock. Copying all words here
    /// also makes diagnostic reads use the same synchronization protocol.
    fn snapshot(self, _ring: &MutexGuard<'_, Taken>) -> ContextWords {
        ContextWords(std::array::from_fn(|word| self.get(word)))
    }
}

/// A worker's private view of the shared words, captured under `ring`.
/// Different fields in a word are still the same memory location: the
/// mixer's writable-bit update conflicts with an unguarded format read.
#[derive(Clone, Copy)]
struct ContextWords([u32; 16]);

impl WordAccess for ContextWords {
    fn get(&self, word: usize) -> u32 {
        self.0[word]
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.0[word] = (self.get(word) & !mask) | ((value << shift) & mask);
    }
}

/// Decode from a private snapshot without holding `ring`. Changes to
/// cursor/error/input state are applied immediately, but only their bit
/// fields are merged into the live words under the short ring lock.
/// Never write back a whole stale snapshot over the mixer's updates.
struct DecoderContext<'a> {
    live: Context,
    words: ContextWords,
    ring: &'a Mutex<Taken>,
}

impl<'a> WordAccess for DecoderContext<'a> {
    /// Snapshot-only: reads never touch the live words (the mixer
    /// may be writing them; see the type's comment).
    fn get(&self, word: usize) -> u32 {
        self.words.get(word)
    }

    /// Applies the change to the snapshot at once and merges just
    /// this field into the live words, under the ring lock.
    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        self.words.set_field(word, shift, bits, value);
        let _ring = lock(self.ring);
        // Word 0 is shared too: the mixer reads its ring-size field while
        // decoding changes its input-valid bits or loop count.
        self.live.set_field(word, shift, bits, value);
    }
}

impl<'a> DecoderContext<'a> {
    fn new(live: Context, ring: &'a Mutex<Taken>) -> Self {
        let words = live.snapshot(&lock(ring));
        Self { live, words, ring }
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.slots.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(mut context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let mut voice = slot.voice.lock_or_poison();
        let words = {
            let mut ring = slot.ring.lock_or_poison();
            context.set_field(2, 26, 6, 0);
            *ring = Taken::default();
            context.snapshot(&ring)
        };
        tracing::debug!(
            index,
            words = ?words.0[..10].iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_input(index, words);
        // Going on from the context before it, if that one kept its carry.
        let channels = words.channels();
        let decoder = resume_carry(words, channels, words.rate());
        if decoder.is_some() {
            tracing::debug!(index, "XMA voice goes on from its overlap buffer");
        }
        *voice = Some(Voice {
            decoder,
            pcm: VecDeque::with_capacity(xma::FRAME_SAMPLES * channels),
            scratch: Vec::with_capacity(xma::FRAME_SAMPLES * channels),
            frame_buf: Vec::with_capacity(xma::PACKET_BYTES),
            skip: words.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        });
        slot.state.store(SLOT_ACTIVE, Ordering::Release);
        drop(voice);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let (voice, taken, words) = {
            let mut voice = slot.voice.lock_or_poison();
            let ring = slot.ring.lock_or_poison();
            slot.state.store(SLOT_INACTIVE, Ordering::Release);
            (voice.take(), *ring, context.snapshot(&ring))
        };
        let Some(voice) = voice else {
            return;
        };
        let t = &voice.trace;
        tracing::debug!(
            index,
            ms = t.since.elapsed().as_millis(),
            produced = t.produced,
            taken = taken.blocks * SAMPLES_PER_BLOCK / words.channels(),
            takes = taken.takes,
            partial_takes = taken.partial_takes,
            frames = t.frames,
            bad_frames = t.bad_frames,
            peak = t.peak,
            input_ended_ms = ?t.ended_ms,
            read_bit = words.field(2, 0, 26),
            input_bits = words.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(mut context) = self.context(index) else {
            return;
        };
        // Only short context snapshots/updates share this lock. The
        // decoder never holds it over decoding or copying output samples.
        let mut taken = lock(&self.slots[index as usize].ring);
        let size = context.field(0, 22, 5).max(1);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        taken.blocks += blocks as usize;
        taken.takes += 1;
        taken.partial_takes += u32::from(blocks < size);
        drop(taken);
        wake_decoder();
    }

    /// Fill enabled contexts one block per round, releasing the voice's
    /// lock between blocks. Reuse the worker's list between passes.
    fn pump(&self, busy: &mut Vec<u32>) {
        self.pump_with(busy, &|context, voice, ring| step(context, voice, ring));
    }

    /// [`Xma::pump`] with the step supplied: the seam a test drives
    /// with a panicking step. A step that panics drops only its own
    /// voice (warned, inactive); the pass and its other voices go on.
    fn pump_with(
        &self,
        busy: &mut Vec<u32>,
        step_fn: &dyn Fn(Context, &mut Voice, &Mutex<Taken>) -> bool,
    ) {
        if self.array == 0 {
            return;
        }
        let start = Instant::now();
        busy.clear();
        busy.extend(
            (0..self.slots.len() as u32)
                .filter(|&i| self.slots[i as usize].state.load(Ordering::Acquire) != SLOT_INACTIVE),
        );
        let mut active = 0;
        let mut first = true;
        while !busy.is_empty() {
            busy.retain(|&index| {
                let Some(context) = self.context(index) else {
                    return false;
                };
                let slot = &self.slots[index as usize];
                let state = slot.state.load(Ordering::Acquire);
                if state == SLOT_INACTIVE {
                    return false;
                }
                if state == SLOT_DRAINED {
                    let ring = slot.ring.lock_or_poison();
                    if context.field(0, 20, 2) == 0 {
                        return false;
                    }
                    drop(ring);
                }
                let mut guard = slot.voice.lock_or_poison();
                if guard.is_none() {
                    return false;
                }
                active += u32::from(first);
                let stepped = {
                    let voice = guard.as_mut().expect("checked above");
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        step_fn(context, voice, &slot.ring)
                    }))
                };
                match stepped {
                    Ok(more) => {
                        let voice = guard.as_ref().expect("step keeps the voice");
                        let next_state = if voice.ended && voice.pcm.is_empty() {
                            SLOT_DRAINED
                        } else {
                            SLOT_ACTIVE
                        };
                        slot.state.store(next_state, Ordering::Release);
                        more
                    }
                    Err(_panic) => {
                        tracing::warn!(index, "XMA step panicked; the voice is dropped");
                        *guard = None;
                        slot.state.store(SLOT_INACTIVE, Ordering::Release);
                        false
                    }
                }
            });
            first = false;
        }
        let took = start.elapsed();
        if took.as_millis() >= 4 {
            tracing::debug!(active, ms = took.as_millis(), "slow XMA decoding pass");
        }
    }
}

/// Computes the output block device address without `u32` truncation wraparound.
fn step_output_address(base: u32, write: u32) -> Option<u32> {
    write
        .checked_mul(BLOCK_BYTES as u32)
        .and_then(|offset| base.checked_add(offset))
}

/// Decode and publish at most one output block. The mixer can advance its
/// read position throughout decoding; shared words are read from a snapshot.
fn step(context: Context, voice: &mut Voice, ring: &Mutex<Taken>) -> bool {
    let mut decoding = DecoderContext::new(context, ring);
    let size = decoding.field(0, 22, 5);
    if size == 0 || decoding.field(1, 31, 1) == 0 {
        return false;
    }
    // Preserve complete-block publication and the bounded empty-step guard
    // for skipped frames, input boundaries and malformed looping streams.
    for _ in 0..8 {
        if voice.pcm.len() >= SAMPLES_PER_BLOCK || !decode(&mut decoding, voice) {
            break;
        }
    }
    if voice.pcm.is_empty() || (voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended) {
        return false;
    }
    // Keep our out-of-range ring-offset fix. Only the decoder moves this
    // write position; samples are ready before the ring lock is taken.
    let write = decoding.field(0, 27, 5) % size;
    let Some(address) = step_output_address(decoding.get(7), write) else {
        return false;
    };
    let Some(out) = heap_slice(address, BLOCK_BYTES) else {
        return false;
    };
    let mut pcm_bytes = [0u8; BLOCK_BYTES];
    let take = voice.pcm.len().min(SAMPLES_PER_BLOCK);
    let (s0, s1) = voice.pcm.as_slices();
    let n0 = take.min(s0.len());
    let n1 = take - n0;
    let dst = pcm_bytes.as_chunks_mut::<2>().0;
    let mut peak = voice.trace.peak;
    for (dst_pair, &sample) in dst[..take].iter_mut().zip(s0[..n0].iter().chain(&s1[..n1])) {
        peak = peak.max(sample.saturating_abs());
        *dst_pair = sample.to_le_bytes();
    }
    out.write_at(0, &pcm_bytes);
    voice.trace.peak = peak;
    voice.pcm.drain(..take);
    voice.trace.produced += SAMPLES_PER_BLOCK / decoding.channels();
    publish(context, size, (write + 1) % size, ring);
    true
}

/// Recheck the live read position. A mixer read during decoding may have
/// freed room, so using the snapshot here could lose that update.
fn publish(mut context: Context, size: u32, write: u32, ring: &Mutex<Taken>) {
    let _ring = lock(ring);
    context.set_field(0, 27, 5, write);
    // Keep our read-offset wrap fix too: an out-of-range read block must
    // not leave a looping stream filling forever.
    if write == context.field(9, 0, 5) % size {
        context.set_field(1, 31, 1, 0);
    }
}

/// Decodes the next frame of the current input into `voice.pcm`; false
/// when there is nothing left to decode.
fn decode(context: &mut DecoderContext<'_>, voice: &mut Voice) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        // The title can refill either input while the context stays enabled.
        // Flush the previous tail once and leave the ring idle until a valid
        // buffer is published. The decoder resets its overlap when flushed.
        if valid == 0 {
            return false;
        }
        voice.ended = false;
        if context.field(2, 26, 5) == INPUT_INVALID {
            context.set_field(2, 26, 6, 0);
        }
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: what the decoder carries goes to the overlap
            // buffer for the context after this one (the decoder keeps it
            // too, should the title refill this one); without a buffer, the
            // overlap tail, then nothing.
            if let Some(decoder) = &mut voice.decoder
                && !save_carry(context.words, decoder)
            {
                voice.scratch.clear();
                decoder.flush(&mut voice.scratch);
                voice.pcm.extend(&voice.scratch);
            }
            voice.ended = true;
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (context.get(5), context.field(0, 0, 12)),
        _ => (context.get(6), context.field(1, 0, 12)),
    };
    let Some(data_slice) = heap_slice(address & !0x7ff, packets as usize * xma::PACKET_BYTES)
    else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let data = data_slice.as_bytes();
    let mut at = context.field(2, 0, 26) as usize;
    if at < 32 {
        at = 32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize);
    }
    let Some(frame) = xma::read_frame_into(data, at, &mut voice.frame_buf) else {
        // This input is used up.
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let decoder = voice
        .decoder
        .get_or_insert_with(|| xma::Decoder::new(channels, context.rate()));
    voice.scratch.clear();
    voice.trace.frames += 1;
    if let Err(e) = decoder.decode(&voice.frame_buf, frame.bits, &mut voice.scratch) {
        voice.trace.bad_frames += 1;
        if voice.trace.bad_frames <= 2 {
            tracing::debug!(
                at,
                bits = frame.bits,
                head = ?&voice.frame_buf[..voice.frame_buf.len().min(8)],
                %e,
                "XMA frame did not decode"
            );
        }
    }
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        voice.scratch.truncate(keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(voice.scratch.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&voice.scratch[skip..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
    }
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    context.set_field(2, 0, 26, next as u32);
    true
}

/// `LARP_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_input(index: u32, context: ContextWords) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = luna_core::config::env_var_os("XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| context.get(w).to_le_bytes()).collect();
    let input = heap_slice(
        context.get(5) & !0x7ff,
        context.field(0, 0, 12) as usize * xma::PACKET_BYTES,
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(
        dir.join(format!("{n:02}-{index}.xma")),
        input.as_ref().map_or(&[][..], HeapSlice::as_bytes),
    );
}

/// The ms of `LARP_VOICE_LOG=<ms>`, shared with the Opus decoder's log.
#[cfg(feature = "diagnostics")]
pub(crate) fn voice_log_ms() -> Option<u128> {
    static MS: OnceLock<Option<u128>> = OnceLock::new();
    *MS.get_or_init(|| {
        luna_core::config::env_var_result("VOICE_LOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&ms| ms > 0)
    })
}

/// `LARP_VOICE_LOG=<ms>`: every `ms`, a line per enabled voice with the
/// samples per channel decoded into its ring and taken from it by the title
/// since it was enabled. A voice heard while these stand still would hold a
/// lip sync clip that follows its play position.
#[cfg(feature = "diagnostics")]
fn voice_log(xma: &Xma) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(ms) = voice_log_ms() else {
        return;
    };
    let mut last = LAST.lock_or_poison();
    if last.is_some_and(|t| t.elapsed().as_millis() < ms) {
        return;
    }
    *last = Some(Instant::now());
    drop(last);
    for (index, slot) in xma.slots.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_INACTIVE {
            continue;
        }
        let Some(context) = xma.context(index as u32) else {
            continue;
        };
        let voice = slot.voice.lock_or_poison();
        let Some(voice) = voice.as_ref() else {
            continue;
        };
        let (taken, words) = {
            let ring = slot.ring.lock_or_poison();
            (*ring, context.snapshot(&ring))
        };
        let taken = taken.blocks * SAMPLES_PER_BLOCK / words.channels();
        tracing::info!(
            index,
            ms = voice.trace.since.elapsed().as_millis(),
            produced = voice.trace.produced,
            taken,
            read_bit = words.field(2, 0, 26),
            ended = voice.ended,
            "XMA voice position"
        );
    }
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from. The thread runs at
/// `LARP_XMA_PRIORITY=<-2..2>` (not given: above normal), above the GPU's
/// helper and submission threads, which run below normal
/// (`LARP_PIPELINE_HOLD_PRIORITY=normal` raises the compilation workers to
/// normal only while the game is held at its menu). On a CPU of 8 cores
/// their ten-odd threads once starved the decoder: a voice's output ring
/// ran dry under a submission's load and the audio lagged and stuttered
/// (#1970). A user of many cores who rather keeps the decoder out of the
/// way of everything sets 0. If the thread does not start, the log says so
/// and there is nothing to wake.
fn wake_decoder() {
    static DECODER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    static PARKED: AtomicBool = AtomicBool::new(false);
    static DIRTY: AtomicBool = AtomicBool::new(false);
    let Some(thread) = DECODER.get_or_init(|| {
        let priority = luna_core::config::env_var_result("XMA_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map_or(1, |p| p.clamp(-2, 2));
        tracing::info!(priority, "XMA decoder: thread (LARP_XMA_PRIORITY)");
        decoder_thread(
            std::thread::Builder::new()
                .name("larp XMA decoder".into())
                .spawn(move || {
                    #[cfg(windows)]
                    if priority != 0 {
                        use windows_sys::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority,
                        };
                        // SAFETY: this thread's own priority.
                        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                    }
                    let mut busy = Vec::new();
                    loop {
                        DIRTY.store(false, Ordering::SeqCst);
                        #[cfg(feature = "diagnostics")]
                        voice_log(&xma());
                        xma().pump(&mut busy);
                        if DIRTY.load(Ordering::Acquire) {
                            continue;
                        }
                        PARKED.store(true, Ordering::SeqCst);
                        if !DIRTY.load(Ordering::SeqCst) {
                            // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
                            std::thread::park_timeout(std::time::Duration::from_millis(2));
                        }
                        PARKED.store(false, Ordering::Release);
                    }
                }),
        )
    }) else {
        return;
    };
    DIRTY.store(true, Ordering::SeqCst);
    if PARKED.load(Ordering::SeqCst) && PARKED.swap(false, Ordering::AcqRel) {
        thread.unpark();
    }
}

/// The decoder thread `spawned`, if it started. One that did not start is
/// logged, and nothing takes its place: it used to be the calling thread,
/// which never decodes, so every XMA voice stayed silent without a word.
fn decoder_thread<T>(
    spawned: std::io::Result<std::thread::JoinHandle<T>>,
) -> Option<std::thread::Thread> {
    match spawned {
        Ok(handle) => Some(handle.thread().clone()),
        Err(error) => {
            tracing::error!(%error, "XMA decoder thread did not start: XMA voices stay silent");
            None
        }
    }
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.slots.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Flowgraphs the title asked us to load. We acknowledge these requests but
/// do not execute the SHAPE graph yet; report each ID once so silent voices
/// can be tied to the missing host-side processing without flooding the log.
static SEEN_FLOWGRAPHS: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());

fn should_report_flowgraph(seen: &mut BTreeSet<u32>, flowgraph: u32) -> bool {
    seen.insert(flowgraph)
}

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

/// Past the methods we know: a newer title's.
extern "system" fn beyond<const SLOT: usize>(_: *mut Acp) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "audio coprocessor method not implemented"
    );
    E_NOTIMPL
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
    /// So that a method a newer title adds logs instead of jumping into
    /// whatever follows the table.
    spare: [extern "system" fn(*mut Acp) -> HRESULT; 8],
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
    spare: [
        beyond::<0x30>,
        beyond::<0x38>,
        beyond::<0x40>,
        beyond::<0x48>,
        beyond::<0x50>,
        beyond::<0x58>,
        beyond::<0x60>,
        beyond::<0x68>,
    ],
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Writes the 4-byte completion marker `1` when `notification` is non-zero,
/// 4-byte aligned, and fits completely inside a single live APU heap block.
fn write_notification(notification: u32) -> bool {
    if notification == 0 || !notification.is_multiple_of(4) {
        return false;
    }
    let Some(word) = heap_slice(notification, size_of::<u32>()) else {
        return false;
    };
    debug_assert!(word.ptr.cast::<u32>().is_aligned());
    // SAFETY: `heap_alloc` aligns block bases to >= 16 bytes,
    // `notification.is_multiple_of(4)` guarantees 4-byte alignment, `word._backing`
    // retains the allocation across this write, and `heap_slice(..., 4)` ensures
    // all 4 bytes lie within the block.
    unsafe { &*word.ptr.cast::<AtomicU32>() }.store(1, Ordering::Release);
    true
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if command < 64 {
        let bit = 1u64 << command;
        if SEEN.load(Ordering::Relaxed) & bit == 0
            && SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0
        {
            tracing::info!(command, "first coprocessor command of this kind");
        }
    }
    // The completion frame is captured before any lock is dropped:
    // `xma_command` below runs unlocked (enabling a voice waits on
    // its voice lock, and `pop_message` must not wait behind it), and
    // the state lock is re-acquired only to post the completion.
    // `LOAD_FLOWGRAPH` stays locked: its post is under the lock.
    let frame = state(this).frame();
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    match command {
        REGISTER_MESSAGES => state(this).mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state(this).mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            if should_report_flowgraph(&mut SEEN_FLOWGRAPHS.lock_or_poison(), flowgraph) {
                tracing::warn!(
                    flowgraph,
                    "audio flowgraph acknowledged without processing (SHAPE graph execution is not emulated)"
                );
            }
            state(this).post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ => {
            // Unlocked: see above. A command this does not know is
            // acknowledged but not carried out (each kind logged once
            // above), as the other SHAPE units' commands are.
            let _ = xma_command(command, word);
        }
    }
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&frame.to_le_bytes());
        state(this).post(COMMAND_COMPLETED, &done);
    }
    write_notification(notification);
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuHeapGetState),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

#[cfg(test)]
mod tests;

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(ShapeContexts, 96, { counts: 0, arrays: 24, apu: 72 });
        assert_layout!(Message, 28, { kind: 0, dropped: 4, usec: 8, data: 12 });
    }
}
