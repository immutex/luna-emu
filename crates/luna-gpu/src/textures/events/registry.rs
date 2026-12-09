use super::check::*;
#[cfg(feature = "diagnostics")]
use super::check::*;
use super::drawn::*;
#[cfg(feature = "diagnostics")]
use super::drawn::*;
use super::held::*;
#[cfg(feature = "diagnostics")]
use super::held::*;
use super::hosted::*;
#[cfg(feature = "diagnostics")]
use super::hosted::*;
#[cfg(feature = "diagnostics")]
use super::linger::*;
use super::lookup::*;
#[cfg(feature = "diagnostics")]
use super::lookup::*;
#[cfg(feature = "diagnostics")]
use super::mips::*;
#[cfg(feature = "diagnostics")]
use super::objects::*;
use super::queue::*;
#[cfg(feature = "diagnostics")]
use super::queue::*;
use super::reporting::*;
#[cfg(feature = "diagnostics")]
use super::reporting::*;
use super::shapes::*;
#[cfg(feature = "diagnostics")]
use super::shapes::*;
#[cfg(feature = "diagnostics")]
use super::uploads::*;
use super::*;

/// A texture the title placed, by its start address.
pub(super) struct Entry {
    pub(super) key: [u32; 14],
    /// The first level its last event showed.
    pub(super) first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) kind: usize,
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    pub(super) chain: [u64; crate::writers::DEPTH],
}

#[derive(Default)]
pub(super) struct Registry {
    pub(super) entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    pub(super) by_handle: BTreeMap<u64, Shown>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    pub(super) written: BTreeMap<u64, u64>,
    pub(super) by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    pub(super) lingering: BTreeMap<u64, (Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handle_sent`]).
    pub(super) waiting: BTreeMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) cursor: u64,
}

impl Registry {
    /// The title slot at `handle` is made from `view` of the texture
    /// `found` has, or (none) shows no texture of the registry.
    pub(super) fn show(&mut self, handle: u64, view: &View, found: &Found) {
        self.forget_slot(handle);
        let (Ok((hosted, _)), View::Placed(_, resource, desc)) = (&found.texture, view) else {
            return;
        };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        self.by_handle.insert(
            handle,
            Shown {
                address: at,
                key: crate::resource::placed_desc_key(resource),
                view: words,
            },
        );
        self.by_address
            .entry(at)
            .or_default()
            .push((handle, hosted.clone()));
    }

    pub(super) fn forget_slot(&mut self, handle: u64) {
        self.lingering.remove(&handle);
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else {
            return;
        };
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    pub(super) fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    pub(super) fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`.
    pub(super) fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .entries
            .range(..start)
            .next_back()
            .filter(|(a, e)| e.shape.meets(**a, start, end))
            .map(|(a, _)| *a);
        before
            .into_iter()
            .chain(self.entries.range(start..end).map(|(a, _)| *a))
            .collect()
    }
}

pub(super) static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

pub(super) fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = REGISTRY.lock_or_poison();
    f(g.get_or_insert_with(Registry::default))
}

/// An upload waiting for a drain.
pub(super) struct Pending {
    pub(super) late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
pub(super) struct Late {
    pub(super) hosted: Arc<Hosted>,
    pub(super) shape: Arc<Shape>,
    pub(super) address: u64,
    pub(super) state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read the texture thread is in).
    pub(super) settled: std::sync::Condvar,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

pub(super) enum Bytes {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (the buffer, offset, and staging arena index if not
    /// an own buffer; none: they could not be detiled, no copy), with the
    /// bytes counted against [`BOUND`].
    Read(Option<(ID3D12Resource, u64, Option<usize>)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    pub(super) fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late {
            hosted,
            shape,
            address,
            state: Mutex::new(Bytes::Waiting),
            settled: std::sync::Condvar::new(),
        })
    }

    pub(super) fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock_or_poison()
    }
}

/// Reads and detiles `late`'s bytes unless that is done, being done by the
/// other reader (a drain then waits for it) or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
pub(super) fn read_late(late: &Late, by_drain: bool) {
    {
        let mut state = late.state();
        while by_drain && matches!(*state, Bytes::Reading) {
            state = late.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if !matches!(*state, Bytes::Waiting) {
            return;
        }
        *state = Bytes::Reading;
    }
    let _zone = luna_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload and goes on.
    let settle = |to: Bytes| {
        let mut state = late.state();
        let kept = matches!(*state, Bytes::Reading);
        if kept {
            *state = to;
        }
        drop(state);
        late.settled.notify_all();
        kept
    };
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late
        .hosted
        .texture(if by_drain {
            Maker::Drain
        } else {
            Maker::Thread
        })
        .is_none()
    {
        if settle(Bytes::Read(None, 0)) {
            add(REFUSED, 1);
            let gone = with_registry(|r| {
                let its = r
                    .entries
                    .get(&late.address)
                    .is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    r.unplace(late.address);
                }
                its
            });
            if gone {
                told(late.address);
            }
        }
        return;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            |q| by_drain || q.bytes == 0 || q.bytes + f.total <= BOUND,
            |q, cut| {
                if !by_drain {
                    q.bytes += f.total;
                }
                cut
            },
        )
    });
    let (Some(f), Some((buffer, offset, at, arena))) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        settle(if by_drain {
            Bytes::Read(None, 0)
        } else {
            Bytes::Waiting
        });
        return;
    };
    let mut hash = None;
    let reader = if by_drain {
        Reader::Drain
    } else {
        Reader::Thread
    };
    let (detiled, _missing) = with_runs(
        late.address,
        late.shape.size,
        &late.shape.runs,
        reader,
        |tiled| {
            if check_on() {
                hash = Some(hash_runs(tiled, &late.shape.runs));
            }
            crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
        },
    );
    let counted = if by_drain { 0 } else { f.total };
    if !settle(Bytes::Read(
        detiled.then_some((buffer, offset, arena)),
        counted,
    )) {
        // Released while it was read: the bytes may be anything.
        cancel_upload(arena);
        add(READ_RELEASED, 1);
        return;
    }
    #[cfg(feature = "diagnostics")]
    add(
        if by_drain { DRAIN_READ_US } else { LATE_US },
        began.elapsed().as_micros() as u64,
    );
    if !detiled {
        cancel_upload(arena);
        add(NOT_DETILED, 1);
        return;
    }
    add(
        if by_drain {
            BYTES_AT_DRAIN
        } else {
            BYTES_AT_EVENT
        },
        f.total,
    );
    if by_drain {
        add(DEFERRED, 1);
    }
    #[cfg(feature = "diagnostics")]
    late.hosted
        .read_for_copy(late.address, &late.shape, _missing);
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(
                        r,
                        (late.address, serial),
                        &late.shape,
                        _missing,
                        by_drain,
                        crate::frame::current(),
                    );
                }
            }
        });
    }
}

/// Hands `late` to the background texture worker pool, started at the first
/// upload. Without any worker thread the drain reads it synchronously.
pub(super) fn send_late(late: &Arc<Late>) {
    struct Pool {
        queue: Mutex<std::collections::VecDeque<Arc<Late>>>,
        ready: std::sync::Condvar,
    }
    static POOL: OnceLock<Option<Arc<Pool>>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 4));
        let pool = Arc::new(Pool {
            queue: Mutex::new(std::collections::VecDeque::new()),
            ready: std::sync::Condvar::new(),
        });
        let mut spawned = 0usize;
        for i in 0..workers {
            let shared = Arc::clone(&pool);
            let work = move || {
                crate::host::frame_thread();
                loop {
                    let late = {
                        let mut q = shared.queue.lock_or_poison();
                        while q.is_empty() {
                            q = shared.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front().expect("non-empty texture queue")
                    };
                    read_late(&late, false);
                }
            };
            match std::thread::Builder::new()
                .name(format!("luna-textures-{i}"))
                .spawn(work)
            {
                Ok(_) => spawned += 1,
                Err(e) => {
                    tracing::warn!(
                        worker = i,
                        "texture events: failed to spawn texture worker: {e}"
                    );
                }
            }
        }
        if spawned > 0 {
            Some(pool)
        } else {
            tracing::warn!(
                "texture events: no texture worker threads, the drains read the textures' bytes"
            );
            None
        }
    });
    if let Some(pool) = pool {
        pool.queue.lock_or_poison().push_back(late.clone());
        pool.ready.notify_one();
    }
}
