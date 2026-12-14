use super::*;

pub(super) struct Entry<S = Arc<Shadow>> {
    pub(super) end: u64,
    pub(super) shadow: Option<S>,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// its copy is made in the card's memory, never from title memory.
    pub(super) taken: bool,
    /// Of such a buffer: title memory holds bytes the CPU wrote (initial
    /// data, a write lock closed) that go up to the copy once it is made.
    pub(super) upload: bool,
    /// A buffer object of `crate::bufobj`, in its class or not: while in
    /// the class its copy is [`Shadow::uploaded_copy`], made at its first
    /// use; once it has left the class, a mirrored copy.
    pub(super) object: Option<Arc<crate::bufobj::Object>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every lookup ([`find`]) of every recording thread; written where
/// an entry is registered, removed or reclassed, or its copy is made or let
/// go.
pub(super) static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

pub(super) type Buffers = BTreeMap<(u64, usize), Entry>;

pub(super) fn buffers() -> std::sync::RwLockReadGuard<'static, Buffers> {
    BUFFERS.read_or_poison()
}

pub(super) fn buffers_mut() -> std::sync::RwLockWriteGuard<'static, Buffers> {
    let map = BUFFERS.write_or_poison();
    // Under the lock, before anything changes: an answer a thread kept
    // ([`Kept`]) is given no more.
    OPENED.fetch_add(1, Ordering::Release);
    map
}

/// How often the table of title buffers was opened for a change
/// ([`buffers_mut`]).
pub(super) static OPENED: AtomicU64 = AtomicU64::new(0);

/// An answer of [`lookup`] a thread keeps: while the table is as it was
/// (`opened`), every ask `[address, end)` with `from <= address < until` and
/// `end <= self.end` finds the same buffer, whose copy is `copy`, the fed
/// heap's.
///
/// The answer holds the copy (`copy`, counted on this thread alone): an ask
/// it answers takes a count of the thread's and writes nothing another
/// thread reads ([`Found`]). A copy the table has let go stays with the
/// thread until its next ask no answer meets ([`found`]): at most [`KEPT`]
/// copies, with a thread that asks no more.
///
/// Why the span answers alike ([`holding_span`]): the buffer that holds an
/// ask is the first, going down from the ask's address among the buffers
/// that start at or below it, that ends at or past the ask's end. From
/// `from` to `until` the buffers that start at or below the address are the
/// same ones in the same order, and those passed over before the holder end
/// at or below `from`, so they hold no ask that begins there.
pub(super) struct Kept {
    pub(super) opened: u64,
    pub(super) from: u64,
    pub(super) until: u64,
    pub(super) end: u64,
    // Thread-local kept answers count on the owning thread alone (see
    // `Found`): the `Rc` is the point, the inner `Arc` is the shared copy.
    #[allow(clippy::redundant_allocation)]
    pub(super) copy: std::rc::Rc<Arc<Shadow>>,
}

/// A copy [`found`] gives. One a thread's kept answer gives ([`Kept`]) is
/// counted on that thread alone: taking it and letting it go write nothing
/// the other recording threads read, where a count on the copy itself is
/// one line of memory all of them write at every view made and every
/// address looked up. [`Found::shared`] takes the copy's own count, for
/// what outlives the ask or leaves the thread.
pub(crate) enum Found {
    #[allow(clippy::redundant_allocation)]
    Kept(std::rc::Rc<Arc<Shadow>>),
    Shared(Arc<Shadow>),
}

impl std::ops::Deref for Found {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Arc<Shadow> {
        match self {
            Found::Kept(copy) => copy,
            Found::Shared(copy) => copy,
        }
    }
}

impl Found {
    /// The copy, counted on itself.
    pub(crate) fn shared(self) -> Arc<Shadow> {
        match self {
            Found::Kept(copy) => Arc::clone(&copy),
            Found::Shared(copy) => copy,
        }
    }
}

/// Answers a thread keeps at a time.
pub(super) const KEPT: usize = 4;

thread_local! {
    /// The thread's kept answers and the place of the next one.
    pub(super) static KEPT_ANSWERS: std::cell::RefCell<(Vec<Kept>, usize)> = const { std::cell::RefCell::new((Vec::new(), 0)) };
}

/// Asks for the fed heap answered by a kept answer, and by the table
/// (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) static KEPT_ASKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Bounded table scans stopped at their cap with more entries beyond it
/// (diagnostics builds), by site: 0 `meets_registered`'s 256, 1-4 the four
/// 256-scans of [`insert`], 5 `holding`'s 64 and 6 `holding_span`'s 64
/// (`crate::shadow::nullpage`), 7 `extent`'s 64 (`crate::shadow::lookup1`),
/// 8 the crossing check's 64 (`crate::shadow::fedlookup`).
#[cfg(feature = "diagnostics")]
pub(crate) static CAP_HITS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Counts a capped scan at `site` ([`CAP_HITS`]) that had an entry past its
/// cap. Diagnostics builds only; release builds scan exactly as before.
#[cfg(feature = "diagnostics")]
pub(super) fn cap_hit(site: usize) {
    CAP_HITS[site].fetch_add(1, Ordering::Relaxed);
}

/// [`OPENED`] at the last report.
#[cfg(feature = "diagnostics")]
pub(super) static OPENED_SEEN: AtomicU64 = AtomicU64::new(0);

/// The diagnostics report's line of [`KEPT_ASKS`] and [`LOST`].
#[cfg(feature = "diagnostics")]
pub(crate) fn kept_report(frames: f64) {
    let n = |k: usize| KEPT_ASKS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    let opened = OPENED.load(Ordering::Relaxed);
    tracing::debug!(
        "the fed heap's copy found by address per frame: {:.0} by an answer the thread kept, {:.0} by the table \
         of title buffers; the table opened for a change {:.1} times a frame; copies made and let go, another \
         thread's stored first or the buffer changed, {:.2} a frame",
        n(0),
        n(1),
        opened.abs_diff(OPENED_SEEN.swap(opened, Ordering::Relaxed)) as f64 / frames,
        LOST.swap(0, Ordering::Relaxed) as f64 / frames
    );
    let caps: Vec<String> = CAP_HITS
        .iter()
        .map(|c| format!("{:.1}", c.swap(0, Ordering::Relaxed) as f64 / frames))
        .collect();
    tracing::debug!(
        "  title-buffer table scans stopped at their cap per frame (meets_registered 256 {}, insert bufobj 256 {}, \
         insert over 256 {}, insert kept-over 256 {}, insert over-taken 256 {}, holding 64 {}, holding_span 64 {}, \
         extent 64 {}, crossed 64 {})",
        caps[0],
        caps[1],
        caps[2],
        caps[3],
        caps[4],
        caps[5],
        caps[6],
        caps[7],
        caps[8]
    );
}

/// `f` of the copy a kept answer of the calling thread gives for `[address,
/// end)`, if one does.
pub(super) fn kept<R>(
    address: u64,
    end: u64,
    f: impl FnOnce(&std::rc::Rc<Arc<Shadow>>) -> R,
) -> Option<R> {
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow(|(kept, _)| {
        kept.iter()
            .find(|k| k.opened == opened && k.from <= address && address < k.until && end <= k.end)
            .map(|k| f(&k.copy))
    })
}

/// The calling thread keeps `answer`, and lets go the answers the table's
/// change has ended, with their copies; with none ended and no place free,
/// in the place of the oldest.
pub(super) fn keep(answer: Kept) {
    KEPT_ANSWERS.with_borrow_mut(|(kept, next)| {
        kept.retain(|k| k.opened == answer.opened);
        if kept.len() < KEPT {
            kept.push(answer);
        } else {
            *next %= KEPT;
            kept[*next] = answer;
            *next = (*next + 1) % KEPT;
        }
    });
}

/// How the layer registers a title buffer (`crate::wcheap::registering`).
pub(crate) enum Registered {
    /// Mirrored, as any title memory.
    Mirrored,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// with whether it has bytes the CPU wrote (initial data).
    Taken(bool),
    /// A buffer object of `crate::bufobj`.
    Uploaded(Arc<crate::bufobj::Object>),
}

/// A title buffer exists at `start` (`len` bytes). Inside the title's
/// creation of a buffer the write-combined heap gives to the GPU
/// (`crate::wcheap::registering`), it is taken here, before anything can
/// ask for its copy: a copy of another title buffer still registered over
/// its bytes (the buffer that had the address before, kept past its
/// release) is let go first, and windows outside buffers already over it
/// are counted (`crate::regions::Refused::WindowBefore`). Inside the
/// creation of a buffer object of `crate::bufobj` this registration is the
/// object's, and other title buffers still registered over its bytes are
/// let go the same way.
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let class = crate::wcheap::registering(start as usize, len as usize);
    insert(resource, start, len, class);
}

/// The buffer object `object` (`crate::bufobj`), which no resource of the
/// API registered inside its creation, at the creation's return: with
/// count x stride, under no resource (key 0).
pub(crate) fn register_object(object: Arc<crate::bufobj::Object>) {
    let (start, len) = (object.start as u64, object.len as u64);
    insert(0, start, len, Registered::Uploaded(object));
}

/// Whether a registered title buffer shares a byte with `[start, start +
/// len)`.
pub(crate) fn meets_registered(start: usize, len: usize) -> bool {
    let (start, end) = (start as u64, (start + len.max(1)) as u64);
    let map = buffers();
    #[cfg(feature = "diagnostics")]
    if map.range(..(end, 0)).rev().nth(256).is_some() {
        cap_hit(0);
    }
    map.range(..(end, 0))
        .rev()
        .take(256)
        .any(|(_, e)| e.end > start)
}

pub(super) fn insert_entry<S>(
    map: &mut BTreeMap<(u64, usize), Entry<S>>,
    key: (u64, usize),
    entry: Entry<S>,
    told: &mut u64,
    stale: &mut Vec<S>,
) {
    if let Some(old) = map.insert(key, entry) {
        *told = (*told).max(old.end);
        stale.extend(old.shadow);
    }
}

/// The one 256-entry window below `end` that [`insert`]'s eviction scans
/// share: `(past_cap, near)`, where `past_cap` says a 257th entry lay beyond
/// the window (the [`CAP_HITS`] sites 1-4) and `near` is the window's first
/// 256 entries ending past `start`, as `(key, end, taken, in_class)`.
/// Entries past the window are invisible to every scan that uses it.
pub(super) fn window_snapshot<S>(
    map: &BTreeMap<(u64, usize), Entry<S>>,
    end: u64,
    start: u64,
) -> (bool, Vec<((u64, usize), u64, bool, bool)>) {
    let window: Vec<((u64, usize), u64, bool, bool)> = map
        .range(..(end, 0))
        .rev()
        .take(257)
        .map(|(k, e)| {
            (
                *k,
                e.end,
                e.taken,
                e.object.as_ref().is_some_and(|o| o.in_class()),
            )
        })
        .collect();
    let past_cap = window.len() > 256;
    let near = window
        .into_iter()
        .take(256)
        .filter(|&(_, e, _, _)| e > start)
        .collect();
    (past_cap, near)
}

pub(super) fn insert(resource: usize, start: u64, len: u64, class: Registered) {
    let end = start + len;
    let take = match class {
        Registered::Taken(data) => Some(data),
        _ => None,
    };
    let uploaded = matches!(class, Registered::Uploaded(_));
    let mut stale: Vec<Arc<Shadow>> = Vec::new();
    // The end of an entry this one replaces under the same key, if longer:
    // its range is told changed too.
    let mut told = end;
    {
        let mut map = buffers_mut();
        // One window snapshot for every scan below (and the cap counts at
        // sites 1-4): the map does not change between them until the
        // removals, which read only the snapshot's keys.
        let (past_cap, near) = window_snapshot(&map, end, start);
        #[cfg(not(feature = "diagnostics"))]
        let _ = past_cap;
        // Another buffer registered over a buffer object in its class: its
        // entry is not the object's (counted, must be 0).
        #[cfg(feature = "diagnostics")]
        if past_cap {
            cap_hit(1);
        }
        if !uploaded && crate::bufobj::any() && near.iter().any(|&(_, _, _, in_class)| in_class) {
            crate::bufobj::registered_over(start as usize, len as usize);
        }
        if take.is_some() || uploaded {
            // A taken registration evicts only taken entries: a non-taken
            // entry it overlaps is a live title buffer the proxy allocator
            // was handed memory over (`regions::take` cannot see mirrored
            // buffers), and it is never re-registered when this lands, so
            // evicting it would leave its views reading the taken copy's
            // never-refreshed bytes forever. Holder resolution prefers
            // non-taken entries (`holding_span`), so keeping both is safe.
            #[cfg(feature = "diagnostics")]
            if past_cap {
                cap_hit(2);
            }
            let over: Vec<(u64, usize)> = near
                .iter()
                .filter(|&&(k, _, taken, _)| (k.1 != resource || uploaded) && (uploaded || taken))
                .map(|&(k, _, _, _)| k)
                .collect();
            if take.is_some() {
                // Diagnostic (sampled): title buffers this taken
                // registration overlaps but does not replace.
                #[cfg(feature = "diagnostics")]
                if past_cap {
                    cap_hit(3);
                }
                let kept_over: Vec<(u64, u64)> = near
                    .iter()
                    .filter(|&&(k, _, taken, _)| !taken && k.1 != resource)
                    .map(|&(k, e, _, _)| (k.0, e))
                    .collect();
                if !kept_over.is_empty() {
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            taken = format_args!("{start:#x}+{len:#x}"),
                            kept = ?kept_over
                                .iter()
                                .map(|&(s, e)| format!("{s:#x}+{:#x}", e - s))
                                .collect::<Vec<_>>(),
                            "shadow: a taken registration overlaps title buffers it does not replace"
                        );
                    }
                }
            }
            for key in over {
                let gone = map.remove(&key);
                if let Some(entry) = &gone {
                    crate::descriptor::stage::changed(key.0, entry.end);
                }
                let gone = gone.and_then(|e| e.shadow);
                if take.is_some() {
                    crate::wcheap::stale_entry(gone.is_some());
                }
                stale.extend(gone);
            }
        }
        if take.is_none() && !uploaded {
            // A registration over a taken buffer's range: the taken entry
            // is stale. Live allocations do not overlap (the title's
            // allocator and `regions::take` both refuse overlaps), so the
            // taken buffer's release was never seen — a DLSS context
            // destroy frees through the proxy, not the title API. Left
            // standing, asks inside the overlap resolve to its copy
            // (`holding_span` takes the nearest holder below the ask),
            // whose bytes are never refreshed from title memory: views
            // read recycled contents there (dispatch counts among them)
            // indefinitely. Let it go and untake its range.
            #[cfg(feature = "diagnostics")]
            if past_cap {
                cap_hit(4);
            }
            let over: Vec<(u64, usize)> = near
                .iter()
                .filter(|&&(k, _, taken, _)| taken && k.1 != resource)
                .map(|&(k, _, _, _)| k)
                .collect();
            static SAID: AtomicU64 = AtomicU64::new(0);
            for key in over {
                if let Some(entry) = map.remove(&key) {
                    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            taken = format_args!("{:#x}+{:#x}", key.0, entry.end - key.0),
                            over = format_args!("{start:#x}+{len:#x}"),
                            "shadow: a registration over a taken buffer lets the taken entry go"
                        );
                    }
                    crate::descriptor::stage::changed(key.0, entry.end);
                    crate::regions::untake(key.0 as usize);
                    stale.extend(entry.shadow);
                }
            }
        }
        let (taken, upload, object) = match class {
            Registered::Mirrored => (false, false, None),
            Registered::Taken(data) => (true, data, None),
            Registered::Uploaded(object) => (false, false, Some(object)),
        };
        insert_entry(
            &mut map,
            (start, resource),
            Entry {
                end,
                shadow: None,
                taken,
                upload,
                object,
            },
            &mut told,
            &mut stale,
        );
        // The buffer answers for its range from now on (and the one it
        // replaced no more for its own). Told under the lock, as every
        // other change is: no find sees the new map with the old count.
        crate::descriptor::stage::changed(start, told);
    }
    if !stale.is_empty() {
        crate::host::retire(stale);
    }
    if take.is_some() {
        // Windows over the taken range: their bytes there are not the taken
        // buffer's (see `Shadow::copy`). Let them go and tell their whole
        // range changed, so views made over them are made again (over a
        // fresh window, or refused where they cross the taken buffer)
        // instead of reading the old copy's stale bytes there forever.
        // Holders keep the copy alive; only the table's answer goes.
        let gone: Vec<(u64, u64)> = {
            let mut loose = LOOSE.lock_or_poison();
            let keys: Vec<(u64, u64)> = loose
                .range((start.saturating_sub(WINDOW * 16), 0)..(end, 0))
                .filter(|(k, _)| k.0 + k.1 > start)
                .map(|(k, _)| *k)
                .collect();
            for key in &keys {
                loose.remove(key);
            }
            if !keys.is_empty() {
                LOOSE_LEN.store(loose.len(), Ordering::Release);
            }
            keys
        };
        for &(win_start, win_len) in &gone {
            crate::regions::refused(
                crate::regions::Refused::WindowBefore,
                start as usize,
                len as usize,
            );
            crate::descriptor::stage::changed(win_start, win_start + win_len);
        }
    }
}

/// The buffer object `object` (`crate::bufobj`) is released, or another
/// creation took its memory: its entries go, however they were registered,
/// with their copies, which the lists and uploads that hold them keep
/// alive.
pub(crate) fn let_go_object(object: &Arc<crate::bufobj::Object>) {
    let start = object.start as u64;
    let gone: Vec<Arc<Shadow>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> = map
            .range((start, 0)..=(start, usize::MAX))
            .filter(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .map(|(k, _)| *k)
            .collect();
        keys.into_iter()
            .filter_map(|k| map.remove(&k))
            .filter_map(|e| {
                crate::descriptor::stage::changed(start, e.end);
                e.shadow
            })
            .collect()
    };
    if !gone.is_empty() {
        crate::host::retire(gone);
    }
}

/// A write lock on the buffer object `object` (`crate::bufobj`) closed:
/// the whole object goes up from title memory to its copy, ordered before
/// the next submission ([`owned_sends`]); before its first use nothing
/// does (that use reads title memory).
pub(crate) fn object_written(object: &Arc<crate::bufobj::Object>) -> crate::bufobj::Closed {
    let start = object.start as u64;
    let shadow = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .and_then(|(_, e)| e.shadow.clone())
            .filter(|s| s.uploaded.is_some())
    };
    match shadow {
        Some(shadow) => {
            owned_upload(&shadow, Upload::Written);
            crate::bufobj::Closed::Sent
        }
        None => crate::bufobj::Closed::BeforeUse,
    }
}

/// The taken buffer at `start` (`crate::wcheap`) closed a write lock: the
/// whole buffer goes up from title memory to its copy, ordered before the
/// next submission ([`owned_sends`]), or when the copy is made if it is not
/// yet. Some(true) if it went up now, Some(false) if it waits for the copy,
/// None if no taken buffer is registered there.
pub(crate) fn taken_written(start: u64) -> Option<bool> {
    // Its copy made, as at most closes: found with the table left as it is.
    let made = buffers()
        .range((start, 0)..=(start, usize::MAX))
        .map(|(_, e)| e)
        .find(|e| e.taken)
        .and_then(|e| e.shadow.clone().filter(|s| s.taken));
    if let Some(shadow) = made {
        owned_upload(&shadow, Upload::Written);
        return Some(true);
    }
    let shadow = {
        let mut map = buffers_mut();
        let entry = map
            .range_mut((start, 0)..=(start, usize::MAX))
            .map(|(_, e)| e)
            .find(|e| e.taken)?;
        match &entry.shadow {
            Some(shadow) if shadow.taken => shadow.clone(),
            _ => {
                entry.upload = true;
                return Some(false);
            }
        }
    };
    owned_upload(&shadow, Upload::Written);
    Some(true)
}

/// The readback copy an entry holds, ready to take a CPU write: `Some`
/// (cloned) only where the entry is taken and its copy is a readback under
/// `ready`. Pure decision, shared by the fast and slow paths of
/// [`readback_written`]; it opens nothing.
pub(super) fn readback_ready<S: Clone>(
    taken: bool,
    shadow: &Option<S>,
    ready: impl Fn(&S) -> bool,
) -> Option<S> {
    taken
        .then(|| shadow.as_ref().filter(|s| ready(s)).cloned())
        .flatten()
}

/// The readback object at `start` (`crate::copyback`) holds a CPU write
/// found at a lock's close: the whole object goes up from title memory to
/// its copy ahead of the next submission, or when the copy is made if it is
/// not yet. True if it went up now.
pub(crate) fn readback_written(start: u64) -> bool {
    // Its copy made, as at most closes: found with the table left as it is.
    let ready = buffers()
        .range((start, 0)..=(start, usize::MAX))
        .map(|(_, e)| e)
        .find(|e| e.taken)
        .and_then(|e| readback_ready(e.taken, &e.shadow, |s: &Arc<Shadow>| s.readback.is_some()));
    if let Some(shadow) = ready {
        owned_upload(&shadow, Upload::Readback);
        return true;
    }
    let shadow = {
        let mut map = buffers_mut();
        let Some(entry) = map
            .range_mut((start, 0)..=(start, usize::MAX))
            .map(|(_, e)| e)
            .find(|e| e.taken)
        else {
            return false;
        };
        match readback_ready(entry.taken, &entry.shadow, |s: &Arc<Shadow>| {
            s.readback.is_some()
        }) {
            Some(shadow) => shadow,
            None => {
                entry.upload = true;
                return false;
            }
        }
    };
    owned_upload(&shadow, Upload::Readback);
    true
}

/// The taken buffer at `start` is released (`crate::wcheap`): out of the
/// table with its copy, which the lists that hold it keep alive. Returns
/// whether one was there.
pub(crate) fn let_go_taken(start: u64) -> bool {
    let gone: Vec<Option<Arc<Shadow>>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> = map
            .range((start, 0)..=(start, usize::MAX))
            .filter(|(_, e)| e.taken)
            .map(|(k, _)| *k)
            .collect();
        keys.into_iter()
            .filter_map(|k| map.remove(&k))
            .map(|e| {
                crate::descriptor::stage::changed(start, e.end);
                e.shadow
            })
            .collect()
    };
    let any = !gone.is_empty();
    let retired: Vec<Arc<Shadow>> = gone.into_iter().flatten().collect();
    if !retired.is_empty() {
        crate::host::retire(retired);
    }
    any
}

#[cfg(test)]
mod readback_ready_tests {
    use super::{OPENED, readback_ready};
    use std::sync::atomic::Ordering;

    #[test]
    fn ready_only_for_a_taken_readback_copy_and_opens_nothing() {
        let is_seven = |s: &u32| *s == 7;
        // Concurrent tests open the table between loads; retry until a
        // quiet window (the decision itself opens it never).
        for _ in 0..100 {
            let opened = OPENED.load(Ordering::Relaxed);
            assert_eq!(
                readback_ready(true, &Some(7u32), is_seven),
                Some(7),
                "ready"
            );
            assert_eq!(
                readback_ready(true, &Some(3u32), is_seven),
                None,
                "not ready"
            );
            assert_eq!(readback_ready(true, &None, is_seven), None, "no copy");
            assert_eq!(
                readback_ready(false, &Some(7u32), is_seven),
                None,
                "not taken"
            );
            if OPENED.load(Ordering::Relaxed) == opened {
                return;
            }
        }
        panic!("OPENED kept changing under the concurrent tests");
    }
}
