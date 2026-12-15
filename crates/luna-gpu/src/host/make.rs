use super::*;

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mesh = mesh_shaders_supported(&self.device).unwrap_or(false);
            tracing::info!(supported = mesh, "host device: mesh shaders");
            mesh
        })
    }

    /// The host device as `ID3D12Device10` if it reports relaxed format
    /// casting (`D3D12_OPTIONS12.RelaxedFormatCastingSupported`): what makes
    /// a texture castable to formats outside its family
    /// (`crate::formatviews`); with the answer and whether the device has
    /// that interface. Asked once.
    pub(crate) fn format_casting(&self) -> (Option<&'static ID3D12Device10>, bool, bool) {
        static CASTING: OnceLock<(Option<ID3D12Device10>, bool, bool)> = OnceLock::new();
        let (device, relaxed, device10) = CASTING.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let relaxed = ok && options.RelaxedFormatCastingSupported.as_bool();
            let device = self.device.cast::<ID3D12Device10>().ok();
            let device10 = device.is_some();
            (device.filter(|_| relaxed), relaxed, device10)
        });
        (device.as_ref(), *relaxed, *device10)
    }

    /// The host device as `ID3D12Device10`, whose creation calls take a
    /// texture's first layout (`crate::resource` `host_texture`).
    pub(crate) fn device10(&self) -> Option<&'static ID3D12Device10> {
        static DEVICE: OnceLock<Option<ID3D12Device10>> = OnceLock::new();
        DEVICE.get_or_init(|| self.device.cast().ok()).as_ref()
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host device: depth bounds test");
            supported
        })
    }

    /// A new list, open for recording on one of this thread's allocators.
    #[track_caller]
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.counted_list(true)
    }

    /// A new list, closed and on no allocator, as one given back is
    /// ([`HostList::release`]): [`HostList::reset`] opens it.
    #[track_caller]
    pub(crate) fn new_closed_list(&self) -> windows::core::Result<HostList> {
        self.counted_list(false)
    }

    #[track_caller]
    pub(super) fn counted_list(&self, open: bool) -> windows::core::Result<HostList> {
        crate::made::at("host list", 0);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list(open);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list of their own, for the card copies'
    /// lists ([`CardWork`], [`RelayFetch`]): sent and waited for on threads
    /// of their own, they keep their allocators.
    #[track_caller]
    pub(super) fn own_pair(&self) -> Option<Prelude> {
        crate::made::at("allocator and list", 0);
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = again_on_oom(|| unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )?;
                list.Close()?;
                Ok((allocator, list))
            })()
        });
        match made {
            Ok(pair) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: no allocator and list");
                None
            }
        }
    }

    /// A closed list of `kind` (`crate::allocators`) on no allocator, for a
    /// list of ours opened on the allocators of the thread that records it
    /// (preludes, lists behind, the sends ahead of a submission).
    #[track_caller]
    pub(super) fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        crate::made::at(
            if kind == crate::allocators::COPY {
                "copy list"
            } else {
                "list"
            },
            0,
        );
        match crate::allocators::closed_list(kind, &self.device) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "host lists: no list of our own");
                None
            }
        }
    }

    /// [`Host::closed_list`] for a host list's prelude or list behind,
    /// counted as a prelude ([`LISTS`]).
    #[track_caller]
    pub(super) fn prelude_list(&self) -> Option<ID3D12GraphicsCommandList> {
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        self.closed_list(crate::allocators::DIRECT)
    }

    /// A host list, open on one of this thread's allocators or closed on
    /// none.
    pub(super) fn make_list(&self, open: bool) -> windows::core::Result<HostList> {
        let _zone = luna_tracy::zone!("host list made");
        let (lease, list) = if open {
            let (lease, list) = crate::allocators::create(crate::allocators::DIRECT, &self.device)?;
            (Some(lease), list)
        } else {
            (
                None,
                crate::allocators::closed_list(crate::allocators::DIRECT, &self.device)?,
            )
        };
        {
            let prelude = OnceLock::new();
            #[cfg(feature = "diagnostics")]
            crate::passes::watch(&list);
            let list_base = list.cast::<ID3D12CommandList>()?;
            let list7 = list.cast::<ID3D12GraphicsCommandList7>()?;
            let has_lease = lease.is_some();
            Ok(HostList {
                list,
                list_base,
                list7,
                deferred: Mutex::default(),
                held_lately: Default::default(),
                scratch: Mutex::default(),
                named: Mutex::default(),
                entries: Mutex::default(),
                away: Mutex::default(),
                has_away: std::sync::atomic::AtomicBool::new(false),
                has_barrier: std::sync::atomic::AtomicBool::new(false),
                discarded: std::sync::atomic::AtomicBool::new(false),
                entered_pooled_unsynced: std::sync::atomic::AtomicBool::new(false),
                entered_pooled: Mutex::default(),
                heap_stamp: std::sync::atomic::AtomicU64::new(0),
                title: false,
                dirty: std::sync::atomic::AtomicBool::new(has_lease),
                twins: Mutex::default(),
                pass_state: std::sync::atomic::AtomicBool::new(false),
                uses_changed: std::sync::atomic::AtomicU64::new(0),
                texture_writes: std::sync::atomic::AtomicU64::new(0),
                prelude,
                behind: OnceLock::new(),
                leases: Mutex::new([lease, None, None]),
                has_list_lease: std::sync::atomic::AtomicBool::new(has_lease),
                pipelines: Mutex::default(),
                budget: Mutex::default(),
                indirect_args: Mutex::default(),
                card_constants: Mutex::default(),
                card_reads: Mutex::default(),
                rt_read: std::sync::atomic::AtomicBool::new(false),
                rt_write: std::sync::atomic::AtomicBool::new(false),
                repeat: std::sync::atomic::AtomicU8::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                card_fills: Mutex::default(),
                card_declared: Mutex::default(),
                card_closed: Mutex::default(),
                id: std::sync::atomic::AtomicU64::new(fresh_id()),
                refresh_epoch: std::sync::atomic::AtomicU64::new(0),
                _alive: Counted::new(),
                queries: crate::query::OnList::default(),
                zones: crate::cardzones::OnList::default(),
                notes: Mutex::default(),
                pix_depth: std::sync::atomic::AtomicU32::new(0),
                sparse_flags: std::sync::atomic::AtomicU16::new(0),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                barrier_marks: Mutex::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    pub(super) fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: plain fences on our device.
                let fence = || {
                    unsafe {
                        self.device
                            .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                    }
                    .ok()
                };
                let now = std::time::Instant::now();
                let held_watched =
                    cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG);
                Some(CardClock {
                    fences: [fence()?, fence()?],
                    host: self.fences.clone(),
                    held_watched,
                    next_sent: [
                        std::sync::atomic::AtomicU64::new(0),
                        std::sync::atomic::AtomicU64::new(0),
                    ],
                    state: Mutex::new(ClockState {
                        sent: [0; 2],
                        idle: [Some(now); 2],
                        none: None,
                        waits: Default::default(),
                        held: [None; 2],
                        both: None,
                    }),
                    sent: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                    waits: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                let name = format!("larp-card-clock-{}", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new()
                    .name(name)
                    .spawn(move || card_clock_watch(clock, queue))
                {
                    tracing::warn!(error = %e, "card's clock: no thread; its idle times stay 0");
                }
                if clock.held_watched {
                    let name = format!("larp-card-clock-{}-held", crate::queues::name(queue));
                    if let Err(e) = std::thread::Builder::new()
                        .name(name)
                        .spawn(move || card_clock_held(clock, queue))
                    {
                        tracing::warn!(error = %e, "card's clock: no thread; its held times stay 0");
                    }
                }
            }
        });
        Some(clock)
    }

    /// A list for the sends ahead of a submission ([`Host::small_send`]
    /// and the others), open on one of this thread's allocators: one whose
    /// submission has finished, or a new one. [`keep_small`] keeps it once
    /// it is closed and sent.
    pub(crate) fn small_list(&self) -> Option<Small> {
        let finished = FINISHED.load(Ordering::Acquire);
        let (kept, mut dropped_leases, dropped_held) = {
            let mut pool = SMALL_LISTS.lock_or_poison();
            take_finished_small(&mut pool, finished)
        };
        if !dropped_held.is_empty() {
            let held_bytes = held_shadow_bytes(&dropped_held, |s| s.span().1);
            crate::host::reap_now(held_bytes, dropped_held);
        }
        let Some(list) = (match kept {
            Some(list) => Some(list),
            None => self.closed_list(crate::allocators::DIRECT),
        }) else {
            if !dropped_leases.is_empty() {
                crate::host::reap_now(0, dropped_leases);
            }
            return None;
        };
        let opened = crate::submitzones::host(|| {
            crate::allocators::open_reusing(crate::allocators::DIRECT, &list, &mut dropped_leases)
        });
        if !dropped_leases.is_empty() {
            crate::host::reap_now(0, dropped_leases);
        }
        match opened {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "submissions: a list sent ahead of one did not open");
                None
            }
        }
    }

    /// A list of ours with the title's wait for earlier work as
    /// `crate::barriers::sync_wait` records it, for a title list submitted
    /// again with no reset since ([`Repeat`]): one of the small lists, kept
    /// until submission `number` has finished, so that no list is sent
    /// again while it may be on the card. `None` where no list could be
    /// had, the wait not be recorded or the list not be closed.
    pub(super) fn sync_list(&self, number: u64) -> Option<ID3D12CommandList> {
        let (lease, list) = self.small_list()?;
        crate::cardzones::layer(
            &list,
            false,
            "layer: title's waits for earlier work, recorded again",
        );
        let recorded = crate::barriers::sync_on(&list).is_ok();
        // (A list not sent is not closed for the card's times: they are
        // not read.)
        if recorded {
            crate::cardzones::layer_close(&list);
        }
        // SAFETY: an open list of ours; closed also where nothing was
        // recorded, as a list kept is.
        let closed = unsafe { list.Close() }.is_ok();
        let out = if recorded && closed {
            list.cast().ok()
        } else {
            None
        };
        // Pooled for reuse only where the Close above succeeded, on
        // that alone: a list whose Close failed is let go with its
        // lease rather than handed to the next opener to Reset.
        if closed {
            keep_small(number, (lease, list), Vec::new());
        }
        out
    }

    /// Ahead of submission `number`'s lists, and of the card's other copies
    /// ([`Host::card_before`]): the bytes of taken buffers of the
    /// write-combined heap and of buffer objects waiting to go up to their
    /// copies (`crate::shadow::owned_sends`, `crate::wcheap`,
    /// `crate::bufobj`).
    ///
    /// Buffer objects' and taken buffers' go to the copy queue
    /// ([`Host::copy_send`]), in the order they were taken, and order
    /// neither host queue: every host submission from this one on goes
    /// behind them ([`Host::behind_copies`]). Each was taken at the title's
    /// event for its bytes (a write lock's close, initial data, a use under
    /// an open lock), into a buffer of its own in the card's memory. On the
    /// console a CPU write there is seen by all GPU work that has not run, so
    /// the title itself keeps lists still to run from depending on those
    /// bytes as they were: a buffer object no shader writes (it leaves the
    /// class otherwise), and a taken ring member is written by the CPU again
    /// only once the lists of its last use are behind the title's latency
    /// limit, their async work joined to the graphics queue.
    /// Nothing the layer's own work in a list does reads or writes
    /// these copies (their shader writes are not declared, compared or
    /// copied back).
    ///
    /// A readback object's (`crate::copyback`) stays on the graphics queue
    /// behind every compute flight the card may still run: the layer copies
    /// it back behind its writers, and no rule of the title's read so far
    /// orders a CPU write into it against that.
    /// Unified path: drains disjoint `pieces_send`, `small_send` (non-readback),
    /// and `heapfeed` copies into a single `copy_send_refs` submission on the
    /// COPY queue with zero per-copy COM clones and batched retirement. Returns
    /// any readback-object uploads (`owned`) for the caller to submit on the
    /// GRAPHICS queue in their original position after `texture_send`
    /// ([`Host::send_readback_owned`]).
    pub(super) fn small_and_heap_send(&self, number: u64) -> Vec<crate::shadow::OwnedSend> {
        let _zone = luna_tracy::zone!("small_and_heap_send");
        let zeros = crate::ownedslab::take_zeros();
        let pieces = crate::pieces::take(number);
        let owned_all = if crate::shadow::owned_sends_waiting() {
            crate::shadow::owned_sends(number)
        } else {
            Vec::new()
        };
        let (owned, up): (Vec<_>, Vec<_>) = owned_all
            .into_iter()
            .partition(|send| send.copy.readback().is_some());
        let heap = if crate::heapfeed::queued() {
            crate::submitzones::to(crate::submitzones::Place::HeapFeedSend);
            let h = crate::heapfeed::take_for_send(number);
            crate::submitzones::to(crate::submitzones::Place::SmallSend);
            h
        } else {
            None
        };
        let zero_count = zeros.as_ref().map_or(0, |(_, items)| items.len());
        let up_copies: usize = up.iter().map(|send| send.spans.copy_count()).sum();
        let total =
            zero_count + pieces.len() + up_copies + heap.as_ref().map_or(0, |(q, _)| q.len());
        if total > 0 {
            if !pieces.is_empty() {
                crate::sparse::send(self);
                self.copies_behind_tiles();
            }
            let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(total);
            if let Some((zero_src, ref zero_items)) = zeros {
                for (dst, at, len) in zero_items {
                    copies.push(CopyRef {
                        class: CopyClass::Taken,
                        to: dst,
                        from: zero_src,
                        offset: 0,
                        at: *at,
                        len: *len,
                    });
                }
            }
            for c in &pieces {
                copies.push(CopyRef {
                    class: c.class,
                    to: &c.to,
                    from: &c.from,
                    offset: c.offset,
                    at: c.at,
                    len: c.len,
                });
            }
            for send in &up {
                let class = if send.copy.uploaded() {
                    CopyClass::Object
                } else {
                    CopyClass::Taken
                };
                send.spans.for_each(|at, offset, len| {
                    copies.push(CopyRef {
                        class,
                        to: &send.copy.buffer,
                        from: &send.upload,
                        offset,
                        at,
                        len,
                    });
                });
            }
            if let Some((ref queued, ref buffer)) = heap {
                for q in queued {
                    copies.push(CopyRef {
                        class: CopyClass::Heap,
                        to: buffer,
                        from: &q.buffer,
                        offset: q.offset,
                        at: q.at,
                        len: q.len,
                    });
                }
            }
            self.copy_send_refs(number, &copies);
            drop(copies);
            if !pieces.is_empty() {
                crate::pieces::sent(&pieces);
            }
            let mut retired_bytes: usize = 0;
            let mut retired_up: Vec<ID3D12Resource> = Vec::new();
            for c in pieces {
                if c.arena.is_none() {
                    retired_bytes = retired_bytes.saturating_add(c.len as usize);
                    retired_up.push(c.from);
                }
                retired_up.push(c.to);
            }
            if let Some((_, zero_items)) = zeros {
                for (dst, ..) in zero_items {
                    retired_up.push(dst);
                }
            }
            let mut retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> =
                Vec::with_capacity(up.len());
            for send in up {
                if send.own_buffer() {
                    retired_bytes = retired_bytes.saturating_add(send.spans.total_len() as usize);
                    retired_up.push(send.upload);
                }
                retired_shadows.push(send.copy);
            }
            if let Some((queued, _buffer)) = heap {
                for q in queued {
                    if q.arena.is_none() {
                        retired_bytes = retired_bytes.saturating_add(q.len as usize);
                        retired_up.push(q.buffer);
                    }
                }
            }
            if !retired_up.is_empty() || !retired_shadows.is_empty() {
                retire_release(retired_bytes, (retired_up, retired_shadows));
            }
        }
        owned
    }

    /// Closes an internal graphics-queue command list and either appends it to
    /// `prefix` (so [`Host::flush_graphics_prefix`] batches all internal prefix
    /// uploads into one `ExecuteCommandLists` call ahead of `sparse::send`,
    /// `card_before`, and `sends_signal`) or executes it immediately when
    /// `prefix` is `None`.
    pub(crate) fn finish_graphics_list(
        &self,
        list: &ID3D12GraphicsCommandList,
        prefix: Option<&mut Vec<Option<ID3D12CommandList>>>,
    ) -> windows::core::Result<()> {
        crate::cardzones::layer_close(list);
        // SAFETY: `list` is open on this thread's allocator.
        let closed: ID3D12CommandList = unsafe {
            crate::submitzones::host(|| -> windows::core::Result<ID3D12CommandList> {
                list.Close()?;
                list.cast()
            })?
        };
        match prefix {
            Some(out) => out.push(Some(closed)),
            None => {
                let clock_val = crate::submitzones::host(|| {
                    // SAFETY: `closed` is a closed direct command list.
                    self.with_queue(crate::queues::GRAPHICS, |q| unsafe {
                        q.ExecuteCommandLists(&[Some(closed)]);
                        self.signal_card_clock_locked(crate::queues::GRAPHICS, q)
                    })
                });
                self.finish_card_sent(crate::queues::GRAPHICS, clock_val);
            }
        }
        Ok(())
    }

    /// Executes any buffered internal graphics-queue prefix lists ahead
    /// of `sparse::send`, `card_before`, and `sends_signal`, preserving
    /// async compute overlap (`sends_at`): one batched call under one
    /// lock hold. (Per-list calls were for a bracket back to `UNDEFINED`
    /// in one prefix list being followed by an access in the next within
    /// one scope; `around()` no longer brackets back to `UNDEFINED` —
    /// back to `COMMON` — and no prefix source targets `UNDEFINED`, so
    /// the batch is safe again, as it was before fe1e13dd.)
    pub(super) fn flush_graphics_prefix(&self, prefix: &mut Vec<Option<ID3D12CommandList>>) {
        if prefix.is_empty() {
            return;
        }
        let lists = std::mem::take(prefix);
        let clock_val = crate::submitzones::host(|| {
            // SAFETY: every element is a closed direct command list on GRAPHICS.
            self.with_queue(crate::queues::GRAPHICS, |q| unsafe {
                q.ExecuteCommandLists(&lists);
                self.signal_card_clock_locked(crate::queues::GRAPHICS, q)
            })
        });
        self.finish_card_sent(crate::queues::GRAPHICS, clock_val);
    }
}
