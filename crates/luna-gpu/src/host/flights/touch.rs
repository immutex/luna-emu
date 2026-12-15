use super::*;

/// What a flight's lists touch: materialized eagerly when the other queue has
/// flights in the air, or deferred until a cross-queue check actually inspects it.
pub(crate) enum FlightTouch {
    Ready(Box<Touch>),
    Pending {
        noted: PreludeNotes,
        from: u64,
        built: std::sync::OnceLock<Box<Touch>>,
    },
}

impl FlightTouch {
    pub(crate) fn get_or_build(&self, build: impl FnOnce(&PreludeNotes, u64) -> Touch) -> &Touch {
        match self {
            FlightTouch::Ready(t) => t,
            FlightTouch::Pending { noted, from, built } => {
                built.get_or_init(|| Box::new(build(noted, *from)))
            }
        }
    }
}

/// What a submission's own work beside the title's commands did, for the
/// order between the host queues: the title textures its copies of
/// textures read back (`crate::copyback::behind`) took to a copy layout
/// and back (by host copy), and the host copies its fills on the card
/// read.
#[derive(Default)]
pub(crate) struct PreludeNotes {
    pub(crate) moves: Vec<usize>,
    pub(crate) read: Vec<usize>,
}

/// A texture as a submission uses it ([`Touch`]).
#[derive(Clone, Copy)]
pub(crate) struct TexUse {
    /// A list writes it ([`Named`]'s); else the lists only read it or
    /// state its layout.
    pub(crate) write: bool,
    /// The layer takes it to a copy layout and back behind the lists, for
    /// the copy of a texture read back (`crate::copyback::behind`): the
    /// one layout change that is not the title's.
    pub(crate) bracket: bool,
}

/// What a submission's lists and the layer's work in them touch, as far as
/// the layer tracks it: the textures they name and those the layer takes
/// to a copy layout, the ranges of host copies they bring up to date
/// and those their shaders and card copies write, what the layer's copies
/// on the card read, the copies of memory the GPU owns they name, the
/// copies their compare in the card's memory reads, the copies their fills
/// on the card read. What shaders read through views they pick from a heap
/// by a computed index is not in it.
#[derive(Default)]
pub(crate) struct Touch {
    pub(crate) textures: FastMap<usize, TexUse>,
    /// By host copy (its pointer): title address ranges, sorted and joined.
    pub(crate) reads: FastMap<usize, Vec<(usize, usize)>>,
    pub(crate) writes: FastMap<usize, Vec<(usize, usize)>>,
    /// What the layer's copies on the card read ([`HostList::card_constants`],
    /// the card copies of [`refresh_late`]).
    pub(crate) steps: FastMap<usize, Vec<(usize, usize)>>,
    /// Copies of memory the GPU owns and buffer objects the lists name
    /// (read or written: not told apart).
    pub(crate) held: FastSet<usize>,
    /// The host copies the compare in the card's memory reads.
    pub(crate) card: FastSet<usize>,
    /// The host copies the fills of [`fill_late`] read in the preludes.
    pub(crate) fills: FastSet<usize>,
    /// Whether any list in this submission read or wrote host ray-tracing
    /// acceleration structures / positions pools.
    pub(crate) rt_read: bool,
    pub(crate) rt_write: bool,
    /// The value of its host queue's fence signalled last before its
    /// lists: its marks (the signals behind its groups,
    /// [`Host::send_groups`]) and its fence are above it, and no other
    /// signal of that queue lies between them ([`bracketed`]).
    pub(crate) from: u64,
}

impl Touch {
    /// Returns true if this flight touched the host texture identified by `key`.
    #[inline]
    pub(crate) fn touches_texture(&self, key: usize) -> bool {
        self.textures.contains_key(&key)
    }
    /// Of the lists `runs` of a submission, with its compare `card` and
    /// what its own work did, `noted`; `from`, its host queue's fence value
    /// signalled last before its lists.
    pub(crate) fn of(
        runs: &[&HostList],
        card: Option<&CardPlan>,
        noted: &PreludeNotes,
        from: u64,
    ) -> Touch {
        use std::sync::Arc;
        let mut t = Touch {
            from,
            ..Touch::default()
        };
        let add = |to: &mut FastMap<usize, Vec<(usize, usize)>>,
                   shadow: usize,
                   from: usize,
                   end: usize| {
            to.entry(shadow).or_default().push((from, end));
        };
        for list in runs {
            t.rt_read |= list.rt_read.load(Ordering::Relaxed);
            t.rt_write |= list.rt_write.load(Ordering::Relaxed);
            if list.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_NAMED != 0 {
                for (&key, n) in list.named.lock_or_poison().iter() {
                    t.textures
                        .entry(key)
                        .or_insert(TexUse {
                            write: false,
                            bracket: false,
                        })
                        .write |= n.write;
                }
            }
            {
                let deferred = list.deferred();
                for step in &deferred.copies {
                    match step {
                        Step::Refresh(shadow, address, len, _)
                        | Step::Exact(shadow, address, len, _) => add(
                            &mut t.reads,
                            Arc::as_ptr(shadow) as usize,
                            *address,
                            *address + *len,
                        ),
                        Step::GpuWrite(shadow, address, len) => add(
                            &mut t.writes,
                            Arc::as_ptr(shadow) as usize,
                            *address,
                            *address + *len,
                        ),
                        _ => {}
                    }
                }
                for &key in deferred.copies_held.keys() {
                    t.held.insert(key);
                }
            }
            let sparse = list.sparse_flags.load(Ordering::Relaxed);
            if sparse & LIST_SPARSE_CARD_DECLARED != 0 {
                for (shadow, address, len) in list.card_declared.lock_or_poison().iter() {
                    add(
                        &mut t.writes,
                        Arc::as_ptr(shadow) as usize,
                        *address,
                        *address + *len,
                    );
                }
            }
            if sparse & LIST_SPARSE_CARD_CLOSED != 0 {
                for (shadow, address, len, from) in list.card_closed.lock_or_poison().iter() {
                    add(
                        &mut t.writes,
                        Arc::as_ptr(shadow) as usize,
                        *address,
                        *address + *len,
                    );
                    add(
                        &mut t.steps,
                        Arc::as_ptr(from) as usize,
                        *address,
                        *address + *len,
                    );
                }
            }
            if sparse & LIST_SPARSE_CARD_READS != 0 {
                for &(shadow, from, end) in list.card_reads.lock_or_poison().iter() {
                    add(&mut t.steps, shadow, from, end);
                }
            }
        }
        // The layer's own: a texture taken to a copy layout and back.
        for &key in &noted.moves {
            t.textures
                .entry(key)
                .or_insert(TexUse {
                    write: false,
                    bracket: false,
                })
                .bracket = true;
        }
        t.fills.extend(noted.read.iter().copied());
        if let Some(plan) = card {
            t.card
                .extend(plan.ranges.iter().map(|r| Arc::as_ptr(&r.shadow) as usize));
        }
        for ranges in t
            .reads
            .values_mut()
            .chain(t.writes.values_mut())
            .chain(t.steps.values_mut())
        {
            *ranges = crate::shadow::joined(std::mem::take(ranges));
        }
        t
    }

    /// Whether the submission names host copy `shadow` at all.
    pub(crate) fn names(&self, shadow: usize) -> bool {
        self.held.contains(&shadow)
            || self.reads.contains_key(&shadow)
            || self.writes.contains_key(&shadow)
            || self.steps.contains_key(&shadow)
            || self.card.contains(&shadow)
            || self.fills.contains(&shadow)
    }
}
