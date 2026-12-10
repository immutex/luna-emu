use super::counts::*;
use super::detile::*;
use super::notes::*;
use super::records::*;
use super::trim::*;
use super::types::*;
use super::*;

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not been detiled for it.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

// ---------------------------------------------------------------------------
// Kept textures (module comment).

/// Frames after a drop when its bytes are taken to be free space of the
/// heaps by the allocator's own count: the slots that showed the texture keep it for up to
/// `crate::texevents`' two frames of linger, and its memory goes when the
/// submissions running at the drop have finished (`crate::host::retire`).
pub(super) const GOING_FRAMES: u64 = 3;

/// How many of the last dropped names [`Dropped`] remembers: at the long
/// play run's worst churn (270,000 drops a minute) about half a minute of
/// drops, at its usual (30,000) about four minutes. 12-byte names: a few MB.
pub(super) const DROPPED_REMEMBERED: usize = 1 << 17;

/// The names of the last [`DROPPED_REMEMBERED`] kept textures dropped, to
/// tell a texture made again after its drop from one made the first time
/// (`crate::cardmem::MADE_AGAIN`). A name found is forgotten (counted once
/// per drop).
#[derive(Default)]
pub(super) struct Dropped {
    /// By name, the number of its last drop.
    pub(super) at: HashMap<Name, u64>,
    /// The drops in order, oldest first (a name taken since is still here
    /// until it is the oldest).
    pub(super) order: VecDeque<(u64, Name)>,
    pub(super) count: u64,
}

impl Dropped {
    pub(super) fn push(&mut self, name: Name) {
        self.count += 1;
        self.at.insert(name, self.count);
        self.order.push_back((self.count, name));
        while self.order.len() > DROPPED_REMEMBERED {
            let Some((count, old)) = self.order.pop_front() else {
                break;
            };
            if self.at.get(&old) == Some(&count) {
                self.at.remove(&old);
            }
        }
    }

    /// Whether `name` was among the last drops (then forgotten).
    pub(super) fn take(&mut self, name: Name) -> bool {
        self.at.remove(&name).is_some()
    }
}

/// Drops kept textures with `drop` (their bytes; none: nothing kept) until
/// `free` is `asked`: whether it got there.
pub(super) fn make_free(mut free: u64, asked: u64, mut drop: impl FnMut() -> Option<u64>) -> bool {
    while free < asked {
        let Some(bytes) = drop() else { return false };
        free += bytes;
    }
    true
}

/// A texture of the store.
pub(super) struct Stored {
    pub(super) hosted: Arc<Hosted>,
    /// The description it is of: a name found with another is not taken.
    pub(super) key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since` in [`Store::kept`], of `bytes`.
    pub(super) users: u32,
    pub(super) since: u64,
    pub(super) bytes: u64,
    /// With [`kept_check`]: its pieces' hashes.
    pub(super) hashes: Option<Arc<Hashes>>,
}

/// Every complete mip texture on the card by its name (module comment,
/// "Kept textures"). Under the handles' lock.
#[derive(Default)]
pub(super) struct Store {
    pub(super) by_name: HashMap<Name, Stored>,
    /// The kept side, least recently kept first: by when, the name.
    pub(super) kept: BTreeMap<u64, Name>,
    pub(super) tick: u64,
    pub(super) kept_bytes: u64,
    /// Bytes dropped that the system may count still: submissions started
    /// and the frame at the drop, the bytes.
    pub(super) going: VecDeque<(u64, u64, u64)>,
    /// The frame of the last look at the card's memory ([`Store::trim`]).
    pub(super) looked: Option<u64>,
    /// The kept-side ceiling at that look (zero without a budget).
    pub(super) limit: u64,
    /// The names dropped last ([`Dropped`]).
    pub(super) dropped: Dropped,
}

impl Store {
    /// The texture of `name` for a change of a handle of description `key`
    /// (texinfo `texinfo`, for the premise), now one of its users, with its
    /// hashes; none: not on the card (counted).
    pub(super) fn find(
        &mut self,
        name: Name,
        key: &[u32; 14],
        texinfo: usize,
    ) -> Option<(Arc<Hosted>, Option<Arc<Hashes>>)> {
        let Some(s) = self.by_name.get_mut(&name) else {
            add(NOT_FOUND, 1);
            crate::cardmem::add(crate::cardmem::NOT_FOUND, 1);
            if self.dropped.take(name) {
                crate::cardmem::add(crate::cardmem::MADE_AGAIN, 1);
            }
            return None;
        };
        if s.key != *key {
            let other = s.key;
            premise(KEPT_OTHER_DESC, || {
                format!(
                    "{name:?} (texinfo {texinfo:#x}) asked for with description {key:x?}; the store's is of {other:x?}"
                )
            });
            add(NOT_FOUND, 1);
            crate::cardmem::add(crate::cardmem::NOT_FOUND, 1);
            return None;
        }
        if s.hosted.unmade() {
            add(NOT_FOUND, 1);
            crate::cardmem::add(crate::cardmem::NOT_FOUND, 1);
            return None;
        }
        if s.users == 0 {
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(FROM_KEPT, 1);
            crate::cardmem::add(crate::cardmem::KEPT_FOUND, 1);
        } else {
            add(FROM_SHOWN, 1);
        }
        s.users += 1;
        Some((s.hosted.clone(), s.hashes.clone()))
    }

    /// `hosted`, a complete texture of `name` that a handle shows from now
    /// on, made by a change that was not found: the store's, with that
    /// handle its user, unless a texture of the name has users already (it
    /// was read again while another was on its way: shown, not indexed). A
    /// kept one of the name is dropped for it.
    pub(super) fn enter(
        &mut self,
        name: Name,
        key: [u32; 14],
        hosted: &Arc<Hosted>,
        hashes: Option<Arc<Hashes>>,
    ) -> bool {
        if let Some(s) = self.by_name.get(&name) {
            if s.users > 0 {
                add(NOT_INDEXED, 1);
                return false;
            }
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(SUPERSEDED, 1);
        }
        self.by_name.insert(
            name,
            Stored {
                hosted: hosted.clone(),
                key,
                users: 1,
                since: 0,
                bytes: 0,
                hashes,
            },
        );
        true
    }

    /// One user of `name`'s texture `hosted` lets it go (a handle released,
    /// another texture shown in its place, a found change discarded). With
    /// none left it is kept, if the host made it; else it leaves the store.
    pub(super) fn release(&mut self, name: Name, hosted: &Arc<Hosted>) {
        let Some(s) = self
            .by_name
            .get_mut(&name)
            .filter(|s| Arc::ptr_eq(&s.hosted, hosted))
        else {
            return;
        };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        let Some(bytes) = s.hosted.bytes() else {
            self.by_name.remove(&name);
            return;
        };
        self.tick += 1;
        (s.since, s.bytes) = (self.tick, bytes);
        self.kept.insert(self.tick, name);
        self.kept_bytes += bytes;
        add(KEPT_ENTERED, 1);
        self.trim();
    }

    /// Drops kept textures, least recently kept first, until the host
    /// textures' heaps have the free space the card's budget asks for
    /// (module comment, "The limit"; the bytes dropped whose textures may
    /// not have gone yet count as free). With no budget reported, nothing
    /// is kept. The card is queried once a frame. The ceiling is enforced
    /// at every keep because a frame can release tens of textures.
    pub(super) fn trim(&mut self) {
        if self.kept.is_empty() {
            return;
        }
        let frame = crate::frame::current();
        if self.looked == Some(frame) {
            self.trim_to_limit(frame);
            return;
        }
        self.looked = Some(frame);
        let finished = crate::host::finished();
        self.going
            .retain(|&(started, at, _)| finished < started || frame < at + GOING_FRAMES);
        let Some(f) = crate::cardmem::figures() else {
            premise(KEPT_NO_BUDGET, || {
                "the system reports no budget for the card's memory: nothing is kept, or up to LARP_KEPT_MIPS_MB if set"
                    .into()
            });
            self.limit = kept_limit(None, kept_cap());
            self.trim_to_limit(frame);
            return;
        };
        self.limit = kept_limit(Some(f.target()), kept_cap());
        self.trim_to_limit(frame);
        let going: u64 = self.going.iter().map(|g| g.2).sum();
        let asked = f.trim_asked(crate::cardmem::trim_capped());
        if asked == 0 {
            return;
        }
        let Some([heaps, taken]) = crate::texheap::bytes() else {
            return;
        };
        let free = heaps.saturating_sub(taken) + going;
        let floor = trim_floor(asked, f.reserve(), self.limit);
        let (goal, in_reach) = trim_goal(
            free,
            self.kept_bytes,
            asked,
            floor,
            crate::cardmem::trim_v2(),
        );
        if !in_reach {
            crate::cardmem::add(crate::cardmem::OUT_OF_REACH, 1);
        }
        if !make_free(free, goal, || self.drop_oldest(frame)) {
            crate::cardmem::add(crate::cardmem::TRIM_SHORT, 1);
        }
    }

    pub(super) fn trim_to_limit(&mut self, frame: u64) {
        while self.limit == 0 || self.kept_bytes > self.limit {
            if self.drop_oldest(frame).is_none() {
                break;
            }
        }
    }

    /// The least recently kept texture leaves the store (counted): its
    /// bytes, none with nothing kept.
    pub(super) fn drop_oldest(&mut self, frame: u64) -> Option<u64> {
        let (_, name) = self.kept.pop_first()?;
        let s = self.by_name.remove(&name)?;
        self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
        self.dropped.push(name);
        self.going
            .push_back((crate::host::started(), frame, s.bytes));
        add(DROPPED, 1);
        add(DROPPED_BYTES, s.bytes);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED, 1);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED_BYTES, s.bytes);
        Some(s.bytes)
    }
}
