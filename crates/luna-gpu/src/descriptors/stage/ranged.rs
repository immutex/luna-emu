use super::counts::*;
use super::live::*;
use super::shared::*;
use super::table::*;
use super::*;

/// The ranges of the kept views that have one, for [`changed`]: by the
/// view's id (`K`, whose default is its least value) what is kept with it
/// and the range, and by the bit length of the range's size the (start, id)
/// pairs in order, so a change looks in each size only at the starts that
/// can reach it.
pub(super) struct Ranged<K, T> {
    pub(super) by_id: HashMap<K, (T, u64, u64), BuildHasherDefault<KeyHasher>>,
    pub(super) by_start: Vec<BTreeSet<(u64, K)>>,
    /// Per class, the blocks of 2^class bytes a range of the class touches
    /// (two at most: it is shorter than a block), each with the number of
    /// ranges that touch it. A change that touches none of them meets no
    /// range of the class, and the class's starts are not searched for it:
    /// most changes meet nothing, and a search of every class at each was
    /// what a change cost.
    pub(super) near: HashMap<(usize, u64), u32, BuildHasherDefault<KeyHasher>>,
}

impl<K, T> Default for Ranged<K, T> {
    fn default() -> Self {
        Ranged {
            by_id: HashMap::default(),
            by_start: Vec::new(),
            near: HashMap::default(),
        }
    }
}

impl<K: Copy + Ord + std::hash::Hash + Default, T> Ranged<K, T> {
    /// A range of this class is shorter than 2^class bytes.
    pub(super) fn class(from: u64, to: u64) -> usize {
        (u64::BITS - to.saturating_sub(from).max(1).leading_zeros()) as usize
    }

    /// The first and the last of `class`'s blocks that `[from, to)` touches.
    pub(super) fn blocks(class: usize, from: u64, to: u64) -> (u64, u64) {
        let block = |at: u64| at.checked_shr(class as u32).unwrap_or(0);
        (block(from), block(to.saturating_sub(1).max(from)))
    }

    /// What was kept with `id` before, if it had a range.
    pub(super) fn insert(&mut self, id: K, with: T, from: u64, to: u64) -> Option<T> {
        let was = self.remove(id);
        let class = Self::class(from, to);
        if self.by_start.len() <= class {
            self.by_start.resize_with(class + 1, BTreeSet::new);
        }
        self.by_start[class].insert((from, id));
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            *self.near.entry((class, block)).or_default() += 1;
        }
        self.by_id.insert(id, (with, from, to));
        was
    }

    /// What was kept with `id`, if it had a range.
    pub(super) fn remove(&mut self, id: K) -> Option<T> {
        let (with, from, to) = self.by_id.remove(&id)?;
        let class = Self::class(from, to);
        self.by_start[class].remove(&(from, id));
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            if let Some(n) = self.near.get_mut(&(class, block)) {
                *n -= 1;
                if *n == 0 {
                    self.near.remove(&(class, block));
                }
            }
        }
        Some(with)
    }

    /// `f` for the ids whose range meets `[start, end)`, with what is kept
    /// with them; the number of ids looked at, and of classes searched.
    pub(super) fn meeting(&self, start: u64, end: u64, mut f: impl FnMut(K, &T)) -> (u64, u64) {
        /// A change over more of a class's blocks than this is not asked
        /// block by block: the class's starts are searched.
        const FEW: u64 = 4;
        let (mut looked, mut searched) = (0, 0);
        for (class, starts) in self.by_start.iter().enumerate() {
            if starts.is_empty() {
                continue;
            }
            // (A range that meets the change shares an address with it, so
            // a block of the class: one counted in `near`.)
            let (first, last) = Self::blocks(class, start, end);
            if last - first < FEW
                && (first..=last).all(|block| !self.near.contains_key(&(class, block)))
            {
                continue;
            }
            searched += 1;
            let reach = 1u64.checked_shl(class as u32).map_or(u64::MAX, |b| b - 1);
            for &(_, id) in
                starts.range((start.saturating_sub(reach), K::default())..(end, K::default()))
            {
                looked += 1;
                if let Some((with, _, to)) = self.by_id.get(&id)
                    && start < *to
                {
                    f(id, with);
                }
            }
        }
        (looked, searched)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn len(&self) -> usize {
        self.by_id.len()
    }
}
/// The table's kept views with a range: by entry index, with the generation
/// the view answers.
pub(super) static RANGED: Mutex<Option<Ranged<u32, u32>>> = Mutex::new(None);
/// The same of [`PLACED_TABLE`]'s.
pub(super) static RANGED_ENTRIES: Mutex<Option<Ranged<u32, u32>>> = Mutex::new(None);

/// Which records name which entries of [`PLACED_TABLE`].
#[derive(Default)]
pub(super) struct Named {
    /// By the record's words (generation above, `i` below): the entry and
    /// the generation it was given out at.
    pub(super) by_record: Map<(u32, u32)>,
    /// By the address the view names (a mip handle's value, for a view of
    /// one): the entries given out there, with their records' words.
    pub(super) by_place: std::collections::BTreeMap<u64, Vec<(u32, u64)>>,
    pub(super) free: Vec<u32>,
    /// Entries never given out start here.
    pub(super) next: u32,
}
pub(super) static NAMED: Mutex<Option<Named>> = Mutex::new(None);

/// The entry of [`PLACED_TABLE`] for the record words `key` of a view of
/// what lies at `place` (a placed texture, a mip handle, a piece of a
/// streamed buffer), given now if the record has none: its number and
/// generation. Called at the title's write of the
/// view; none when the table is full.
pub(super) fn named(key: u64, place: u64) -> Option<(u32, u32)> {
    let mut named = NAMED.lock_or_poison();
    let named = named.get_or_insert_with(Named::default);
    if let Some(&found) = named.by_record.get(&key) {
        count(N::NamedAgain);
        return Some(found);
    }
    let i = match named.free.pop() {
        Some(i) => i,
        None => {
            let i = named.next;
            PLACED_TABLE.entry(i)?;
            named.next += 1;
            i
        }
    };
    let e = PLACED_TABLE.entry(i)?;
    // (Moved under this lock alone, here and in [`left`]: 1 at the first.)
    let generation = e.generation.load(Acquire).max(1);
    e.generation.store(generation, Release);
    named.by_record.insert(key, (i, generation));
    named.by_place.entry(place).or_default().push((i, key));
    count(N::Named);
    Some((i, generation))
}

/// What lay in `[start, end)` lies there no more (`crate::texevents`: the
/// registry's entries there removed, a mip handle released;
/// `crate::pieces`: a piece released): the entries of [`PLACED_TABLE`]
/// given out for views that begin there end. Their numbers are given
/// out again at another generation, so a record that still carries one
/// finds it ended and names its view by its words ([`take_placed`]). Takes
/// no lock a making holds: the view an entry holds goes at the next
/// [`sweep`], or when the entry's next view is made.
pub(crate) fn left(start: u64, end: u64) {
    let mut named = NAMED.lock_or_poison();
    let Some(named) = named.as_mut() else { return };
    let places: Vec<u64> = named
        .by_place
        .range(start..end)
        .map(|(place, _)| *place)
        .collect();
    for place in places {
        for (i, key) in named.by_place.remove(&place).unwrap_or_default() {
            named.by_record.remove(&key);
            if let Some(e) = PLACED_TABLE.made(i) {
                // The generation first: a making that stores its view after
                // this looks at it again and clears what it stored
                // ([`take_entry`]).
                let generation = e.generation.load(Acquire);
                e.generation.store(
                    if generation >= super::super::GENERATIONS {
                        1
                    } else {
                        generation + 1
                    },
                    Release,
                );
                if e.key.swap(0, AcqRel) != 0 {
                    moved_now();
                }
            }
            named.free.push(i);
            count(N::NamedEnded);
        }
    }
}
