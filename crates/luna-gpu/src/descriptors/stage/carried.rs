use super::heap::*;
use super::live::*;
use super::table::*;
use super::*;

/// What a record's slot is, found with no lookup: its heap slot, whether
/// it views a texture.
#[derive(Clone, Copy)]
pub(crate) struct Quick {
    pub(crate) index: u32,
    pub(crate) texture: bool,
    /// The slot was carried in the record (else the table answered).
    pub(crate) carried: bool,
}

/// The slot of the view record `r` names, if a kept view of the table
/// answers for it or it carries the slot of a view of per-frame memory
/// whose set still has it: one load each. (A bind whose list named the
/// slot already names it so; the first use in a list asks [`take`].)
pub(crate) fn quick(r: &Record) -> Option<Quick> {
    match r.generation >> KIND_SHIFT {
        0 => {
            let key = entry_made(r.i)?.key.load(Acquire);
            let flags = (key >> 32) as u32;
            answers(key, r.generation).then_some(Quick {
                index: key as u32,
                texture: flags & TEXTURE != 0,
                carried: false,
            })
        }
        PLACED | MIP => {
            if r.generation >> KIND_SHIFT == PLACED
                && let Some(c) = carried(r)
            {
                return Some(Quick {
                    index: c.index,
                    texture: false,
                    carried: true,
                });
            }
            let (i, generation) = carried_entry(r)?;
            let key = PLACED_TABLE.made(i)?.key.load(Acquire);
            let flags = (key >> 32) as u32;
            answers(key, generation).then_some(Quick {
                index: key as u32,
                texture: flags & TEXTURE != 0,
                carried: false,
            })
        }
        _ => None,
    }
}

/// A slot carried in a record ([`carry`]).
pub(super) struct Carried {
    pub(super) index: u32,
    pub(super) slot: u32,
    pub(super) serial: u64,
    /// Its view's place in the set (below [`FRAMED_MOST`]).
    pub(super) position: u32,
}

/// The words a record carries for a view of per-frame memory: its staging
/// slot, its set's serial (two words), its place in the set, and a check of
/// them all with the record's own.
pub(super) fn carried_words(r: &Record, c: &Carried) -> [u32; 5] {
    let words = [c.slot, c.serial as u32, (c.serial >> 32) as u32, c.position];
    let mut h = KeyHasher::default();
    h.write_u64(u64::from(r.generation) << 32 | u64::from(r.i));
    h.write_u64(u64::from(words[0]) | u64::from(words[1]) << 32);
    h.write_u64(u64::from(words[2]) | u64::from(words[3]) << 32);
    [
        words[0],
        words[1],
        words[2],
        words[3],
        (h.finish() >> 32) as u32 | 1,
    ]
}

/// The place a record carries for an entry of [`PLACED_TABLE`] in place of
/// a slot: the words before it are the entry's number and its generation.
/// Above a set's places.
pub(super) const ENTRY: u32 = 0xFFFF_FE00;

/// The words a record carries for entry `i` of [`PLACED_TABLE`] at
/// `generation`, in the form of [`carried_words`].
pub(super) fn entry_words(r: &Record, i: u32, generation: u32) -> [u32; 5] {
    carried_words(
        r,
        &Carried {
            index: 0,
            slot: i,
            serial: u64::from(generation),
            position: ENTRY,
        },
    )
}

/// The entry of [`PLACED_TABLE`] record `r` carries and its generation, if
/// it carries one.
pub(super) fn carried_entry(r: &Record) -> Option<(u32, u32)> {
    let [i, generation, hi, position, check] = r.carried;
    if check == 0 || position != ENTRY || hi != 0 {
        return None;
    }
    (entry_words(r, i, generation)[4] == check).then_some((i, generation))
}

/// The place a record carries for bytes of the fed heap in place of a
/// slot: the words before it are their length and their address.
pub(super) const BYTES: u32 = 0xFFFF_FD00;

/// The words a record carries for a view of the `len` bytes at `at` of the
/// fed heap (`super::super::host::fed_bytes`), in the form of [`carried_words`].
pub(super) fn bytes_words(r: &Record, at: u64, len: u32) -> [u32; 5] {
    carried_words(
        r,
        &Carried {
            index: 0,
            slot: len,
            serial: at,
            position: BYTES,
        },
    )
}

/// The bytes of the fed heap record `r` carries, their address and length,
/// if it carries any: a list names them by their place in the heap view
/// (`crate::draw`, `luna_shader::emit::BYTES_IN_HEAP`).
pub(crate) fn carried_bytes(r: &Record) -> Option<(u64, u32)> {
    let [len, lo, hi, position, check] = r.carried;
    if check == 0 || position != BYTES {
        return None;
    }
    let at = u64::from(lo) | u64::from(hi) << 32;
    (bytes_words(r, at, len)[4] == check).then_some((at, len))
}

/// The slot record `r` carries, if it carries one whose set has it still.
pub(super) fn carried(r: &Record) -> Option<Carried> {
    let [slot, lo, hi, position, check] = r.carried;
    if check == 0 || position == ENTRY || position == BYTES {
        return None;
    }
    let heap = heap()?;
    let c = Carried {
        index: heap.base.checked_add(slot)?,
        slot,
        serial: u64::from(lo) | u64::from(hi) << 32,
        position,
    };
    if carried_words(r, &c)[4] != check || c.serial == 0 {
        return None;
    }
    (heap.owner.get(slot as usize)?.load(Acquire) == c.serial).then_some(c)
}

/// Diagnostics: whether heap slot `index` is a slot of the sets' whose set
/// ended and which still waits with its view (its owner cleared by
/// [`FrameSet`]'s drop, its view not yet let go by [`Ended`]'s): it waits
/// until no list live at the end is live ([`retire`]), so a list live
/// since before reads the same view at it.
#[cfg(feature = "diagnostics")]
pub(crate) fn of_ended_set(index: u32) -> bool {
    let Some(heap) = heap() else { return false };
    let Some(slot) = index
        .checked_sub(heap.base)
        .map(|s| s as usize)
        .filter(|&s| s < heap.owner.len())
    else {
        return false;
    };
    heap.owner[slot].load(Acquire) == 0 && !heap.framed[slot].load(Acquire).is_null()
}
