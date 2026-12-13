use super::carried::*;
use super::heap::*;
use super::live::*;
use super::table::*;
use super::takekept::*;
use super::taken::*;
use super::*;

/// What a record's entry of a table's list is.
pub(crate) enum Got {
    /// A staged view.
    Staged(Taken),
    /// A view to make at a single slot of the list's (no staging slot).
    Direct(View),
    /// A view the host refused: a null view of its kind at a single slot.
    Refused(View),
    /// No view: the null slot.
    Gone,
    /// A view the list makes itself: a constant buffer view (its memory is
    /// the draw's own), or a sampler.
    Other(View),
}

/// The entry of a table's list for record `r` (no constant buffer view:
/// those are the draw's): its staged view, found or made now, for the list
/// `live`, which is live ([`Live::begin`]): what it gives stands until that
/// list ends. Nothing is taken for the list: no lock of what is found, no
/// reference count.
pub(crate) fn take(r: &Record, live: &Live) -> Got {
    debug_assert!(
        live.serial() != 0,
        "a staged view taken for a list not live"
    );
    match r.generation >> KIND_SHIFT {
        0 => take_kept(r.i, r.generation),
        PLACED => {
            if let Some(c) = carried(r)
                && let Some(taken) = take_carried(&c)
            {
                return Got::Staged(taken);
            }
            take_entry(r, true)
        }
        MIP => take_entry(r, true),
        _ => Got::Gone,
    }
}

/// The staged view record `r` names, if there is one now; none made. For
/// the list `live`, as [`take`]. A hit on a table entry (kind 0) notes
/// the use (touch on its `used`); a carried hit (a view of
/// per-frame memory in its set) notes none, as it has no `used` to note.
pub(crate) fn find(r: &Record, live: &Live) -> Option<Taken> {
    debug_assert!(
        live.serial() != 0,
        "a staged view found for a list not live"
    );
    match r.generation >> KIND_SHIFT {
        0 => {
            let e = entry_made(r.i)?;
            let kept = kept_answering(e, e.key.load(Acquire), r.generation, None)?;
            touch(&e.used, now());
            Some(Taken {
                shows: Shows::Kept(kept),
                found: Found::Table,
                made: false,
            })
        }
        PLACED | MIP => {
            if r.generation >> KIND_SHIFT == PLACED
                && let Some(taken) = carried(r).and_then(|c| take_carried(&c))
            {
                Some(taken)
            } else {
                match take_entry(r, false) {
                    Got::Staged(taken) => Some(taken),
                    _ => None,
                }
            }
        }
        _ => None,
    }
}

/// The view of per-frame memory in carried slot `c` of a record, whose
/// set had it at [`carried`]'s look. That look was a live list's: the slot
/// and the view there stay until the list ends ([`Live`]), so the view
/// found by the slot ([`Heap::framed`], stored before the owner) is the
/// set's.
pub(super) fn take_carried(c: &Carried) -> Option<Taken> {
    let heap = heap()?;
    let framed = heap.framed.get(c.slot as usize)?.load(Acquire).cast_const();
    (!framed.is_null() && live_ref(framed).slot == c.slot)
        .then(|| Taken::framed(framed, Found::Carried, false))
}
