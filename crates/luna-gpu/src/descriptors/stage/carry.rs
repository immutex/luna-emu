use super::carried::*;
use super::consts::*;
use super::counts::*;
use super::heap::*;
use super::mine::*;
use super::ranged::*;
use super::shared::*;
use super::sweep::*;
use super::*;

/// At the title's making of `view`, a placed view whose record words are
/// `i`, `generation`: a view of per-frame memory (a placed buffer view
/// whose memory lies in the graphics heap) is made now, by the calling
/// thread, in a slot of its set, unless it reads bytes of the fed heap,
/// of which none is made ([`bytes_words`]); the words its record carries
/// for either ([`super::super::Record::carried`]). A
/// shader view of a placed texture or of a mip handle, and a view of a
/// piece of a streamed buffer (`crate::pieces`), is given its entry of
/// [`PLACED_TABLE`], and its record carries that ([`named`]; its host view
/// is made at its first use). Zero words for any other view, or one not
/// made (no staging region yet, no slot free, refused).
pub(crate) fn carry(view: &View, i: u32, generation: u32) -> [u32; 5] {
    let View::Placed(unordered, resource, desc) = view else {
        return [0; 5];
    };
    let entry = |place: u64| {
        let r = Record {
            i,
            generation,
            carried: [0; 5],
        };
        match named(u64::from(generation) << 32 | u64::from(i), place) {
            Some((entry, at)) => entry_words(&r, entry, at),
            None => [0; 5],
        }
    };
    if resource[0] != BUFFER {
        let kind = generation >> KIND_SHIFT;
        return match range(view).filter(|_| !*unordered && (kind == PLACED || kind == MIP)) {
            Some((place, _)) => entry(place),
            None => [0; 5],
        };
    }
    if generation >> KIND_SHIFT != PLACED {
        return [0; 5];
    }
    let Some(range) = range(view) else {
        return [0; 5];
    };
    // A view of a piece: the piece's release ends it (`crate::pieces`).
    if crate::pieces::holds(range.0, 1) {
        count(N::NamedPieces);
        return entry(range.0);
    }
    // A view of bytes of the fed heap: the record carries where they lie,
    // and no view of them is made here.
    let way = if *unordered {
        Way::Unordered
    } else {
        match super::super::host::fed_bytes(resource, desc) {
            Ok((at, len)) => {
                ways::add(Way::Bytes);
                return bytes_words(
                    &Record {
                        i,
                        generation,
                        carried: [0; 5],
                    },
                    at,
                    len,
                );
            }
            Err(super::super::host::NotFed::Typed) => Way::Typed,
            Err(super::super::host::NotFed::Outside) => Way::Outside,
        }
    };
    ways::add(way);
    let Some(heap) = heap() else { return [0; 5] };
    with_mine(|m| {
        m.begin();
        if !within(&m.heap, range.0, range.1) {
            return [0; 5];
        }
        let Ok((framed, position)) = m.frame(heap, view.clone(), range) else {
            return [0; 5];
        };
        count(N::Carried);
        #[cfg(feature = "diagnostics")]
        count(N::CarriedClass + memory_class(&m.heap, range));
        let r = Record {
            i,
            generation,
            carried: [0; 5],
        };
        carried_words(
            &r,
            &Carried {
                index: framed.index,
                slot: framed.slot,
                serial: m.set.serial,
                position,
            },
        )
    })
}
