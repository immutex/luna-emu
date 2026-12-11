//! Host views made once per record, for the lists of view slots a draw's
//! tables are read through (`crate::draw`, `table_lists`).
//!
//! The title makes a view once, when it makes the resource, and a draw
//! copies its 32-byte record into the draw's table. None of the making of
//! the record's host view depends on the draw: here a record's host view is
//! made once, in a slot of the staged region of the shader-visible view
//! heap made first ([`use_region`]), and a list names that slot itself.
//! The staged slot holds its host resource. A list takes no hold of the
//! staged views it names: a view that ends waits, its slot and its host
//! resource kept, until every list that could have named it has ended (the
//! order of lists, below).
//!
//! A staged view is the view [`super::host::make`] makes for its record
//! until one of these, which are all there is:
//! - the title releases the resource a table entry's view names
//!   ([`forgot`]): the entry's generation moves;
//! - the host copy a buffer view found by address stops being the answer
//!   for that address ([`changed`]: a title buffer registered or
//!   unregistered there, a taken copy let go, a window made).
//!   A window of memory outside buffers and a texture's host copy are let
//!   go only when nothing holds their host resource, and a staged view
//!   holds it: they do not change under one;
//! - with `crate::texevents` or `crate::formatviews` on, the texture a
//!   placed texture's view shows changes: its entry is made, replaced or
//!   removed at the title's events, or a texture object comes to lie or
//!   lies no more at its address ([`changed`] of the address, by
//!   `crate::texevents` and `crate::resource`).
//!
//! Each is told at its event, and the views it meets answer no more from
//! then on: a bind finds none and makes the view again, in another slot
//! (the old one ends, below, when it is let go). Nothing is checked at a
//! use.
//!
//! **The order of lists.** A draw state that names staged slots is *live*
//! ([`Live`]) from its first bind of tables through lists, with a serial of
//! a count that only grows, until its submission has run or it is reset or
//! dropped (`crate::draw`'s `State`: the title's list, with every host list
//! it was cut into). A staged view ends in one of these ways, which are all
//! there are: a kept view of a table's entry let go or replaced in its
//! entry ([`sweep`], a making); a view kept by address taken out of its map
//! (a change met it, [`sweep`]); a view made at a bind that a change met
//! while it was made (it was never put where another finds it); a set of
//! views of per-frame memory let go by its thread ([`FrameSet`]). Each first
//! makes the view answer no more (the entry's word cleared or replaced and
//! its place in the entry with it, the map's entry removed, the set's slots'
//! owners cleared), and only then reads the count as its stamp and waits
//! ([`retire`]); its slots go back and its host resources are let go when no
//! live list has a serial at or below the stamp. The serial is given and the
//! stamp read under one lock ([`ORDER`]): a list made live after the stamp
//! sees the view answer no more at its first look, and every list that may
//! have looked before is live with a serial at or below the stamp. So what a
//! live list found stands until it ends: a slot it named shows the same
//! view, and the view (its record, its resolved copy or texture) is read
//! through a plain reference, with no lock and no reference count taken for
//! the list ([`take`], [`find`]). A list that stays live holds back every view that
//! ends after it was made live (the report gives the age of the oldest).
//!
//! A view the title made of no resource (its own null views, shown where a
//! pass binds nothing) is staged as the host's null view of its kind.
//!
//! Views not staged, made at a single slot of the list's own: views whose
//! making is refused (they may be made later), and views when no staging
//! slot is free.
//!
//! **Views of resources** (records of a table entry, `super::Views`) are
//! kept in a table by the entry's index: one word answers the generation
//! it was made for and its slot ([`quick`]). A record's entry is locked
//! while its view is made, so it is made once.
//!
//! **Views of placed memory whose end the layer is told** are kept the
//! same way, in a table of their own ([`PLACED_TABLE`]): shader views of
//! placed textures and of mip handles, and views of the buffers of
//! streamed memory (`crate::pieces`: a view the title makes of a buffer
//! object placed in a streamed resource names the object's piece). Their
//! records name the view whole and have no index of `super::Views`; the
//! entry is given at the title's write of the view ([`carry`], [`named`])
//! and its number and generation ride in the record's carried words, which
//! the title's fills and copies take along. A record is not written again
//! when its view's slot changes (a change of what lies at the address, the
//! view let go as idle), so it cannot carry the slot: it carries the entry,
//! whose word gives the slot of the moment. An entry ends when what lies at
//! its address leaves ([`left`]: the registry's entry removed, a mip handle
//! released, `crate::texevents`; a piece released, `crate::pieces`), which
//! is what bounds the table: a title writes views of placed memory without
//! end, and nothing else says when the last record naming one is gone. A
//! view placed at the memory of a texture object ends so only where that
//! memory is released; elsewhere its entry stays, as its texture does
//! (`crate::resource` `PLACED_TEXTURES`). A record whose entry ended names
//! its view by the path below.
//!
//! Other views of placed memory that outlive a frame (placed buffers
//! outside the graphics heap and the pieces' range, whose end nothing
//! tells; a record that carries no entry, or one that ended) are kept in
//! maps by the record's words ([`SHARED`]), and a change finds those it
//! meets by their range ([`RANGED_PLACED`]) and says so on the view. All
//! let a view go that no list used for [`IDLE_FRAMES`] frames ([`sweep`]).
//!
//! **Views of per-frame memory** are not kept so. A placed buffer view
//! whose memory lies in the title's graphics heap (the transient pool and
//! the frame heaps: memory the title hands out anew every frame, with a
//! view made over it by a device call at each use) is made when the title makes it ([`carry`]), by the
//! calling thread, in a staging slot of that thread's set for the frame
//! ([`FrameSet`]); the record carries the slot, the set and the view's
//! place in it, and a bind takes the slot, and the view there
//! ([`Heap::framed`]), while the set has it ([`Heap::owner`]). A record
//! without one (made before the staging region was, or met by a change
//! since) is made by the thread that binds it, in its set, and found again
//! by that thread in that frame only. A set ends when its thread has begun
//! another frame, and its slots wait together as a staged view's does.
//!
//! **Views of bytes of the fed heap** are not made at all: a placed shader
//! view the title describes as raw or structured, whose buffer and bytes
//! lie in the graphics heap fed in the card's memory (`crate::heapfeed`),
//! reads the fed heap's one copy at a place that stands for the run,
//! whatever the title registers or releases (`super::host::fed_bytes` says
//! why). Its record carries the bytes' address and length
//! ([`carried_bytes`]), and a table's list names them by their place in the
//! heap view (`crate::draw`'s `bytes_word`): no slot, no view, nothing to
//! end. Typed and unordered views, views outside the fed heap, and all of
//! them before the fed heap's card buffer is made keep the path above (counted by why,
//! [`ways`]); so does one whose bytes a list cannot name so, and one read
//! by a stage whose program takes its entry as a slot alone, made at a bind.

use luna_core::LockOrPoison as _;
#[path = "stage/carried.rs"]
mod carried;
#[path = "stage/carry.rs"]
mod carry;
#[path = "stage/consts.rs"]
mod consts;
#[path = "stage/counts.rs"]
mod counts;
#[path = "stage/frameset.rs"]
mod frameset;
#[path = "stage/got.rs"]
mod got;
#[path = "stage/heap.rs"]
mod heap;
#[path = "stage/kept.rs"]
mod kept;
#[path = "stage/live.rs"]
mod live;
#[path = "stage/mine.rs"]
mod mine;
#[path = "stage/order.rs"]
mod order;
#[path = "stage/ranged.rs"]
mod ranged;
#[path = "stage/shared.rs"]
mod shared;
#[path = "stage/staged.rs"]
mod staged;
#[path = "stage/sweep.rs"]
mod sweep;
#[path = "stage/table.rs"]
mod table;
#[path = "stage/takekept.rs"]
mod takekept;
#[path = "stage/taken.rs"]
mod taken;
#[path = "stage/ways.rs"]
pub(crate) mod ways;

#[cfg(feature = "diagnostics")]
pub(crate) use carried::of_ended_set;
pub(crate) use carried::{carried_bytes, quick};
pub(crate) use carry::carry;
#[cfg(feature = "diagnostics")]
pub(crate) use counts::line;
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use frameset::FrameSet;
pub(crate) use got::{Got, find, find_named, take};
pub(crate) use heap::{RegionUsage, numbered, region_in, region_usage, use_region};
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use kept::Kept;
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use live::{Answer, Resolved, met_since};
pub(crate) use live::{Live, changed, changes_in, moved, seq};
pub(crate) use mine::{forgot, of_nothing};
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use order::Framed;
pub(crate) use order::{order_passed, order_serial};
pub(crate) use ranged::left;
#[cfg(any(feature = "diagnostics", test))]
pub(crate) use staged::Staged;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire,
    Ordering::Relaxed,
};
use std::sync::atomic::{Ordering::Release, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock, Weak};
pub(crate) use sweep::Way;
pub(crate) use sweep::sweep;
pub(crate) use taken::{Found, Taken};

use windows::Win32::Graphics::Direct3D12::*;

use super::{KIND_SHIFT, MIP, PLACED, Record, View, view_at};
use crate::object::This;

#[cfg(test)]
#[path = "stage/tests.rs"]
mod tests;
