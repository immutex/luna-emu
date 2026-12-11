#[cfg(feature = "diagnostics")]
use super::check::*;
#[cfg(feature = "diagnostics")]
use super::drawn::*;
#[cfg(feature = "diagnostics")]
use super::held::*;
use super::hosted::*;
#[cfg(feature = "diagnostics")]
use super::hosted::*;
#[cfg(feature = "diagnostics")]
use super::linger::released;
#[cfg(feature = "diagnostics")]
use super::linger::*;
#[cfg(feature = "diagnostics")]
use super::lookup::*;
#[cfg(feature = "diagnostics")]
use super::mips::*;
use super::objects::*;
#[cfg(feature = "diagnostics")]
use super::objects::*;
use super::registry::*;
#[cfg(feature = "diagnostics")]
use super::registry::*;
#[cfg(feature = "diagnostics")]
use super::reporting::*;
use super::shapes::*;
#[cfg(feature = "diagnostics")]
use super::shapes::*;
#[cfg(feature = "diagnostics")]
use super::uploads::*;
use super::*;

#[cfg(feature = "diagnostics")]
use super::check::*;
#[cfg(feature = "diagnostics")]
use super::drawn::*;
#[cfg(feature = "diagnostics")]
use super::held::*;
#[cfg(feature = "diagnostics")]
use super::hosted::*;
#[cfg(feature = "diagnostics")]
use super::linger::*;
#[cfg(feature = "diagnostics")]
use super::lookup::*;
#[cfg(feature = "diagnostics")]
use super::mips::*;
#[cfg(feature = "diagnostics")]
use super::objects::*;
#[cfg(feature = "diagnostics")]
use super::registry::*;
#[cfg(feature = "diagnostics")]
use super::reporting::*;
#[cfg(feature = "diagnostics")]
use super::shapes::*;
#[cfg(feature = "diagnostics")]
use super::uploads::*;

pub(super) struct Queue {
    pub(super) uploads: Vec<Pending>,
    /// Title slots the events wrote, to make at the drain.
    pub(super) mirrors: Vec<u64>,
    /// Title slots showing a texture whose levels with bytes changed, made
    /// again at the drain after its copy (`LARP_FILLED_LEVELS`).
    pub(super) remakes: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    pub(super) unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting.
    pub(super) bytes: u64,
    pub(super) staging: crate::staging::Staging,
    /// Uploads into title texture objects' host copies (the video planes),
    /// in event order, their bytes taken at the event ([`take_objects`]).
    pub(super) objects: Vec<ObjectUpload>,
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            uploads: Vec::new(),
            mirrors: Vec::new(),
            remakes: Vec::new(),
            unbind: Vec::new(),
            bytes: 0,
            staging: crate::staging::Staging::new_aligned(
                "texture events' upload memory",
                |_, _| {},
                PLACEMENT,
            ),
            objects: Vec::new(),
        }
    }
}
// SAFETY: D3D12 objects are free-threaded; the staging arenas' mappings are
// written only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes, and the staging arena index (none for an own buffer).
pub(super) type Cut = (ID3D12Resource, u64, *mut u8, Option<usize>);

/// `len` bytes of upload memory cut under `QUEUE` via `crate::staging::Staging`,
/// and `then` run on the queue with the cut in the same lock section. `may`
/// decides under the lock whether to cut at all (`None` if not).
///
/// `QUEUE` protects the queue only: memory to be made is made with the lock
/// let go, so that drains are not held up by a creation.
pub(super) fn upload_then<R>(
    len: u64,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, Cut) -> R,
) -> Option<R> {
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let want = {
            let mut g = QUEUE.lock_or_poison();
            let q = g.get_or_insert_with(Queue::default);
            if !may(q) {
                drop(g);
                drop(made);
                return None;
            }
            match q.staging.cut_from(len, &mut made) {
                Ok(piece) => {
                    let cut = (piece.buffer, piece.offset, piece.data, piece.arena);
                    let r = then(q, cut);
                    drop(g);
                    drop(made);
                    return Some(r);
                }
                Err(want) => want,
            }
        };
        drop(made.take());
        made = Some(want.make()?);
    }
}

/// Releases idle upload arenas from `QUEUE`'s staging pool outside the lock.
pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match QUEUE.try_lock() {
        Ok(mut g) => g
            .as_mut()
            .map(|q| q.staging.trim(finished, now))
            .unwrap_or_default(),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(
            arenas = released.len(),
            "texture events: released idle upload arenas"
        );
    }
}

/// Marks a cut upload piece as cancelled (never submitted to GPU).
pub(crate) fn cancel_upload(arena: Option<usize>) {
    if let Some(i) = arena {
        with_queue(|q| q.staging.taken(Some(i), 0));
    }
}

/// Marks arena-backed uploads as sent in submission `number`.
pub(crate) fn sent_uploads(number: u64, arenas: &[usize]) {
    if arenas.is_empty() {
        return;
    }
    with_queue(|q| {
        for &arena in arenas {
            q.staging.taken(Some(arena), number);
        }
    });
}

pub(super) static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

pub(super) fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock_or_poison();
    f(g.get_or_insert_with(Queue::default))
}

/// One event at a time: its registry decision, host texture and upload.
pub(super) static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    pub(super) static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}
