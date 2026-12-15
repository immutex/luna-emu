use super::named::*;
use super::shaderheaps::*;
use super::stripes::*;
use super::viewsmeta::*;
use super::viewtypes::*;
use super::wordsfor::*;
use super::*;

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
/// A texture the title fills gets its copy for them when it has both a
/// statement of the title's and a slot here, whichever comes second: at the
/// view's write if the statement stands (`host::HostHeap::mirror_by`), at
/// the statement if slots wait (`crate::texevents` `feed`). With no
/// statement its slots stay null, which read the zeros its copy would hold.
pub(super) static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
pub(super) static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
pub(super) static HAS_MADE_LATE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Textures the title fills and has stated written whose view a slot made
/// inside a submission's drain was found to hold, with no host copy
/// ([`stated_late`]): the next submission makes their copies.
pub(super) static STATED_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
pub(super) static HAS_STATED_LATE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A slot made inside a submission's drain holds a view of `resource`, a
/// texture the title fills and has stated written, which has no host copy.
/// Made there, the copy's fill (`crate::texevents` `object_made`) would be
/// sent with the next submission, behind the lists this one sends: the slot
/// waits ([`wait_for`]) and the next submission makes the copy, then the
/// slot, then sends the fill ([`make_waiting`], `Host::object_send`).
/// So does a slot whose write found no statement and whose texture was
/// stated written before the slot was waiting: that statement found no slot
/// (`host::HostHeap::mirror_by`).
pub(crate) fn stated_late(resource: usize) {
    let mut guard = STATED_LATE.lock_or_poison();
    guard.push(resource);
    HAS_STATED_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether slots wait for the host copy of texture `resource` ([`WAITING`]).
pub(crate) fn waits(resource: usize) -> bool {
    WAITING
        .lock_or_poison()
        .get(&resource)
        .is_some_and(|slots| !slots.is_empty())
}

/// Diagnostics, since the start: what the title's statements made.
/// Slots made at
/// the write of a shader view the title placed at an object's memory, and
/// those of them the host made no view for; host copies of textures the
/// title fills made at a view's write because the title had stated them
/// written, and such views found by a slot made inside a drain (left to
/// the next submission); host copies made at a statement because slots
/// waited for them.
#[cfg(feature = "diagnostics")]
pub(crate) static MAKINGS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE_NULL: usize = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_LEFT_BY_DRAIN: usize = 3;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_STATEMENT: usize = 4;

/// The report's line of [`MAKINGS`] (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn makings_line() {
    let [placed, null, write, drain, statement] = MAKINGS
        .each_ref()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    tracing::debug!(
        "texture views made at the title's statements since the start: {placed} slots made at the write of a view \
         placed at an object's memory ({null} of them null: the host made no view); host copies of textures the \
         title fills made because the title had stated them written: {write} at a view's write ({drain} more found \
         by a slot made inside a drain and left to the next submission), {statement} at the statement for slots \
         that waited"
    );
}

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
pub(crate) fn texture_made(resource: usize) {
    let mut guard = MADE_LATE.lock_or_poison();
    guard.push(resource);
    HAS_MADE_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
pub(super) fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock_or_poison();
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

thread_local! {
    /// Reusable scratch vectors for [`make_waiting`] on the submitting thread
    /// so `STATED_LATE` / `MADE_LATE` retain capacity and `WAITING` is drained
    /// under a single lock hold per submission.
    static WAITING_SCRATCH: std::cell::RefCell<(Vec<usize>, Vec<usize>, Vec<(usize, Vec<u64>)>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Removes every resource listed in `made` from `waiting` in a single pass,
/// appending `(resource, handles)` entries into `out`.
fn drain_waiting_batch(
    waiting: &mut std::collections::BTreeMap<usize, Vec<u64>>,
    made: &[usize],
    out: &mut Vec<(usize, Vec<u64>)>,
) {
    out.clear();
    if waiting.is_empty() || made.is_empty() {
        return;
    }
    for &resource in made {
        if let Some(handles) = waiting.remove(&resource)
            && !handles.is_empty()
        {
            out.push((resource, handles));
        }
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
pub(crate) fn make_waiting() {
    // The copies a drain left to this submission ([`stated_late`]), first:
    // each making notes its texture made, for the slots below.
    if HAS_STATED_LATE.load(std::sync::atomic::Ordering::Acquire) {
        let mut stated = WAITING_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            s.0.clear();
            let mut guard = STATED_LATE.lock_or_poison();
            HAS_STATED_LATE.store(false, std::sync::atomic::Ordering::Release);
            std::mem::swap(&mut *guard, &mut s.0);
            std::mem::take(&mut s.0)
        });
        for &resource in &stated {
            crate::resource::host_copy_stated(resource as This);
        }
        stated.clear();
        if stated.capacity() <= 4096 {
            WAITING_SCRATCH.with(|cell| {
                let mut s = cell.borrow_mut();
                if s.0.capacity() == 0 {
                    s.0 = stated;
                }
            });
        }
    }
    if !HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut made = WAITING_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.1.clear();
        let mut guard = MADE_LATE.lock_or_poison();
        HAS_MADE_LATE.store(false, std::sync::atomic::Ordering::Release);
        std::mem::swap(&mut *guard, &mut s.1);
        std::mem::take(&mut s.1)
    });
    let mut drained = WAITING_SCRATCH.with(|cell| std::mem::take(&mut cell.borrow_mut().2));
    {
        let mut waiting = WAITING.lock_or_poison();
        drain_waiting_batch(&mut waiting, &made, &mut drained);
    }
    made.clear();
    if made.capacity() <= 4096 {
        WAITING_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            if s.1.capacity() == 0 {
                s.1 = made;
            }
        });
    }
    for (resource, handles) in drained.drain(..) {
        for handle in handles {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
    if drained.capacity() <= 4096 {
        WAITING_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            if s.2.capacity() == 0 {
                s.2 = drained;
            }
        });
    }
}

pub(super) fn record(handle: u64, view: View) {
    if write_record(handle, view) {
        mirror(handle, host::By::Write);
    }
}

/// Writes `view`'s record at `handle` without making the host slot. False
/// for no slot.
pub(super) fn write_record(handle: u64, view: View) -> bool {
    if handle == 0 {
        return false;
    }
    // A sampler's slot is 16 bytes; a view's 32, whose words past the
    // record carry nothing.
    let carried = (!matches!(view, View::Sampler(_) | View::ConsoleSampler(_))).then_some([0; 5]);
    let [i, generation] = words_for(view);
    write_words(handle, i, generation, carried);
    true
}

/// Writes the record words of view entry `i` of `generation` at `handle`
/// (not 0); in a view's slot (32 bytes) with the five words `carried`
/// after them ([`Record::carried`]).
pub(super) fn write_words(handle: u64, i: u32, generation: u32, carried: Option<[u32; 5]>) {
    let _writing = writing(handle);
    match carried {
        Some([a, b, c, d, e]) => {
            // SAFETY: the handle is a view's descriptor slot, 32 bytes.
            unsafe {
                (handle as *mut [u32; 8]).write_unaligned([VIEW_TAG, i, generation, a, b, c, d, e])
            };
        }
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        None => unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) },
    }
}

#[cfg(test)]
mod waiting_batch_tests {
    use super::drain_waiting_batch;
    use std::collections::BTreeMap;

    #[test]
    fn drain_waiting_batch_removes_matching_dedups_and_leaves_unmatched() {
        let mut waiting = BTreeMap::from([
            (10usize, vec![1u64, 2]),
            (20usize, vec![3u64]),
            (30usize, Vec::new()),
            (40usize, vec![4u64, 5]),
        ]);
        let mut out = vec![(999usize, vec![9u64])];
        drain_waiting_batch(&mut waiting, &[20, 99, 20, 30, 10], &mut out);
        assert_eq!(out, vec![(20, vec![3]), (10, vec![1, 2])]);
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting.get(&40), Some(&vec![4, 5]));
    }
}
