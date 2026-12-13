use super::cardmem::*;
use super::nullpage::*;
use super::winlookup::*;
use super::*;

/// A copy [`lookup`] made and did not store, let go with no lock of the
/// table held (counted, diagnostics builds). The fed heap's copy is not
/// lost: the feed holds it.
pub(super) fn lost(copy: Arc<Shadow>) {
    #[cfg(feature = "diagnostics")]
    if !copy.fed {
        LOST.fetch_add(1, Ordering::Relaxed);
    }
    drop(copy);
}

/// Whether copies may lie in card memory the CPU maps and be written
/// there with no copies (the fed graphics heap's direct
/// `D3D12_HEAP_TYPE_GPU_UPLOAD` placement and the taken-buffer direct
/// copies). Upstream #5696 commit `9a067673`, mapped onto Luna's
/// existing `FED_GPU_UPLOAD` kill-switch (`LUNA_FED_GPU_UPLOAD` /
/// `LARP_FED_GPU_UPLOAD` via `luna_core::config`): by default on only
/// for a discrete NVIDIA adapter under native Windows (not Wine), where
/// the direct path was measured (CONTRIBUTING Rule 2); AMD and
/// Linux/Proton keep the copy queue until validated. The variable keeps
/// both directions: `0` turns the path off anywhere, `1` on anywhere
/// (for those validation runs); any other value leaves the default.
/// Removal plan: once AMD/Linux runs agree, the gate goes to every host
/// with CPU-visible card memory and the switch is removed; delete the
/// switch outright if the path regresses there.
/// Asked before the host exists (no adapter to look at): no, and not
/// kept, so the first call with the host decides.
pub(super) fn fed_direct_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let Some(host) = crate::host::host_if_initialized() else {
        return false;
    };
    let validated = host.is_discrete_nvidia() && !crate::host::on_wine();
    *ON.get_or_init(|| {
        fed_direct_from(
            luna_core::config::env_var("FED_GPU_UPLOAD").as_deref(),
            validated,
        )
    })
}

/// [`fed_direct_allowed`] for the variable's value, on a host where the
/// path is `validated` (native Windows, discrete NVIDIA) or not. The
/// off/on words are Luna's existing switch words (`parse_bool_*`), so a
/// kill-switch written before the gate still kills it.
fn fed_direct_from(value: Option<&str>, validated: bool) -> bool {
    let v = value.map(str::trim).unwrap_or("");
    if v.eq_ignore_ascii_case("0")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("no")
    {
        false
    } else if v.eq_ignore_ascii_case("1")
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
    {
        true
    } else {
        validated
    }
}

/// Existing callers' name for [`fed_direct_allowed`] (Luna's bring-up
/// kill-switch): `0` still kills the direct path anywhere.
pub(super) fn fed_gpu_upload_enabled() -> bool {
    fed_direct_allowed()
}

/// The fed heap's copy for the title buffer `[start, start + len)` of the
/// graphics heap, made and filled if it is not yet (`crate::heapfeed`
/// [`fill`](crate::heapfeed::fill)) as the copy of the heap's title buffer
/// `[from, to)`. `None` where the heap is not fed, or the card buffer is
/// made and does not hold the buffer: the buffer then has a copy of its own.
///
/// Made with no lock of the table held, under a lock of its own: it is made
/// once a run, and two threads would each make a card buffer of the heap's
/// size and the upload memory of its first fill.
pub(super) fn fed_for(start: u64, len: u64, from: u64, to: u64) -> Option<Arc<Shadow>> {
    static MAKING: Mutex<()> = Mutex::new(());
    let making = MAKING.lock_or_poison();
    if !crate::heapfeed::feeding(start, len) {
        return None;
    }
    if let Some(fed) = crate::heapfeed::holding(start, len) {
        return Some(fed);
    }
    if crate::heapfeed::made() {
        crate::heapfeed::beside(start, len);
        return None;
    }
    let fed = Shadow::fed_copy(from, to - from).map(Arc::new);
    if let Some(fed) = &fed
        && crate::heapfeed::fill(fed)
    {
        return Some(fed.clone());
    }
    let filled = crate::heapfeed::holding(start, len);
    if filled.is_none() {
        crate::heapfeed::refused(
            start,
            len,
            "its card buffer, or upload memory for its first fill, could not be made",
        );
    }
    // What was made and not filled goes with the lock let go.
    drop(making);
    drop(fed);
    filled
}

/// A mirrored copy of the title buffer `[start, start + len)`: a buffer in
/// the PC's memory of its size on 64 KiB (views ending in the buffer's last
/// 256 bytes fit; shaders write some buffers, so not upload memory), and,
/// for a big one with `cards`, a buffer in the card's memory that shaders
/// see, the one in the PC's memory then the CPU's side ([`card_for`]).
pub(super) fn mirrored(start: u64, len: u64) -> Option<Shadow> {
    let size = len.next_multiple_of(1 << 16);
    let host = host()?;
    // Placed in a shared ownedslab heap up to 1 MiB, as an owned copy is; a
    // placed creation is microseconds where a committed one is a kernel
    // allocation (0.5 to 3 ms) on the binding thread.
    let placed_buffer =
        crate::ownedslab::place_shared(size).and_then(|(heap, offset, _needs_zero, placed)| {
            let (buffer, data) = host
                .shared_buffer_from(&heap, offset, size)
                .filter(|(buffer, _)| crate::poolheap::hold(buffer, &heap))?;
            crate::host::note_buffer("shared", &buffer, size);
            crate::ownedslab::attach(&buffer, placed);
            Some((buffer, data))
        });
    let (buffer, data) = match placed_buffer {
        Some(made) => made,
        None => host.shared_buffer(crate::hostmem::Pool::Copies, size)?,
    };
    crate::host::name(&buffer, || format!("title buffer {start:#x}+{len:#x}"));
    let (buffer, card) = match card_for(size) {
        Some(on_card) => {
            crate::host::name(&on_card, || {
                format!("title buffer {start:#x}+{len:#x} on the card")
            });
            tracing::debug!(
                start = format_args!("{start:#x}"),
                len,
                "host copy: a buffer's is in the card's memory"
            );
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                has_dirty: AtomicBool::new(false),
                sent: Mutex::default(),
                has_sent: AtomicBool::new(false),
                size,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: a large buffer's made"
        );
    } else {
        tracing::trace!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: a buffer's made"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    // A small one in the PC's memory alone: counted alive until its drop.
    if card.is_none() && size < CARD_LEAST {
        SMALL[0].fetch_add(1, Ordering::Relaxed);
    }
    shadow.card = card;
    Some(shadow)
}

/// An ask that no registered title buffer holds (`map`, the table as the
/// lookup read it, is let go first): no copy in the first 64 KiB, else the
/// window outside buffers ([`loose`]).
#[track_caller]
pub(super) fn missed<M: std::ops::Deref<Target = Buffers>>(
    map: M,
    address: u64,
    end: u64,
    len: u64,
) -> Option<Arc<Shadow>> {
    // The miss count (`crate::bufobj`): an ask in the two heaps that
    // finds no registered object, and whether it begins inside a
    // registered buffer and ends beyond it.
    #[cfg(feature = "diagnostics")]
    let crossing = crate::bufobj::counts_miss(address as usize).then(|| {
        if map.range(..=(address, usize::MAX)).rev().nth(64).is_some() {
            crate::shadow::registry::cap_hit(8);
        }
        map.range(..=(address, usize::MAX))
            .rev()
            .take(64)
            .any(|(k, e)| k.0 <= address && e.end > address)
    });
    drop(map);
    // An ask in the first 64 KiB, which nothing maps (one run: a window
    // at 0 refreshed 2.2 times a frame, 15 ms, reaching a thread's
    // stack at 0x10000; a refresh of 0x0+0x20).
    if address < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, len, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(crossing) = crossing {
        use crate::bufobj::Miss;
        let what = if crossing {
            Miss::Crossing
        } else {
            Miss::Unknown
        };
        crate::bufobj::missed(
            address as usize,
            (end - address) as usize,
            std::panic::Location::caller(),
            what,
        );
    }
    loose(address, end, len <= 1)
}

#[cfg(test)]
mod fed_gate_tests {
    use super::fed_direct_from;

    #[test]
    fn fed_direct_is_on_by_default_only_on_native_windows_nvidia() {
        // Native Windows NVIDIA: on unless turned off.
        assert!(fed_direct_from(None, true));
        assert!(fed_direct_from(Some("1"), true));
        assert!(fed_direct_from(Some(""), true));
        assert!(!fed_direct_from(Some("0"), true));
        assert!(!fed_direct_from(Some(" 0 "), true));
        // AMD, Linux/Proton: off unless turned on for a validation run.
        assert!(!fed_direct_from(None, false));
        assert!(!fed_direct_from(Some(""), false));
        assert!(fed_direct_from(Some("1"), false));
        assert!(fed_direct_from(Some(" 1 "), false));
        assert!(!fed_direct_from(Some("0"), false));
        // Existing switch words keep both directions.
        assert!(fed_direct_from(Some("yes"), false));
        assert!(fed_direct_from(Some(" ON "), false));
        assert!(!fed_direct_from(Some("off"), true));
        assert!(!fed_direct_from(Some("false"), true));
        // Any other word leaves the host default.
        assert!(fed_direct_from(Some("later"), true));
        assert!(!fed_direct_from(Some("later"), false));
    }
}
