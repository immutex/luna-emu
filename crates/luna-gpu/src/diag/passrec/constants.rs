#[cfg(not(feature = "diagnostics"))]
use super::after::*;
use super::alloc::*;
#[cfg(not(feature = "diagnostics"))]
use super::before::*;
use super::config::*;
use super::consts::*;
use super::counts::*;
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
use super::rows::*;
use super::saver::*;
use super::session::*;
#[cfg(not(feature = "diagnostics"))]
use super::writer::*;
use super::*;

/// A table's constant view of `size` bytes at `address`: the title's bytes
/// now, and the card's as the execution reads them if the view is in the
/// fed heap (a copy on the list, behind a wait for everything before it).
pub(super) fn constants(
    list: &HostList,
    c: &Config,
    exec: &mut Exec,
    place: String,
    address: u64,
    size: u32,
    waited: &mut bool,
) {
    let fits = with_alloc(|a| {
        frame_turn(a, exec.record_frame);
        if a.consts >= c.consts {
            return false;
        }
        a.consts += 1;
        true
    });
    if !fits {
        add(at::CONSTS_CAP, 1);
        return;
    }
    add(at::CONSTS, 1);
    let kept = size.min(CONST_MAX);
    add(at::CONSTS_CUT, u64::from(kept < size));
    let mut bind = vec![0u8; kept as usize];
    if !crate::host::read_title(address as *const u8, &mut bind) {
        bind.clear();
    }
    let k = exec.consts.len();
    let card = card_constants(list, exec, k, address, kept, waited);
    match &card {
        Ok(_) => add(at::CARD, 1),
        Err(_) => add(at::CARD_NONE, 1),
    }
    exec.consts.push(ConstRange {
        place,
        address,
        size: kept,
        view: size,
        bind,
        submit: None,
        card,
    });
}

pub(super) fn card_constants(
    list: &HostList,
    exec: &Exec,
    k: usize,
    address: u64,
    len: u32,
    waited: &mut bool,
) -> Result<Dest, &'static str> {
    if len == 0 {
        return Err("no bytes");
    }
    let shadow = crate::heapfeed::holding(address, u64::from(len)).ok_or("not in the fed heap")?;
    let offset = shadow
        .offset_in(address)
        .ok_or("not in the fed heap's card buffer")?;
    if shadow.left(address) < u64::from(len) {
        return Err("past the fed heap's card buffer");
    }
    let tail = format!("e{}-c{k}-card.bin", exec.id);
    let (into, at, dest) = with_alloc(|a| alloc(a, u64::from(len), exec.record_frame, tail, None))?;
    if !*waited {
        // Whatever wrote the bytes before, done before the copy reads them.
        crate::barriers::wait(list, crate::barriers::Wait::Dump);
        *waited = true;
    }
    // SAFETY: an open list; both buffers are live and the ranges inside
    // them (checked above; the destination is the copy's own).
    unsafe {
        list.list
            .CopyBufferRegion(&into, at, &shadow.buffer, offset, u64::from(len))
    };
    Ok(dest)
}

// ----------------------------------------------------------------------------
// The submit thread

/// The submission whose lists are being prepared, and how many so far.
pub(super) static IN_SUBMISSION: Mutex<(u64, u32)> = Mutex::new((0, 0));

/// At the submission of `list` (its steps, `crate::host`): its watched
/// executions get their submission and frame, their constants' bytes now.
pub(crate) fn submitted(list: &HostList) {
    if !on() {
        return;
    }
    let ordinal = crate::host::started();
    let in_submission = {
        let mut s = lock(&IN_SUBMISSION);
        if s.0 != ordinal {
            *s = (ordinal, 0);
        }
        s.1 += 1;
        s.1 - 1
    };
    let Some(mut execs) = lock(&PENDING).as_mut().and_then(|p| p.remove(&list.id())) else {
        return;
    };
    let frame = crate::queue::presented() + 1;
    let folder = session_folder();
    for e in &mut execs {
        e.submission = ordinal;
        e.in_submission = in_submission;
        e.frame = frame;
        for k in &mut e.consts {
            let mut now = vec![0u8; k.size as usize];
            k.submit = crate::host::read_title(k.address as *const u8, &mut now).then_some(now);
        }
        // A toggle's execution after its session ended goes with the ring's.
        e.toggle &= folder.is_some();
    }
    if let Some(folder) = &folder {
        with_alloc(|a| {
            let mut set = |dest: &Dest| {
                if let Dest::Pool { chunk, offset, .. } = *dest
                    && let Some(entry) = a
                        .chunks
                        .get_mut(chunk)
                        .and_then(|ch| ch.entries.iter_mut().find(|e| e.offset == offset))
                {
                    entry.ordinal = Some(ordinal);
                    entry.path = Some(folder.join(format!("f{frame}-{}", entry.tail)));
                }
            };
            for e in &execs {
                for t in &e.copies {
                    if let Outcome::Copied(d) = &t.outcome {
                        set(d);
                    }
                }
                for k in &e.consts {
                    if let Ok(d) = &k.card {
                        set(d);
                    }
                }
            }
        });
    }
    let keep = RING_FRAMES;
    let mut frames = lock(&FRAMES);
    for e in execs {
        let into = if e.toggle {
            &mut frames.toggle
        } else {
            &mut frames.ring
        };
        let f = frame_in(into, frame);
        if e.full {
            f.execs.push(e);
        } else {
            match f.counted.iter_mut().find(|c| c.0 == e.program) {
                Some(c) => {
                    c.1 += 1;
                    c.3 = ordinal;
                }
                None => f.counted.push((e.program, 1, ordinal, ordinal)),
            }
        }
    }
    while frames.ring.len() > keep + 1 {
        frames.ring.pop_front();
    }
}

/// The title's frame heaps flipped (`crate::heapfeed::flipped`).
pub(crate) fn flip() {
    if !on() {
        return;
    }
    let ordinal = crate::host::started();
    let frame = crate::queue::presented() + 1;
    let mut frames = lock(&FRAMES);
    let into = if TOGGLE.load(Relaxed) {
        &mut frames.toggle
    } else {
        &mut frames.ring
    };
    frame_in(into, frame).flips.push(ordinal);
}

/// The submission ordinal at the title's present, before the host's.
pub(super) static PRESENT_AT: AtomicU64 = AtomicU64::new(0);

/// At the title's present, before anything of it is sent.
pub(crate) fn present_begins() {
    if on() {
        PRESENT_AT.store(crate::host::started(), Relaxed);
    }
}

// ----------------------------------------------------------------------------
// Keys and triggers

/// F8 (the toggle) pressed, for the next present.
pub(super) static TOGGLE_ASKED: AtomicBool = AtomicBool::new(false);
/// Continuous recording is on.
pub(super) static TOGGLE: AtomicBool = AtomicBool::new(false);

/// The recorder's key was pressed (`luna_hle`'s input, F8): start or
/// stop continuous recording.
pub fn key() {
    TOGGLE_ASKED.store(true, Relaxed);
}

pub(super) struct Saves {
    pub(super) written: u32,
    pub(super) armed_at: u64,
}

pub(super) static SAVES: Mutex<Saves> = Mutex::new(Saves {
    written: 0,
    armed_at: 0,
});

/// After the title's present of `frame` and the host's: the frame's
/// ordinals, the flash detector, the keys, a save, the toggle's frames.
pub(crate) fn presented(frame: u64) {
    let Some(c) = config() else { return };
    let host_present = crate::host::started();
    {
        let mut frames = lock(&FRAMES);
        let into = if TOGGLE.load(Relaxed) {
            &mut frames.toggle
        } else {
            &mut frames.ring
        };
        let f = frame_in(into, frame);
        f.present = Some(PRESENT_AT.load(Relaxed));
        f.host_present = Some(host_present);
        // Also where no watched execution is submitted (`submitted` trims
        // too): the ring holds the frames kept and the one in hand.
        while frames.ring.len() > RING_FRAMES + 1 {
            frames.ring.pop_front();
        }
    }
    // What was left on lists never submitted.
    {
        let mut pending = lock(&PENDING);
        if let Some(p) = pending.as_mut() {
            let mut lost = 0;
            p.retain(|_, v| {
                let old = v.last().is_none_or(|e| e.record_frame + GIVE_UP < frame);
                lost += if old { v.len() as u64 } else { 0 };
                !old
            });
            add(at::PENDING_LOST, lost);
        }
    }
    if TOGGLE_ASKED.swap(false, Relaxed) {
        if TOGGLE.load(Relaxed) {
            toggle_off(frame, "F8");
        } else {
            toggle_on(c, frame);
        }
    }
    let flash = if c.flash { flash_poll() } else { None };
    if let Some((at_frame, blocks, score)) = flash {
        TRIGGERS[0].fetch_add(1, Relaxed);
        trigger(
            frame,
            format!(
                "a flash in frame {at_frame} ({blocks} blocks, score {score:.3}), found at the present of frame {frame}"
            ),
            at_frame,
        );
    }
    if TOGGLE.load(Relaxed) {
        close_toggle_frames(frame);
        let written = SESSION_WRITTEN.load(Relaxed);
        if written > c.session_cap {
            toggle_off(
                frame,
                "the session's bytes on disk reached LARP_RECORD_TOGGLE_GB",
            );
        }
    }
}

pub(super) fn trigger(frame: u64, why: String, named: u64) {
    let allowed = {
        let mut s = lock(&SAVES);
        let ok = !TOGGLE.load(Relaxed) && s.written < MOST_SAVES && frame >= s.armed_at;
        if ok {
            s.written += 1;
            s.armed_at = frame + REARM;
        }
        ok.then_some(s.written)
    };
    match allowed {
        Some(n) => save(frame, named, n, &why),
        None => {
            if TRIGGERS[1].fetch_add(1, Relaxed) < 16 {
                tracing::debug!(
                    "pass recorder: {why}; not saved (no saves left, not re-armed, or continuous recording on)"
                );
            }
        }
    }
}
