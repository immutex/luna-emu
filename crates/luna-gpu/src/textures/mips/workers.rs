//! The mip workers, started once for the run (upstream #5698's
//! `crate::workers`, slice `72caa5a2`, adapted to Luna's `textures::mips`
//! split).
//!
//! A worker takes work off the title's and the submission's threads: the
//! mip textures made ahead of their uploads and copies ([`make_soon`]),
//! and the detiling of loaded textures (`super::detile`).
//! The system may refuse a thread (a quota, or a machine short of memory),
//! and work queued for a worker that never runs would be held for the rest
//! of the run. So whether the thread runs is kept, and each caller does its
//! work itself where it does not: the work is then done on the caller's
//! thread, as it was before the worker. (The texture events' pool in
//! `crate::texevents::registry` already counts its started threads and
//! reads inline when none started; it needs no wrapper.)

use luna_core::LockOrPoison as _;
use std::sync::{Arc, Mutex, OnceLock, mpsc};

/// Whether the worker `once` stands for runs: it is started on the first
/// call, running `body`, and later calls answer as the first one did. A
/// refusal is said once, and the worker is not tried again: the caller does
/// the work itself from then on, which is bounded, where a retry each call
/// would cost a refused creation each time.
pub(super) fn running(
    once: &'static OnceLock<bool>,
    name: &'static str,
    body: impl FnOnce() + Send + 'static,
) -> bool {
    running_with(once, name, || {
        std::thread::Builder::new()
            .name(name.into())
            .spawn(body)
            .map(drop)
    })
}

/// [`running`], with the thread's creation given (tests refuse it).
fn running_with(
    once: &OnceLock<bool>,
    name: &'static str,
    start: impl FnOnce() -> std::io::Result<()>,
) -> bool {
    *once.get_or_init(|| match start() {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(%error, thread = name, "a worker thread could not be started: its work is done on the caller's thread");
            false
        }
    })
}

/// Whether the texture maker's thread runs ([`running`]).
static MAKER: OnceLock<bool> = OnceLock::new();
/// The maker thread's channel, stored by [`make_soon`] once it starts.
static TO_MAKE: Mutex<Option<mpsc::Sender<Arc<crate::texevents::Hosted>>>> = Mutex::new(None);

/// Has `hosted`, a change's new texture, made on a thread of its own soon:
/// it is made there and not by the submission that sends its copies (which
/// finds it made, or makes what is not: `Hosted::texture`'s `OnceLock`,
/// whichever comes first making it, the other waiting or finding it made).
/// A change whose levels are all kept, or whose read has not landed by the
/// submission, had its texture made there (upstream #5698, `6eadd2d0`:
/// 30 to 45 a frame while the title streamed, some 70 us each; made by the
/// mip handles' list then, 29–44 → 2–16 a frame after). One the change no
/// longer holds when its turn comes is not made: the channel is the
/// maker's one reference. Where the thread could not be started
/// ([`running`]), nothing is queued: a queue no thread takes from would
/// hold its textures for the rest of the run.
pub(super) fn make_soon(hosted: Arc<crate::texevents::Hosted>) {
    let mut sender = TO_MAKE.lock_or_poison();
    if sender.is_none() {
        let (tx, rx) = mpsc::channel::<Arc<crate::texevents::Hosted>>();
        let started = running(&MAKER, "luna-mip-textures", move || {
            for hosted in rx {
                if Arc::strong_count(&hosted) > 1 {
                    let _ = hosted.texture(crate::texevents::Maker::Thread);
                }
            }
        });
        if !started {
            return;
        }
        *sender = Some(tx);
    }
    if let Some(tx) = sender.as_ref() {
        let _ = tx.send(hosted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_worker_is_never_running_and_never_tried_again() {
        let once = OnceLock::new();
        assert!(!running_with(&once, "test", || Err(std::io::Error::other(
            "refused"
        ))));
        let mut tried = false;
        assert!(!running_with(&once, "test", || {
            tried = true;
            Ok(())
        }));
        assert!(!tried);
    }

    #[test]
    fn a_started_worker_is_started_once() {
        let once = OnceLock::new();
        let mut starts = 0;
        for _ in 0..3 {
            assert!(running_with(&once, "test", || {
                starts += 1;
                Ok(())
            }));
        }
        assert_eq!(starts, 1);
    }
}
