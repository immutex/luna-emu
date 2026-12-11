#[cfg(not(feature = "diagnostics"))]
use super::after::*;
use super::alloc::*;
#[cfg(not(feature = "diagnostics"))]
use super::before::*;
#[cfg(not(feature = "diagnostics"))]
use super::config::*;
use super::constants::*;
use super::consts::*;
use super::counts::*;
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
use super::saver::*;
use super::writer::*;
use super::*;

pub(super) struct Session {
    pub(super) folder: PathBuf,
    pub(super) first: u64,
}

pub(super) static SESSION: Mutex<Option<Session>> = Mutex::new(None);
pub(super) static SESSION_WRITTEN: AtomicU64 = AtomicU64::new(0);

pub(super) fn session_folder() -> Option<PathBuf> {
    lock(&SESSION).as_ref().map(|s| s.folder.clone())
}

pub(super) fn toggle_on(c: &Config, frame: u64) {
    let first = frame + 1;
    let folder = base().join(format!("record-toggle-{first}"));
    if let Err(e) = std::fs::create_dir_all(&folder) {
        tracing::warn!(error = %e, folder = %folder.display(), "pass recorder: no folder for continuous recording");
        return;
    }
    let made = with_alloc(|a| {
        let want = (c.pool / c.chunk).max(2) as usize;
        while a.chunks.len() < want {
            match buffer(
                D3D12_HEAP_TYPE_READBACK,
                c.chunk,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ) {
                Some(buffer) => a.chunks.push(Chunk {
                    buffer,
                    used: 0,
                    busy: false,
                    sealed: None,
                    writing: false,
                    entries: Vec::new(),
                }),
                None => break,
            }
        }
        a.assets.clear();
        a.dropped.clear();
        a.dropped_now = false;
        a.chunks.len()
    });
    if made == 0 {
        tracing::warn!("pass recorder: no read-back buffers for continuous recording");
        return;
    }
    SESSION_WRITTEN.store(0, Relaxed);
    let header = index_text(
        &[],
        "continuous recording",
        &format!("from frame {first}"),
        None,
        &[],
    );
    send(Job::Write(
        folder.join("index.txt"),
        None,
        header.into_bytes(),
    ));
    *lock(&SESSION) = Some(Session {
        folder: folder.clone(),
        first,
    });
    // Writer started before any chunk is sealed.
    let _ = writer();
    TOGGLE.store(true, Relaxed);
    tracing::debug!(
        "pass recorder: continuous recording on from frame {first} into {} ({made} read-back chunks of {} MiB)",
        folder.display(),
        c.chunk >> 20
    );
}

pub(super) fn toggle_off(frame: u64, why: &str) {
    TOGGLE.store(false, Relaxed);
    with_alloc(seal);
    // The frames left: closed as they are (their executions were recorded
    // before the toggle went off).
    close_toggle_frames(u64::MAX);
    let s = lock(&SESSION).take();
    if let Some(s) = s {
        tracing::debug!(
            "pass recorder: continuous recording off at frame {frame} ({why}): frames {}..{frame} in {}, {} MiB written so \
             far (the writer finishes the rest)",
            s.first,
            s.folder.display(),
            SESSION_WRITTEN.load(Relaxed) >> 20,
        );
    }
}

/// The toggle's frames up to `upto`, all of whose lists were submitted: their
/// lines appended to the session's index, their constants written.
pub(super) fn close_toggle_frames(upto: u64) {
    let Some(folder) = session_folder() else {
        return;
    };
    let closing: Vec<Frame> = {
        let mut frames = lock(&FRAMES);
        let n = frames.toggle.iter().take_while(|f| f.frame <= upto).count();
        frames.toggle.drain(..n).collect()
    };
    if closing.is_empty() {
        return;
    }
    add(at::TOGGLE_FRAMES, closing.len() as u64);
    let dropped = with_alloc(|a| a.dropped.clone());
    let text = index_text(&closing, "", "", None, &dropped);
    send(Job::Append(folder.join("index.txt"), text));
    for f in &closing {
        constant_files(&folder, f);
    }
}

// ----------------------------------------------------------------------------
// The flash detector
