#[cfg(not(feature = "diagnostics"))]
use super::after::*;
use super::alloc::*;
#[cfg(not(feature = "diagnostics"))]
use super::before::*;
#[cfg(not(feature = "diagnostics"))]
use super::config::*;
#[cfg(not(feature = "diagnostics"))]
use super::constants::*;
use super::consts::*;
use super::counts::*;
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
#[cfg(not(feature = "diagnostics"))]
use super::saver::*;
use super::session::*;
use super::*;

/// The folder records go under: the run's capture folder, else the data
/// folder, else the working folder.
pub(super) fn base() -> PathBuf {
    crate::capture::folder()
        .cloned()
        .or_else(|| luna_core::config::env_var_os("DATA_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

// ----------------------------------------------------------------------------
// The writer

pub(super) enum Job {
    /// A file: an optional PRB1 header, then the bytes.
    Write(PathBuf, Option<[u32; 5]>, Vec<u8>),
    Append(PathBuf, String),
}

pub(super) fn writer() -> &'static Mutex<std::sync::mpsc::Sender<Job>> {
    static WRITER: OnceLock<Mutex<std::sync::mpsc::Sender<Job>>> = OnceLock::new();
    WRITER.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        let spawned = std::thread::Builder::new()
            .name("pass recorder".into())
            .spawn(move || write_loop(&receive));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "pass recorder: no writer thread; nothing is saved");
        }
        Mutex::new(send)
    })
}

pub(super) fn send(job: Job) {
    let bytes = match &job {
        Job::Write(_, _, b) => b.len() as u64,
        Job::Append(_, t) => t.len() as u64,
    };
    QUEUED.fetch_add(bytes, Relaxed);
    add(at::QUEUED_BYTES, bytes);
    if lock(writer()).send(job).is_err() {
        QUEUED.fetch_sub(bytes, Relaxed);
    }
}

pub(super) fn write_file(path: &Path, head: Option<[u32; 5]>, bytes: &[u8]) -> u64 {
    use std::io::Write;
    let made = std::fs::File::create(path).and_then(|mut f| {
        if let Some(h) = head {
            f.write_all(b"PRB1")?;
            for w in h {
                f.write_all(&w.to_le_bytes())?;
            }
        }
        f.write_all(bytes)
    });
    match made {
        Ok(()) => {
            let n = bytes.len() as u64 + if head.is_some() { 24 } else { 0 };
            add(at::WRITTEN_BYTES, n);
            SESSION_WRITTEN.fetch_add(n, Relaxed);
            n
        }
        Err(e) => {
            static SAID: AtomicU32 = AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(error = %e, path = %path.display(), "pass recorder: a file was not written");
            }
            0
        }
    }
}

pub(super) fn append(path: &Path, text: &str) {
    use std::io::Write;
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(text.as_bytes()));
}

/// The writer thread: every job queued, then the chunks that are ready. The
/// jobs come first and all of them, so that a frame's index lines are not
/// kept waiting behind the chunks of the frames before it.
pub(super) fn write_loop(receive: &std::sync::mpsc::Receiver<Job>) {
    let run = |job: Job| match job {
        Job::Write(path, head, bytes) => {
            write_file(&path, head, &bytes);
            QUEUED.fetch_sub(bytes.len() as u64, Relaxed);
        }
        Job::Append(path, text) => {
            append(&path, &text);
            QUEUED.fetch_sub(text.len() as u64, Relaxed);
        }
    };
    loop {
        match receive.recv_timeout(std::time::Duration::from_millis(4)) {
            Ok(job) => {
                run(job);
                while let Ok(job) = receive.try_recv() {
                    run(job);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
        write_chunks();
    }
}

/// The toggle's chunks whose copies have all run on the card (or whose
/// lists were never submitted): written out and given back to the pool.
/// A chunk is written as one file, `pack-<n>.bin`, and each copy in it is a
/// line of the folder's `packs.txt`: the copy's name as the index has it,
/// the pack, the copy's first byte and length in it, and for a texture the
/// five words a `PRB1` header holds. A file for each copy is some two
/// hundred files a frame, and under Proton the writer makes a few hundred a
/// second: the pool then stood full and ten frames in eleven were dropped.
pub(super) fn write_chunks() {
    use std::fmt::Write;
    static PACKS: AtomicU64 = AtomicU64::new(0);
    let finished = crate::host::finished();
    let now = crate::queue::presented();
    let ready: Vec<(usize, ID3D12Resource, u64, Vec<Entry>)> = with_alloc(|a| {
        let mut ready = Vec::new();
        for (i, ch) in a.chunks.iter_mut().enumerate() {
            let Some(sealed) = ch.sealed else { continue };
            if !ch.busy || ch.writing {
                continue;
            }
            let given_up = now > sealed + GIVE_UP;
            // A dropped copy is still the card's to write until its list ran.
            let done = ch
                .entries
                .iter()
                .all(|e| e.ordinal.map_or(given_up, |o| o <= finished));
            if done {
                ch.writing = true;
                ready.push((
                    i,
                    ch.buffer.clone(),
                    ch.used,
                    std::mem::take(&mut ch.entries),
                ));
            }
        }
        ready
    });
    for (i, buffer, used, entries) in ready {
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: used as usize,
        };
        // SAFETY: a read-back buffer whose copies have run.
        let mapped =
            unsafe { buffer.Map(0, Some(&range), Some(&mut data)) }.is_ok() && !data.is_null();
        let pack = format!("pack-{}.bin", PACKS.fetch_add(1, Relaxed));
        let mut lines = String::new();
        let mut folder = None;
        for e in &entries {
            match (
                &e.path,
                mapped && !e.dropped && e.ordinal.is_some_and(|o| o <= finished),
            ) {
                (Some(path), true) => {
                    let name = path
                        .file_name()
                        .map_or(String::new(), |n| n.to_string_lossy().into_owned());
                    let _ = write!(lines, "{name} {pack} {} {}", e.offset, e.len);
                    for w in e.head.iter().flatten() {
                        let _ = write!(lines, " {w}");
                    }
                    lines.push('\n');
                    folder = folder.or(path.parent());
                }
                _ => add(at::LOST, u64::from(!e.dropped)),
            }
        }
        if let Some(folder) = folder {
            // SAFETY: the mapped range (a line was written only if mapped).
            let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), used as usize) };
            if write_file(&folder.join(&pack), None, bytes) > 0 {
                append(&folder.join("packs.txt"), &lines);
            }
        }
        if mapped {
            // SAFETY: mapped above; nothing written.
            unsafe { buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        }
        with_alloc(|a| {
            let ch = &mut a.chunks[i];
            (ch.used, ch.busy, ch.sealed, ch.writing) = (0, false, None, false);
        });
    }
}

// ----------------------------------------------------------------------------
// The ring's save
