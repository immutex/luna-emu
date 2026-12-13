//! `logs\play.log` for a run started without a launcher.
//!
//! The launchers (`bin\launch.ps1`, started by `series-x.cmd` and
//! `series-s.cmd`) send the run's standard output and standard error to the
//! package's `logs\play.log`. When `luna.exe run` is started by itself, as
//! Steam starts a non-Steam game, both go to a console window and no file
//! keeps them, so `zip-logs` finds no log of the run, or an earlier run's.
//!
//! Such a run sends both to that same file itself, from before the log's
//! first line: every line a launcher would have kept, in the order written.
//! The console says where the log went, as the launcher does.

use std::path::{Path, PathBuf};

/// Where a run started from the package's `bin` folder keeps its log:
/// `<package>\logs\play.log`, the launchers' file. `None` when standard
/// output or standard error is already sent somewhere other than a console
/// (a launcher's file, a pipe, a redirect the user asked for), or when the
/// executable is not in a folder named `bin` (a build tree, a copy).
pub fn path(stdout_is_console: bool, stderr_is_console: bool, exe: &Path) -> Option<PathBuf> {
    if !stdout_is_console || !stderr_is_console {
        return None;
    }
    let bin = exe.parent()?;
    if !bin.file_name()?.to_str()?.eq_ignore_ascii_case("bin") {
        return None;
    }
    Some(bin.parent()?.join("logs").join("play.log"))
}

/// The logs folders a report looks in, as (folder, zip prefix): the
/// package root's `logs` for `zip-logs`, and beside the executable's own
/// `logs` under `bin/logs`.
pub(crate) fn log_dirs(root: &Path, bin: &Path) -> Vec<(PathBuf, &'static str)> {
    vec![(root.join("logs"), "logs"), (bin.join("logs"), "bin/logs")]
}

/// The newest `logs\play.log` among candidate package folders (by
/// modification time; the last candidate wins a tie), if any is there.
pub(crate) fn newest_log(dirs: &[PathBuf]) -> Option<PathBuf> {
    dirs.iter()
        .filter_map(|dir| {
            let path = dir.join("logs/play.log");
            let meta = std::fs::metadata(&path).ok()?;
            meta.is_file()
                .then(|| (meta.modified().unwrap_or(std::time::UNIX_EPOCH), path))
        })
        .max_by_key(|(modified, _)| *modified)
        .map(|(_, path)| path)
}

/// Sends standard output and standard error to `logs\play.log` when
/// [`path`] gives one, replacing an earlier file there as the launchers do.
/// If the file cannot be made, the log stays in the console.
#[cfg(windows)]
pub fn keep() {
    use std::io::IsTerminal;
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let Some(log) = path(
        std::io::stdout().is_terminal(),
        std::io::stderr().is_terminal(),
        &exe,
    ) else {
        return;
    };
    match create(&log) {
        Ok(file) => {
            eprintln!("log:  {}", log.display());
            redirect(file);
        }
        Err(e) => eprintln!(
            "log:  {} not written ({e}); the log stays in this window",
            log.display()
        ),
    }
}

#[cfg(not(windows))]
pub fn keep() {}

fn create(path: &Path) -> std::io::Result<std::fs::File> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::File::create(path)
}

/// Makes `file` the process's standard output and standard error, one handle
/// for both so their lines keep their order. Rust's `stdout()` and
/// `stderr()` look the handle up at each write, so every later line, the
/// tracing ones included, goes to the file. The handle stays open for the
/// rest of the process.
#[cfg(windows)]
fn redirect(file: std::fs::File) {
    use std::io::Write;
    use std::os::windows::io::IntoRawHandle;
    use windows_sys::Win32::System::Console::{STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle};
    let _ = std::io::stdout().flush();
    let handle = file.into_raw_handle();
    // SAFETY: `handle` is an open file handle owned by nobody else from here
    // on; it is never closed, so it stays valid for every later write.
    unsafe {
        SetStdHandle(STD_OUTPUT_HANDLE, handle);
        SetStdHandle(STD_ERROR_HANDLE, handle);
    }
}

#[cfg(test)]
mod tests {
    use super::{create, log_dirs, newest_log, path};
    use std::path::Path;

    #[test]
    fn a_run_started_from_bin_in_a_console_keeps_logs_play_log() {
        for exe in [r"D:\Games\Luna\bin\luna.exe", r"D:\Games\Luna\BIN\luna.exe"] {
            assert_eq!(
                path(true, true, Path::new(exe)).as_deref(),
                Some(Path::new(r"D:\Games\Luna\logs\play.log")),
                "{exe}"
            );
        }
    }

    #[test]
    fn a_launcher_or_user_redirect_is_left_alone() {
        let exe = Path::new(r"D:\Games\Luna\bin\luna.exe");
        // The launchers send both to logs\play.log themselves.
        assert_eq!(path(false, false, exe), None);
        // `larp run ... > out.txt` or `2> err.txt`: the user's choice stands.
        assert_eq!(path(false, true, exe), None);
        assert_eq!(path(true, false, exe), None);
    }

    #[test]
    fn no_log_file_outside_a_package_bin_folder() {
        assert_eq!(
            path(
                true,
                true,
                Path::new(r"D:\src\luna\target\release\luna.exe")
            ),
            None
        );
        assert_eq!(path(true, true, Path::new("luna.exe")), None);
    }

    #[test]
    fn log_dirs_names_root_and_bin_logs_and_newest_log_picks_the_newest() {
        use std::time::{Duration, UNIX_EPOCH};
        let root = Path::new(r"D:\Games\Luna");
        let bin = root.join("bin");
        assert_eq!(
            log_dirs(root, &bin),
            vec![
                (root.join("logs"), "logs"),
                (bin.join("logs"), "bin/logs"),
            ]
        );
        let base = std::env::temp_dir().join(format!("luna-own-log-newest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let older = base.join("older");
        let newer = base.join("newer");
        for (dir, secs) in [(&older, 10), (&newer, 20)] {
            let log = dir.join("logs/play.log");
            std::fs::create_dir_all(log.parent().unwrap()).unwrap();
            std::fs::write(&log, "").unwrap();
            std::fs::File::options()
                .write(true)
                .open(&log)
                .unwrap()
                .set_modified(UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        }
        assert_eq!(
            newest_log(&[older.clone(), newer.clone()]),
            Some(newer.join("logs/play.log"))
        );
        assert_eq!(newest_log(&[base.join("missing")]), None);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn the_log_file_makes_its_folder_and_replaces_an_earlier_run() {
        let root = std::env::temp_dir().join(format!("luna-own-log-{}", std::process::id()));
        let log = root.join("logs").join("play.log");
        let _ = std::fs::remove_dir_all(&root);
        drop(create(&log).unwrap());
        assert!(log.is_file());
        std::fs::write(&log, b"an earlier run").unwrap();
        drop(create(&log).unwrap());
        assert_eq!(std::fs::read(&log).unwrap(), b"");
        let _ = std::fs::remove_dir_all(&root);
    }
}
