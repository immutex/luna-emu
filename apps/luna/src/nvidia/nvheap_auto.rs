//! Raise NVIDIA's shader heap by itself at the start of `luna run`.
//!
//! The driver's 512 MiB default is a known cause of `0x887A0005` Device Lost
//! (#2925, #3281). `luna nv-profile --mb 2048` fixes it, but it needs an
//! Administrator shell and most players never see the advisor's line: they
//! only see the game close. A driver update can also put the setting back to
//! the default while the profile stays in place, so a player who fixed it
//! once crashes again without having changed anything.
//!
//! So when `luna run` reads less than 2048 MiB for this `larp.exe`, it runs
//! `luna nv-profile --mb 2048` as Administrator itself (Windows asks once
//! with its own prompt), waits for it, and reads the heap again before the
//! device is made. Refusing the prompt only leaves things as they were: the
//! advisor still says how to do it by hand. `LARP_NO_ADVISOR=1` turns this
//! off together with the advisor.

/// The size asked for, MiB.
pub const AUTO_MB: u32 = 2048;

/// Whether to offer the fix for the heap `luna run` read at the start
/// (`nvprofile::startup_heap`: the size, none for the driver's default, and
/// whether the read is this program's own profile).
pub fn should_offer(read: Option<(Option<u32>, bool)>, no_advisor: Option<&str>) -> bool {
    if no_advisor.is_some_and(|v| v.trim() == "1") {
        return false;
    }
    // No NVIDIA driver, or a basename lookup that found another profile:
    // nothing to say for certain, so nothing is changed.
    let Some((mb, true)) = read else { return false };
    mb.is_none_or(|mb| mb < AUTO_MB)
}

/// `nv-profile --mb 2048`, with the title's executable named too when it is
/// one (as the settings menu does), so both are in the profile.
pub fn params(title: Option<&std::path::Path>) -> String {
    let mut params = format!("nv-profile --mb {AUTO_MB}");
    if let Some(name) = title
        .and_then(|t| t.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        && name.to_ascii_lowercase().ends_with(".exe")
        && !name.contains('"')
    {
        params.push_str(&format!(" --exe \"{name}\""));
    }
    params
}

#[cfg(windows)]
mod elevate {
    use std::ffi::c_void;

    #[repr(C)]
    #[allow(non_snake_case)]
    struct ShellExecuteInfo {
        cbSize: u32,
        fMask: u32,
        hwnd: *mut c_void,
        lpVerb: *const u16,
        lpFile: *const u16,
        lpParameters: *const u16,
        lpDirectory: *const u16,
        nShow: i32,
        hInstApp: *mut c_void,
        lpIDList: *mut c_void,
        lpClass: *const u16,
        hkeyClass: *mut c_void,
        dwHotKey: u32,
        hIconOrMonitor: *mut c_void,
        hProcess: *mut c_void,
    }

    const SEE_MASK_NOCLOSEPROCESS: u32 = 0x0000_0040;
    const SEE_MASK_NOASYNC: u32 = 0x0000_0100;
    const SW_HIDE: i32 = 0;
    const WAIT_OBJECT_0: u32 = 0;

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn ShellExecuteExW(info: *mut ShellExecuteInfo) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
        fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    /// Runs `exe params` as Administrator and waits up to `ms`. The exit
    /// code, or none if it was not started (the prompt refused) or did not
    /// end in time.
    pub fn run_as_admin(exe: &std::path::Path, params: &str, ms: u32) -> Option<u32> {
        let wide = |t: &str| t.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (verb, file, params) = (wide("runas"), wide(&exe.to_string_lossy()), wide(params));
        // SAFETY: plain data; every pointer is null or set below.
        let mut info: ShellExecuteInfo = unsafe { std::mem::zeroed() };
        info.cbSize = size_of::<ShellExecuteInfo>() as u32;
        info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC;
        info.lpVerb = verb.as_ptr();
        info.lpFile = file.as_ptr();
        info.lpParameters = params.as_ptr();
        info.nShow = SW_HIDE;
        // SAFETY: the structure is sized and its strings are zero-ended and
        // live through the call.
        if unsafe { ShellExecuteExW(&mut info) } == 0 || info.hProcess.is_null() {
            return None;
        }
        let mut code = u32::MAX;
        // SAFETY: the process handle ShellExecuteExW returned, closed once.
        unsafe {
            let ended = WaitForSingleObject(info.hProcess, ms) == WAIT_OBJECT_0;
            let read = ended && GetExitCodeProcess(info.hProcess, &mut code) != 0;
            CloseHandle(info.hProcess);
            read.then_some(code)
        }
    }

    #[test]
    fn the_structure_has_windows_size() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<ShellExecuteInfo>(), 112);
        #[cfg(target_pointer_width = "32")]
        assert_eq!(size_of::<ShellExecuteInfo>(), 60);
    }
}

/// At the start of `luna run`: raise the heap if [`should_offer`], with
/// `exe` the real `larp.exe` (taken before `LARP_HOST_NAME` masks it).
/// True if `nv-profile` ran and said it was set; the caller reads it again.
#[cfg(windows)]
pub fn apply(
    read: Option<(Option<u32>, bool)>,
    exe: Option<&std::path::Path>,
    title: &std::path::Path,
) -> bool {
    if !should_offer(
        read,
        luna_core::config::env_var_result("NO_ADVISOR")
            .ok()
            .as_deref(),
    ) {
        return false;
    }
    let Some(exe) = exe else { return false };
    println!(
        "nvidia         shader heap below {AUTO_MB} MiB (a cause of 0x887A0005 crashes): asking Windows to set {AUTO_MB} MiB as Administrator"
    );
    match elevate::run_as_admin(exe, &params(Some(title)), 120_000) {
        Some(0) => {
            println!("nvidia         shader heap set to {AUTO_MB} MiB");
            true
        }
        Some(code) => {
            println!("nvidia         shader heap not set: luna nv-profile ended with {code}");
            false
        }
        None => {
            println!(
                "nvidia         shader heap not set: the Administrator prompt was refused or did not finish"
            );
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn offered_only_for_a_small_heap_in_this_programs_own_profile() {
        assert!(should_offer(Some((None, true)), None));
        assert!(should_offer(Some((Some(512), true)), None));
        assert!(should_offer(Some((Some(1024), true)), None));
        assert!(!should_offer(Some((Some(2048), true)), None));
        // Another profile answered the basename lookup: not ours to change.
        assert!(!should_offer(Some((None, false)), None));
        // No NVIDIA driver.
        assert!(!should_offer(None, None));
    }

    #[test]
    fn the_advisors_switch_turns_it_off() {
        assert!(!should_offer(Some((None, true)), Some("1")));
        assert!(should_offer(Some((None, true)), Some("0")));
    }

    #[test]
    fn the_title_executable_is_named_too() {
        assert_eq!(params(None), "nv-profile --mb 2048");
        assert_eq!(
            params(Some(Path::new(r"D:\games\game_scarlett_master.exe"))),
            "nv-profile --mb 2048 --exe \"game_scarlett_master.exe\""
        );
        assert_eq!(
            params(Some(Path::new(r"D:\games\title.xex"))),
            "nv-profile --mb 2048"
        );
    }
}
