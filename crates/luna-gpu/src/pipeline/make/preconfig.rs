use super::*;

/// The pipeline worker count asked for in the settings file's `[layer]`
/// `preload_threads`, set once at startup (`larp run` reads it there, as it
/// reads `keep_graphics_pipelines`). `LARP_PRELOAD_THREADS` (or
/// `LARP_PRELOAD_CPU`) still wins over it in [`worker_count`].
pub(super) static PRELOAD_THREADS: OnceLock<Option<String>> = OnceLock::new();

/// Sets the settings file's pipeline worker count before any host pipelines
/// are created, as [`configure_graphics_pipeline_residency`] sets residency.
pub fn configure_preload_threads(value: Option<String>) {
    let _ = PRELOAD_THREADS.set(value);
}

pub(super) fn configured_preload_threads() -> Option<&'static str> {
    PRELOAD_THREADS.get().and_then(|v| v.as_deref())
}

pub(super) struct SystemCommit {
    pub(super) used: u64,
    pub(super) limit: u64,
    /// The commit limit the page files can grow to: the limit and what
    /// they can still grow ([`page_file_growth`]), read at one moment.
    /// Windows extends a page file below its maximum on demand, so part of
    /// it is commit the limit does not show yet (#2446); and as a file
    /// grows, the limit takes what the growth gives up, so the sum stays
    /// what it was and an older reading of it holds against a fresh limit.
    pub(super) ceiling: u64,
}

/// One page file: its size now, the most Windows may grow it to, and the
/// free space on its volume (all bytes).
#[derive(Clone, Copy, Debug)]
pub(super) struct PageFile {
    pub(super) size: u64,
    pub(super) most: u64,
    pub(super) volume_free: u64,
}

/// How much `files` can still grow: per file, its maximum less its size
/// now, never more than its volume's free space (a volume shared by two
/// files is counted once).
pub(super) fn growth_of(files: &[(PageFile, char)]) -> u64 {
    let mut per_volume: Vec<(char, u64, u64)> = Vec::new();
    for &(f, volume) in files {
        let grows = f.most.saturating_sub(f.size);
        match per_volume.iter_mut().find(|v| v.0 == volume) {
            Some(v) => v.1 = v.1.saturating_add(grows),
            None => per_volume.push((volume, grows, f.volume_free)),
        }
    }
    per_volume.iter().fold(0u64, |sum, &(_, grows, free)| {
        sum.saturating_add(grows.min(free))
    })
}

/// The drive letter of a page file named as the system names it
/// (`\??\C:\pagefile.sys`).
pub(super) fn page_file_volume(name: &str) -> Option<char> {
    let path = name.strip_prefix("\\??\\").unwrap_or(name);
    let mut chars = path.chars();
    match (chars.next(), chars.next()) {
        (Some(letter), Some(':')) if letter.is_ascii_alphabetic() => {
            Some(letter.to_ascii_uppercase())
        }
        _ => None,
    }
}

/// [`SystemCommit::ceiling`], `limit` (read now) and [`page_file_growth`]
/// added, read at most once every [`super::residency::COMMIT_SAMPLE_INTERVAL`]:
/// the guard is refreshed from pipeline workers every
/// [`super::residency::DRAWN_COMMIT_CHECK_STRIDE`] pipelines kept, and the
/// page files' query with a free-space query per volume is not for every one
/// of those. The sum, not the growth, is kept: a page file that grows after
/// the reading moves commit from the growth to the limit, and a kept growth
/// added to the fresh limit would count it twice.
pub(super) fn commit_ceiling_cached(limit: u64) -> u64 {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    cached(
        &LAST,
        Instant::now(),
        super::residency::COMMIT_SAMPLE_INTERVAL,
        || limit.saturating_add(page_file_growth()),
    )
}

/// The value in `cell` if it was read less than `every` before `now`, else
/// `read()`, kept with `now`. Readers that find it due at once wait on the
/// lock and take the one fresh reading.
pub(super) fn cached<T: Copy>(
    cell: &Mutex<Option<(Instant, T)>>,
    now: Instant,
    every: Duration,
    read: impl FnOnce() -> T,
) -> T {
    let mut last = cell.lock_or_poison();
    match *last {
        Some((at, value)) if now.saturating_duration_since(at) < every => value,
        _ => {
            let value = read();
            *last = Some((now, value));
            value
        }
    }
}

/// How much the system's page files can still grow (`SystemPageFileInformationEx`:
/// each file's size now and maximum, a system-managed one's included),
/// capped by its volume's free space. 0 if it cannot be read: the reading
/// without it, the safe side.
pub(super) fn page_file_growth() -> u64 {
    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *const u16,
    }
    #[repr(C)]
    struct PageFileInformationEx {
        next_entry_offset: u32,
        total_size: u32,
        total_in_use: u32,
        peak_usage: u32,
        page_file_name: UnicodeString,
        minimum_size: u32,
        maximum_size: u32,
    }
    const SYSTEM_PAGE_FILE_INFORMATION_EX: u32 = 144;
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQuerySystemInformation(
            class: u32,
            info: *mut std::ffi::c_void,
            length: u32,
            returned: *mut u32,
        ) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            root: *const u16,
            free_to_caller: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    // SAFETY: a plain query into a local.
    let page = unsafe {
        let mut info: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut info);
        u64::from(info.dwPageSize)
    };
    /// `STATUS_INFO_LENGTH_MISMATCH`: the buffer is too small for the list.
    const LENGTH_MISMATCH: i32 = 0xC000_0004_u32 as i32;
    // u64s keep the entries (pointers inside) aligned. 4 KiB holds about a
    // hundred files; a longer list is asked for again in a buffer its size.
    let mut buffer = vec![0u64; 512];
    let mut returned = 0u32;
    let mut status = 0;
    for _ in 0..3 {
        // SAFETY: the buffer and its byte length describe writable memory.
        status = unsafe {
            NtQuerySystemInformation(
                SYSTEM_PAGE_FILE_INFORMATION_EX,
                buffer.as_mut_ptr().cast(),
                (buffer.len() * 8) as u32,
                &mut returned,
            )
        };
        if status != LENGTH_MISMATCH {
            break;
        }
        let wanted = (returned as usize).div_ceil(8).max(buffer.len() * 2);
        buffer = vec![0u64; wanted];
    }
    if status < 0 || returned == 0 || page == 0 {
        tracing::debug!(
            status = format_args!("{status:#x}"),
            returned,
            "pipelines: the page files' sizes are not read; the commit guard counts no growth"
        );
        return 0;
    }
    let bytes = (returned as usize).min(buffer.len() * 8);
    let base = buffer.as_ptr().cast::<u8>();
    let mut files = Vec::new();
    let entries = entry_offsets(bytes, size_of::<PageFileInformationEx>(), |at| {
        // SAFETY: inside the buffer: `entry_offsets` asks only where a whole
        // entry fits; its first field, 8-aligned.
        unsafe { base.add(at).cast::<u32>().read() }
    });
    for at in entries {
        // SAFETY: an entry the system wrote inside the buffer, 8-aligned.
        let entry = unsafe { &*base.add(at).cast::<PageFileInformationEx>() };
        // SAFETY: the name the system points the entry at, `length` bytes.
        let name = unsafe {
            String::from_utf16_lossy(std::slice::from_raw_parts(
                entry.page_file_name.buffer,
                usize::from(entry.page_file_name.length) / 2,
            ))
        };
        if let Some(volume) = page_file_volume(&name) {
            let root: Vec<u16> = format!("{volume}:\\").encode_utf16().chain([0]).collect();
            let mut free = 0u64;
            // SAFETY: a NUL-terminated root and a local to write.
            let known = unsafe {
                GetDiskFreeSpaceExW(
                    root.as_ptr(),
                    &mut free,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            } != 0;
            let file = PageFile {
                size: u64::from(entry.total_size) * page,
                most: u64::from(entry.maximum_size) * page,
                volume_free: if known { free } else { 0 },
            };
            files.push((file, volume));
        } else if !UNNAMED_SAID.swap(true, Ordering::Relaxed) {
            // The system names page files `\??\X:\...`; one named another
            // way (a volume device path) has its growth not counted.
            tracing::debug!(name = %name, "pipelines: a page file named without a drive letter; its growth is not counted");
        }
    }
    growth_of(&files)
}

pub(super) static UNNAMED_SAID: AtomicBool = AtomicBool::new(false);

/// Where the entries of a list the system wrote lie: `bytes` long, entries
/// of `entry` bytes, each giving (`next`, from its place) how far on the
/// next one begins (0: the last). Only entries that fit whole are given;
/// an offset that would not move past the entry (a loop or an overlap)
/// ends the walk.
pub(super) fn entry_offsets(bytes: usize, entry: usize, next: impl Fn(usize) -> u32) -> Vec<usize> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at.checked_add(entry).is_some_and(|end| end <= bytes) {
        out.push(at);
        let step = next(at) as usize;
        if step < entry {
            break;
        }
        at += step;
    }
    out
}

impl SystemCommit {
    pub(super) fn sample() -> Option<Self> {
        let (used, limit) = crate::host::system_commit()?;
        Some(Self {
            used,
            limit,
            ceiling: commit_ceiling_cached(limit),
        })
    }

    /// What the page files can still grow by, as of [`Self::ceiling`].
    pub(super) fn growable(&self) -> u64 {
        self.ceiling.saturating_sub(self.limit)
    }

    /// The commit still to be had: up to the limit the page files can grow
    /// to (Windows grows them as commit nears the limit); never less than
    /// up to the limit now.
    pub(super) fn headroom(&self) -> u64 {
        self.ceiling.max(self.limit).saturating_sub(self.used)
    }

    pub(super) fn report(&self, threshold: u64, phase: &str) {
        let used_mib = self.used >> 20;
        let limit_mib = self.limit >> 20;
        let page_file_can_grow_mib = self.growable() >> 20;
        let headroom_mib = self.headroom() >> 20;
        if self.headroom() < threshold {
            tracing::warn!(
                phase,
                used_mib,
                limit_mib,
                page_file_can_grow_mib,
                headroom_mib,
                warning_below_mib = threshold >> 20,
                "resident graphics pipelines: Windows commit headroom is low. Close other apps, check the Windows page file, or disable pipeline retention and restart."
            );
        } else {
            tracing::info!(
                phase,
                used_mib,
                limit_mib,
                page_file_can_grow_mib,
                headroom_mib,
                "resident graphics pipelines: Windows system commit"
            );
        }
    }
}
