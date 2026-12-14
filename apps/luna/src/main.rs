//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

#[path = "report/advisor.rs"]
mod advisor;
#[path = "nvidia/agility.rs"]
mod agility;
#[path = "report/census.rs"]
mod census;
mod copyback;
#[path = "run/fgtools.rs"]
mod fgtools;
#[path = "report/header.rs"]
mod header;
#[path = "report/heap_events.rs"]
mod heap_events;
mod hooks;
#[path = "run/host_name.rs"]
mod host_name;
mod hud_virtual;
#[path = "translate/inspect.rs"]
mod inspect;
mod mips;
#[path = "run/mods.rs"]
mod mods;
#[cfg(windows)]
#[path = "nvidia/nvheap_auto.rs"]
mod nvheap_auto;
#[path = "nvidia/nvprofile.rs"]
mod nvprofile;
mod own_log;
mod pieces;
#[path = "run/run.rs"]
mod run;
#[path = "translate/shader.rs"]
mod shader;
#[path = "report/startup_report.rs"]
mod startup_report;
#[path = "run/subrender.rs"]
mod subrender;
#[path = "translate/translate.rs"]
mod translate;
#[path = "report/ziplogs.rs"]
mod ziplogs;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// The process's allocator: mimalloc v3 (3.3.2, as the `mimalloc` crate
/// bundles it with its default features), whose per-thread heaps keep the
/// translation workers and the recording threads from queueing on the
/// system heap's locks. It replaces no `malloc`: only what goes through
/// Rust's global allocator comes from mimalloc (ours, and the blocks
/// `XMemAllocDefault` takes with `std::alloc::alloc`), while the title's
/// CRT `malloc`, `XMemVirtualAlloc`, the graphics runtime and the driver
/// keep the system's heaps and `VirtualAlloc`, and no block is freed by an
/// allocator other than its own. Its memory comes from `VirtualAlloc` with
/// no fixed address, only a hint from 2 TiB up that falls back to an
/// address the OS picks when that range is taken, so its blocks normally
/// lie above 2^40 as the system heap's do: the same exposure, not a
/// guarantee. Freed pages are scheduled for decommit once the purge delay
/// has passed (`MIMALLOC_PURGE_DELAY`; tuned to 200 ms in `main` when the
/// environment does not say otherwise), and that expiry is checked while
/// the allocator runs or collects, so idle time alone does not promise
/// the memory back.
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// In diagnostics builds every block of ours is counted on its way to
/// mimalloc (`luna_gpu` `copystat`'s memory lines). Only this binary's own
/// `diagnostics` feature selects it: other binaries and the tests, and a
/// build that turns on just `luna-gpu/diagnostics` (feature unification
/// included), leave their allocator uncounted and those counters at zero.
#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: luna_gpu::Counting<mimalloc::MiMalloc> = luna_gpu::Counting(mimalloc::MiMalloc);

#[derive(Parser)]
#[command(
    name = "luna",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Display language (e.g. en, de, fr, es, pl, pt-BR, ru, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory). Without
        /// it, the one chosen in the settings menu, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Small
        /// allocations (<= 256 KiB, e.g. UI/map/gallery thumbnails) keep a
        /// protected 128 MiB reserve above this cap (never exceeding the
        /// native pool) when adapter budget telemetry is available. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        card_budget: Option<u64>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
    /// Bundle the latest logs and settings into a ZIP. Review it for personal information before sharing.
    ZipLogs,
    /// Report startup timings from the latest play.log without starting the game.
    StartupReport {
        /// Use a specific log instead of looking in the usual logs folders.
        #[arg(long, value_name = "FILE")]
        log: Option<PathBuf>,
    },
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Remove the "Larp (shader heap)" profile (requires Administrator).
        #[arg(long, conflicts_with_all = ["mb", "exes"])]
        remove: bool,
        /// Extra executable names to include alongside `larp.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

const MAX_BUDGET_MB: u64 = 1_048_576;

/// Where the title's image is mapped: the base every `At` (the pieces'
/// and the mips') embeds and derefs to, so `at().base`, `at().f(rva)` and
/// `at().g(rva)` (a global's address) read the same at every call site.
#[derive(Clone, Copy)]
pub(crate) struct TitleBase {
    pub(crate) base: usize,
}

impl TitleBase {
    /// A title function's address.
    pub(crate) fn f(&self, rva: usize) -> usize {
        self.base + rva
    }

    /// A title global's address.
    pub(crate) fn g(&self, rva: usize) -> usize {
        self.base + rva
    }
}

/// Returns the first entry in `replacements` whose mapped image bytes at
/// `base + f.rva` differ from `f.entry`.
///
/// # Safety
/// The title image is mapped at `base` and covers every `f.rva..f.rva + f.entry.len()`.
pub(crate) unsafe fn first_different<'a, F: std::borrow::Borrow<luna_game::hooks::Function>>(
    base: usize,
    replacements: &'a [(&'a str, F, usize)],
) -> Option<(&'a str, &'a luna_game::hooks::Function)> {
    replacements.iter().find_map(|(name, f, _)| {
        let f = f.borrow();
        // SAFETY: by the caller's contract.
        let got = unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) };
        (got != f.entry).then_some((*name, f))
    })
}

/// Replaces every entry in `replacements` whole in the image at `base`:
/// the entries are compared by the caller first, and the first failure
/// panics, naming it and what half-way would leave (`half`) — the
/// semantics the all-or-none installers (pieces here, mips and the pager
/// at their own loops) have always had, kept exactly. Call before the
/// title runs.
///
/// # Safety
/// The caller has compared each entry's bytes in the mapped image.
pub(crate) unsafe fn install_replacements<'a>(
    base: usize,
    area: &str,
    half: &str,
    replacements: impl IntoIterator<Item = (&'a str, &'a luna_game::hooks::Function, usize)>,
) {
    for (name, f, hook) in replacements {
        // SAFETY: by the caller's contract.
        match unsafe { luna_loader::replace(base + f.rva, f.entry, hook) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} replaced ({area})", f.rva),
            Err(e) => panic!(
                "{name} at title+{:#x} not replaced after its entry was compared: {e}; {half}",
                f.rva
            ),
        }
    }
}

/// Retargets one direct call site (the colour ramp's two) at `hook` in
/// the image at `base`, with the ramp sites' panic semantics: compared
/// by the caller first, a failure panics naming the site.
///
/// # Safety
/// The caller has compared the site's bytes in the mapped image, and
/// `hook` has the called function's signature.
pub(crate) unsafe fn install_call_site(
    base: usize,
    name: &str,
    site: &luna_game::mips::CallSite,
    hook: usize,
) {
    // SAFETY: by the caller's contract.
    match unsafe { luna_loader::call_site(base + site.rva, &site.bytes, hook) } {
        Ok(()) => tracing::debug!(
            "hook: the colour ramp's call of {name} at title+{:#x} calls the layer (mips)",
            site.rva
        ),
        Err(e) => panic!(
            "the colour ramp's call of {name} at title+{:#x} not changed after it was compared: {e}",
            site.rva
        ),
    }
}

/// A value of `T` at `at` (title memory, any alignment).
///
/// # Safety
/// `at` is readable for `T`.
pub(crate) unsafe fn get<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// `at` is writable for `T`.
pub(crate) unsafe fn put<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

fn parse_budget_mb(value: &str) -> Result<u64, String> {
    let mb = value
        .parse::<u64>()
        .map_err(|_| format!("budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"))?;
    if (1..=MAX_BUDGET_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"
        ))
    }
}

/// `luna run`'s own options in words, for the log header (`header::print`).
fn run_options(
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: usize,
) -> String {
    let mut options = Vec::new();
    match console {
        Some(Console::SeriesX) => options.push("--console series-x".to_owned()),
        Some(Console::SeriesS) => options.push("--console series-s".to_owned()),
        None => options.push("no --console (the settings menu's choice, else Series X)".to_owned()),
    }
    if execute {
        options.push("--execute".to_owned());
    }
    if strict {
        options.push("--strict".to_owned());
    }
    if matches!(unimplemented, Unimplemented::Zero) {
        options.push("--unimplemented zero".to_owned());
    }
    if let Some(mb) = stream_budget {
        options.push(format!("--stream-budget {mb}"));
    }
    if let Some(mb) = card_budget {
        options.push(format!("--card-budget {mb}"));
    }
    if title_args > 0 {
        options.push(format!("{title_args} arguments for the title"));
    }
    options.join(" ")
}

// ABI-verified mimalloc v3 `mi_option_e` IDs (counted in
// `libmimalloc-sys 0.1.49`'s `c_src/mimalloc/v3/include/mimalloc.h`, the
// sys crate `mimalloc 0.1.52` depends on): 15 = `mi_option_purge_delay`,
// 40 = `mi_option_page_commit_on_demand`. No named setter exists in the
// `mimalloc` crate without its `extended` feature, hence the raw FFI.
#[cfg(windows)]
const MI_OPTION_PURGE_DELAY: i32 = 15;
#[cfg(windows)]
const MI_OPTION_PAGE_COMMIT_ON_DEMAND: i32 = 40;

#[cfg(windows)]
unsafe extern "C" {
    fn mi_option_set_default(option: i32, value: std::ffi::c_long);
}

fn main() -> Result<()> {
    // Upstream MiniXS Moonshot v3 tuning: freed pages decommit sooner
    // (purge after 200 ms, not mimalloc's 1000 ms) and page memory commits
    // on demand, together worth ~0.6–0.9 GB of private commit on an 8 GB
    // card there. `mi_option_set_default` leaves any option an explicit
    // `MIMALLOC_*` environment variable already set untouched.
    #[cfg(windows)]
    // SAFETY: updates mimalloc's default option table before worker
    // threads allocate; the IDs above are verified against the bundled
    // mimalloc v3 header (see their comment).
    unsafe {
        mi_option_set_default(MI_OPTION_PURGE_DELAY, 200);
        mi_option_set_default(MI_OPTION_PAGE_COMMIT_ON_DEMAND, 1);
    }
    agility::choose();
    luna_core::logging::init();
    luna_tracy::thread_name("larp-main");
    luna_tracy::wait_for_profiler();
    let cli = Cli::parse();
    luna_core::i18n::initialize(cli.lang.as_deref());
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = view_limit_from_env(
                luna_core::config::env_var_result("VIEW_LIMIT")
                    .ok()
                    .as_deref(),
            ) {
                luna_hle::translate_as_host(n);
            }
            translate::run(
                paths,
                validate,
                pipelines,
                list,
                jobs.map(std::num::NonZeroUsize::get),
            )
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            title_args,
        } => {
            // Before anything else prints: the log's first line is the
            // launcher's contract, so mods/advisor/NvAPI lines land in it.
            own_log::keep();
            // Save the real profile name, then apply the mod alias before
            // querying the driver. Loading `nvapi64.dll` can pull in a
            // `winmm.dll` proxy beside larp.exe as its own dependency.
            // A proxy or mod reads the process' name once, in its
            // `DllMain`, so `LARP_HOST_NAME` (see `host_name::apply`) has to
            // be in place by then, or a patch gated on that name stays off.
            #[cfg(windows)]
            let own = nvprofile::own_name();
            // The real executable path, captured before `LARP_HOST_NAME`
            // masks it: the advisor's fix command names it in full.
            let own_exe = std::env::current_exe().ok();
            let host = execute.then(host_name::apply);
            #[cfg(windows)]
            let heap = nvprofile::query_heap_mb(&own);
            #[cfg(not(windows))]
            let heap = None;
            // Below 1024 MiB: ask Windows once to raise it, then read it again
            // before the device is made (`nvheap_auto.rs`).
            #[cfg(windows)]
            let mut heap = heap;
            #[cfg(windows)]
            if execute && nvheap_auto::apply(nvprofile::startup_heap(), own_exe.as_deref(), &exe) {
                heap = nvprofile::query_heap_mb(&own).or(heap);
            }
            luna_hle::settings::shader_heap_is(heap);
            // The start options chosen in the settings menu, where the
            // environment and the command line leave them.
            let (stream_budget, card_budget) = run::menu_choices(&exe, stream_budget, card_budget);
            if let Some(host) = host {
                advisor::check(heap, own_exe.as_deref());
                mods::load_all(host);
            }
            header::print(&run_options(
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                title_args.len(),
            ));
            run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                &title_args,
            )
        }
        Command::Config => show_config(),
        Command::ZipLogs => ziplogs::run(),
        Command::StartupReport { log } => startup_report::run(log),
        #[cfg(windows)]
        Command::NvProfile { mb, remove, exes } => {
            let names = nvprofile::exe_names(Some(&nvprofile::own_name()), &exes);
            if remove {
                nvprofile::remove()
            } else if let Some(mb) = mb {
                nvprofile::install(mb, &names)
            } else {
                nvprofile::status(&names)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::run_options;
    use crate::{Console, Unimplemented};

    #[test]
    fn run_options_in_words() {
        assert_eq!(
            run_options(
                Unimplemented::Trap,
                false,
                true,
                Some(Console::SeriesS),
                None,
                Some(6144),
                0
            ),
            "--console series-s --execute --card-budget 6144"
        );
        assert_eq!(
            run_options(Unimplemented::Zero, true, false, None, Some(2500), None, 2),
            "no --console (the settings menu's choice, else Series X) --strict --unimplemented zero --stream-budget 2500 2 arguments for the title"
        );
    }
    use super::{Cli, describe_game_dir, parse_budget_mb};
    use clap::Parser;

    #[test]
    fn budget_parser_accepts_positive_values_without_shift_overflow() {
        assert_eq!(parse_budget_mb("1").unwrap(), 1);
        assert_eq!(parse_budget_mb("1048576").unwrap(), 1_048_576);
        assert!(parse_budget_mb("0").is_err());
        assert!(parse_budget_mb("1048577").is_err());
        assert!(parse_budget_mb("18446744073709551615").is_err());
    }

    #[test]
    fn run_budgets_reject_zero_and_values_above_one_tib() {
        for option in ["--stream-budget", "--card-budget"] {
            for value in ["0", "1048577"] {
                let parsed = Cli::try_parse_from(["larp", "run", "game.exe", option, value]);
                assert!(parsed.is_err(), "{option} {value} should be rejected");
            }
        }
        assert!(
            Cli::try_parse_from([
                "larp",
                "run",
                "game.exe",
                "--stream-budget",
                "1048576",
                "--card-budget",
                "1"
            ])
            .is_ok()
        );
    }

    #[cfg(windows)]
    #[test]
    fn nv_profile_remove_rejects_install_and_executable_arguments() {
        for args in [["--mb", "1024"], ["--exe", "other.exe"]] {
            let parsed = Cli::try_parse_from(["larp", "nv-profile", "--remove", args[0], args[1]]);
            assert_eq!(
                parsed.err().unwrap().kind(),
                clap::error::ErrorKind::ArgumentConflict
            );
        }
        assert!(Cli::try_parse_from(["larp", "nv-profile", "--remove"]).is_ok());
        assert!(
            Cli::try_parse_from(["larp", "nv-profile", "--mb", "1024", "--exe", "other.exe"])
                .is_ok()
        );
    }

    #[test]
    fn config_distinguishes_a_game_file_from_its_directory() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(describe_game_dir(Some(dir)), dir.display().to_string());
        assert!(describe_game_dir(Some(&dir.join("Cargo.toml"))).contains("expected a directory"));
    }
}

fn describe_game_dir(path: Option<&std::path::Path>) -> String {
    match path {
        Some(p) if p.is_dir() => p.display().to_string(),
        Some(p) if p.is_file() => format!("{}  (expected a directory, got a file)", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    }
}

fn show_config() -> Result<()> {
    let cfg = luna_core::Config::load()?;
    let game = describe_game_dir(cfg.game_dir.as_deref());
    let tag = luna_core::i18n::language();
    let lang_name = luna_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = luna_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn translate_requires_a_positive_worker_count() {
    let zero = Cli::try_parse_from(["larp", "translate", "--jobs", "0"]);
    assert_eq!(
        zero.err().unwrap().kind(),
        clap::error::ErrorKind::ValueValidation
    );
    assert!(Cli::try_parse_from(["larp", "translate", "--jobs", "1"]).is_ok());
    assert!(Cli::try_parse_from(["larp", "translate"]).is_ok());
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    use anyhow::Context;

    let paths = if paths.is_empty() {
        vec![
            luna_core::Config::load()?
                .game_dir
                .context("no paths given and LARP_GAME_DIR is not set")?,
        ]
    } else {
        paths
    };
    for root in &paths {
        std::fs::metadata(root).with_context(|| format!("opening scan root {}", root.display()))?;
    }
    Ok(paths)
}

#[cfg(test)]
#[test]
fn scans_report_a_missing_root_even_when_another_exists() {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let missing = file.join("missing");
    assert!(default_paths(vec![file.clone()]).is_ok());
    let err = default_paths(vec![file, missing.clone()]).unwrap_err();
    assert!(err.to_string().contains(&*missing.to_string_lossy()));
}

/// Parses the diagnostic null-slot override. Trim shell-added whitespace, as other LARP switches do.
fn view_limit_from_env(value: Option<&str>) -> Option<u32> {
    value.and_then(|value| value.trim().parse().ok())
}

#[cfg(test)]
mod view_limit_tests {
    use super::view_limit_from_env;

    #[test]
    fn view_limit_accepts_shell_whitespace() {
        assert_eq!(view_limit_from_env(Some(" 1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("\t1024\n")), Some(1024));
    }

    #[test]
    fn view_limit_ignores_missing_or_invalid_values() {
        for value in [None, Some(""), Some("   "), Some("abc"), Some("4294967296")] {
            assert_eq!(view_limit_from_env(value), None, "{value:?}");
        }
    }
}
