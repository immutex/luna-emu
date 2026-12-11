#[cfg(not(feature = "diagnostics"))]
use super::after::*;
#[cfg(not(feature = "diagnostics"))]
use super::alloc::*;
#[cfg(not(feature = "diagnostics"))]
use super::before::*;
#[cfg(not(feature = "diagnostics"))]
use super::constants::*;
use super::consts::*;
#[cfg(not(feature = "diagnostics"))]
use super::counts::*;
#[cfg(not(feature = "diagnostics"))]
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
#[cfg(not(feature = "diagnostics"))]
use super::saver::*;
#[cfg(not(feature = "diagnostics"))]
use super::session::*;
#[cfg(not(feature = "diagnostics"))]
use super::writer::*;
use super::*;

pub(super) fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

pub(super) fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG.get_or_init(read_config).as_ref()
}

pub(super) fn read_config() -> Option<Config> {
    let list = luna_core::config::env_var_result("RECORD").ok()?;
    let mut watch = Vec::new();
    for entry in list.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let (hash, mode) = entry.split_once(':').unwrap_or((entry, ""));
        let hash = hash.trim().trim_start_matches("0x").to_ascii_lowercase();
        let mode = mode.trim();
        if !matches!(hash.len(), 8 | 16)
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || !matches!(mode, "" | "c")
        {
            tracing::warn!(
                "LARP_RECORD: {entry:?} is not 8 or 16 hex digits with an optional :c; left out"
            );
            continue;
        }
        watch.push(Watch {
            prefix: hash,
            textures: mode != "c",
        });
    }
    if watch.is_empty() {
        tracing::warn!("LARP_RECORD: names no program, the pass recorder is off");
        return None;
    }
    let crop = luna_core::config::env_var_result("RECORD_CROP").ok().and_then(|v| {
        let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let ok = f.len() == 4
            && f.iter().all(|x| (0.0..=1.0).contains(x))
            && f[2] > 0.0
            && f[3] > 0.0
            && f[0] + f[2] <= 1.0 + 1e-6
            && f[1] + f[3] <= 1.0 + 1e-6;
        if !ok {
            tracing::warn!("LARP_RECORD_CROP: {v:?} is not x,y,w,h in fractions of a texture, textures are copied whole");
        }
        ok.then(|| [f[0], f[1], f[2], f[3]])
    });
    let mb = |name: &str, default: u64| var(name, default).max(1) << 20;
    let c = Config {
        watch,
        first: var("LARP_RECORD_FIRST", 4u32).max(1),
        copies: var("LARP_RECORD_COPIES", 64u32),
        consts: var("LARP_RECORD_CONSTANTS", 512u32),
        ring: mb("LARP_RECORD_RING_MB", 2048),
        flash: luna_core::config::env_var_os("RECORD_FLASH").is_some_and(|v| v == "1"),
        crop,
        depth: var("LARP_RECORD_DEPTH", 1u32) != 0,
        pool: mb("LARP_RECORD_POOL_MB", 1024),
        chunk: mb("LARP_RECORD_CHUNK_MB", 128),
        backlog: mb("LARP_RECORD_BACKLOG_MB", 1536),
        session_cap: var("LARP_RECORD_TOGGLE_GB", 40u64).max(1) << 30,
    };
    let watched: Vec<String> = c
        .watch
        .iter()
        .map(|w| format!("{}{}", w.prefix, if w.textures { "" } else { ":c" }))
        .collect();
    tracing::debug!(
        "pass recorder (LARP_RECORD): watching {}; the first {} executions of each a frame in full; {} frames kept, \
         ring {} MiB, at most {} texture copies and {} constant ranges ({} bytes each) a frame; flash detector {}; \
         {} saves at most, {} frames apart; toggle pool {} MiB in chunks of {} MiB, backlog {} MiB, {} GiB a session; \
         crop {}, depth textures {}; F8 starts and stops continuous recording",
        watched.join(", "),
        c.first,
        RING_FRAMES,
        c.ring >> 20,
        c.copies,
        c.consts,
        CONST_MAX,
        if c.flash {
            format!(
                "on ({} rows, {} columns, a block jumps by more than {} from both neighbours that agree within {}, {} \
                 block(s))",
                FLASH_ROWS, FLASH_COLUMNS, JUMP, AGREE, FLASH_BLOCKS
            )
        } else {
            "off".to_owned()
        },
        MOST_SAVES,
        REARM,
        c.pool >> 20,
        c.chunk >> 20,
        c.backlog >> 20,
        c.session_cap >> 30,
        c.crop.map_or_else(
            || "none".to_owned(),
            |f| format!("{:?} (textures of {} texels or more a side)", f, CROP_MIN)
        ),
        if c.depth { "copied whole" } else { "left out" },
    );
    Some(c)
}

/// Whether the recorder is on (`LARP_RECORD` names a program).
pub fn on() -> bool {
    config().is_some()
}

/// The watched entry a stage of `p` matches first, and whether any entry it
/// matches wants textures.
pub(super) fn watched(p: &HostPipeline) -> Option<(usize, bool)> {
    let c = config()?;
    let mut found = None;
    let mut textures = false;
    for s in &p.stages {
        let hash = s.shader.hash.as_bytes();
        for (i, w) in c.watch.iter().enumerate() {
            if hash.len() >= w.prefix.len()
                && hash[..w.prefix.len()].eq_ignore_ascii_case(w.prefix.as_bytes())
            {
                found.get_or_insert(i);
                textures |= w.textures;
            }
        }
    }
    found.map(|i| (i, textures))
}

// ----------------------------------------------------------------------------
// Counts
