//! Where the user's files live: each from its environment variable, else
//! the default.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::brand;
use crate::policy::ensure_outside_repo;

/// Environment-variable lookup seam with two adapters:
/// [`OsEnv`] for production and [`MapEnv`] for deterministic tests.
pub trait EnvSource {
    fn var_os(&self, key: &str) -> Option<OsString>;

    fn var(&self, key: &str) -> Option<String> {
        self.var_os(key).and_then(|v| v.into_string().ok())
    }
}

/// Production adapter reading the process environment.
#[derive(Debug, Default, Clone, Copy)]
pub struct OsEnv;

impl EnvSource for OsEnv {
    fn var_os(&self, key: &str) -> Option<OsString> {
        std::env::var_os(key)
    }
}

/// In-memory adapter for pure unit tests without mutating process environment.
#[derive(Debug, Default, Clone)]
pub struct MapEnv(HashMap<String, OsString>);

impl MapEnv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, key: impl Into<String>, value: impl Into<OsString>) -> Self {
        self.0.insert(key.into(), value.into());
        self
    }

    pub fn set(&mut self, key: impl Into<String>, value: impl Into<OsString>) {
        self.0.insert(key.into(), value.into());
    }
}

impl EnvSource for MapEnv {
    fn var_os(&self, key: &str) -> Option<OsString> {
        self.0.get(key).cloned()
    }
}

/// Looks up `LUNA_<suffix>` first, falling back transparently to `LARP_<suffix>`.
/// Accepts plain suffixes (`"HOST_FLOAT"`) as well as prefixed names (`"LUNA_HOST_FLOAT"` / `"LARP_HOST_FLOAT"`).
pub fn env_var_os_with(env: &impl EnvSource, name: &str) -> Option<OsString> {
    let primary = brand::env_key(name);
    if let Some(v) = env.var_os(&primary) {
        return Some(v);
    }
    let legacy = brand::legacy_env_key(name);
    env.var_os(&legacy)
}

/// String version of [`env_var_os_with`] against an explicit [`EnvSource`].
pub fn env_var_with(env: &impl EnvSource, name: &str) -> Option<String> {
    env_var_os_with(env, name).and_then(|v| v.into_string().ok())
}

/// Looks up `LUNA_<name>` in the process environment, falling back to `LARP_<name>`.
pub fn env_var_os(name: &str) -> Option<OsString> {
    env_var_os_with(&OsEnv, name)
}

/// String version of [`env_var_os`].
pub fn env_var(name: &str) -> Option<String> {
    env_var_with(&OsEnv, name)
}

/// Drop-in `Result<String, VarError>` equivalent of [`env_var`] for callers
/// migrating off `std::env::var("LARP_*")`.
pub fn env_var_result(name: &str) -> std::result::Result<String, std::env::VarError> {
    match env_var_os(name) {
        Some(v) => v.into_string().map_err(std::env::VarError::NotUnicode),
        None => Err(std::env::VarError::NotPresent),
    }
}

/// Unified boolean parser for opt-in flags (default `false`):
/// `1`/`on`/`true`/`yes` -> `true`; `0`/`off`/`false`/`no`/empty/unset -> `false`.
pub fn parse_bool_default_off(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let v = v.trim();
        v == "1"
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// Unified boolean parser for default-on flags (default `true`):
/// `0`/`off`/`false`/`no` -> `false`; everything else (including unset) -> `true`.
pub fn parse_bool_default_on(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        let v = v.trim();
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title (`LUNA_GAME_DIR` / `LARP_GAME_DIR`).
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data (`LUNA_CACHE_DIR` / `LARP_CACHE_DIR`). Always outside the
    /// repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep, persistent local storage
    /// (`LUNA_DATA_DIR` / `LARP_DATA_DIR`). Never inside the cache, which may be deleted at
    /// any time.
    pub data_dir: PathBuf,
}

impl Config {
    /// Loads configuration from the process environment.
    pub fn load() -> Result<Self> {
        Self::load_with(&OsEnv)
    }

    /// Loads configuration from an explicit [`EnvSource`].
    pub fn load_with(env: &impl EnvSource) -> Result<Self> {
        let env_path = |k: &str| env_var_os_with(env, k).and_then(|v| env_path_value(&v));
        let cache_dir = env_path("CACHE_DIR").map_or_else(|| default_dir_with(env, "cache"), Ok)?;
        let data_dir = env_path("DATA_DIR").map_or_else(|| default_dir_with(env, "data"), Ok)?;
        Ok(Config {
            game_dir: env_path("GAME_DIR"),
            cache_dir,
            data_dir,
        })
    }

    /// Returns `<cache>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// What asked for a pipelines folder other than `<cache>/pipelines`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelinesFrom {
    /// `LARP_PIPELINE_CACHE_DIR`.
    Env,
    /// `pipeline_cache_dir` in the title's settings file.
    Settings,
}

/// The pipelines folder asked for and what asked: the environment's
/// (`LARP_PIPELINE_CACHE_DIR`) before the settings file's
/// (`pipeline_cache_dir`). An empty value, or `default` in the file, asks
/// for none: `<cache>/pipelines` is then the folder.
pub fn pipelines_override(
    env: Option<&OsStr>,
    setting: Option<&str>,
) -> Option<(PathBuf, PipelinesFrom)> {
    // Surrounding spaces and quotes go, as cmd keeps them (`set X="D:\a b"`);
    // a value that is no Unicode is taken as it is.
    let env = env.map(|v| v.to_str().map_or(v, |s| OsStr::new(unquoted(s))));
    if let Some(dir) = env.filter(|v| !v.is_empty()) {
        return Some((PathBuf::from(dir), PipelinesFrom::Env));
    }
    let dir = setting
        .map(unquoted)
        .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("default"))?;
    Some((PathBuf::from(dir), PipelinesFrom::Settings))
}

fn unquoted(value: &str) -> &str {
    value.trim().trim_matches('"').trim()
}

/// An environment value as a path: surrounding spaces and quotes go, as cmd
/// keeps them (`set LARP_CACHE_DIR="D:\my cache"`); a value that is no
/// Unicode is taken as it is. Empty after that, as unset.
fn env_path_value(v: &OsStr) -> Option<PathBuf> {
    let v = v.to_str().map_or(v, |s| OsStr::new(unquoted(s)));
    if v.is_empty() {
        None
    } else {
        Some(PathBuf::from(v))
    }
}

/// Returns `dir` as an absolute path, creating it, after checking that it is
/// outside the source tree: a cache folder kept elsewhere than under the
/// cache's root.
pub fn cache_dir_at(dir: &Path) -> Result<PathBuf> {
    let dir = std::path::absolute(dir).with_context(|| format!("resolving {}", dir.display()))?;
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// `%LOCALAPPDATA%/luna/<name>` (elsewhere the XDG or home cache).
fn default_dir_with(env: &impl EnvSource, name: &str) -> Result<PathBuf> {
    let base = default_base(
        env.var_os("LOCALAPPDATA").as_deref(),
        env.var_os("XDG_CACHE_HOME").as_deref(),
        env.var_os("HOME").as_deref(),
    )
    .context("cannot determine a user directory; set LUNA_CACHE_DIR and LUNA_DATA_DIR")?;
    Ok(base.join(brand::APP_ID).join(name))
}

/// The folder [`default_dir_with`] is under: `LOCALAPPDATA`, else
/// `XDG_CACHE_HOME`, else `.cache` in `HOME`. A value that is empty or not
/// absolute is as unset (the XDG base directory rule), so the folders are
/// never made relative to whatever folder luna was started in.
fn default_base(
    local: Option<&std::ffi::OsStr>,
    xdg: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    let absolute = |v: Option<&std::ffi::OsStr>| v.map(PathBuf::from).filter(|p| p.is_absolute());
    absolute(local)
        .or_else(|| absolute(xdg))
        .or_else(|| absolute(home).map(|h| h.join(".cache")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(v: &str) -> Option<&OsStr> {
        Some(OsStr::new(v))
    }

    #[test]
    fn neither_asks_for_no_pipelines_folder() {
        assert_eq!(pipelines_override(None, None), None);
    }

    #[test]
    fn the_environment_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), None),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(None, Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"E:\larp\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn the_environment_wins_over_the_settings_file() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn an_empty_environment_value_is_as_unset() {
        assert_eq!(pipelines_override(env(""), None), None);
        assert_eq!(
            pipelines_override(env(""), Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"E:\larp\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn default_or_nothing_in_the_settings_file_is_as_unset() {
        for nothing in ["", "   ", "default", "Default", " default ", "\"\""] {
            assert_eq!(pipelines_override(None, Some(nothing)), None, "{nothing:?}");
        }
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some("default")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_value_is_trimmed_and_unquoted() {
        assert_eq!(
            pipelines_override(None, Some("  \"E:\\my cache\\pipelines\" ")),
            Some((
                PathBuf::from(r"E:\my cache\pipelines"),
                PipelinesFrom::Settings
            ))
        );
    }

    /// cmd keeps the quotes of `set LARP_PIPELINE_CACHE_DIR="D:\my pso"` and
    /// the space before `&&`; the variable is read as the file's value is.
    #[test]
    fn the_environment_value_is_trimmed_and_unquoted() {
        for value in ["\"D:\\my pso\"", "D:\\my pso ", " \"D:\\my pso\" "] {
            assert_eq!(
                pipelines_override(env(value), None),
                Some((PathBuf::from(r"D:\my pso"), PipelinesFrom::Env)),
                "{value:?}"
            );
        }
        // Quotes alone are as unset.
        assert_eq!(pipelines_override(env("\"\""), None), None);
    }

    /// A plain, unquoted value passes through byte-identical.
    #[test]
    fn a_plain_environment_value_is_taken_as_it_is() {
        assert_eq!(
            env_path_value(OsStr::new(r"D:\pso")),
            Some(PathBuf::from(r"D:\pso"))
        );
    }

    /// cmd keeps the quotes of `set LARP_CACHE_DIR="D:\my pso"`; the value is
    /// read as `pipelines_override` reads it, and quotes alone are as unset.
    #[test]
    fn an_environment_path_value_is_trimmed_and_unquoted() {
        assert_eq!(
            env_path_value(OsStr::new("\"D:\\my pso\"")),
            Some(PathBuf::from(r"D:\my pso"))
        );
        assert_eq!(env_path_value(OsStr::new("\"\"")), None);
    }

    /// A folder of this test's own under the system's temporary folder.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("luna-core-config-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_cache_folder_elsewhere_is_created_and_absolute() {
        let root = scratch("made");
        let made = cache_dir_at(&root.join("a").join("pipelines"))
            .expect("a folder under the temporary folder");
        assert!(made.is_absolute());
        assert!(made.is_dir());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cache_folder_that_cannot_be_made_is_refused() {
        let root = scratch("refused");
        std::fs::create_dir_all(&root).expect("the scratch folder");
        let file = root.join("a-file");
        std::fs::write(&file, b"").expect("the scratch file");
        assert!(cache_dir_at(&file.join("pipelines")).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An empty `XDG_CACHE_HOME` (exported blank by some session scripts)
    /// or `LOCALAPPDATA` is as unset, and a relative one is ignored, as the
    /// XDG base directory rule asks: the folders must not land relative to
    /// the current folder.
    #[cfg(unix)]
    #[test]
    fn an_empty_or_relative_base_folder_is_as_unset() {
        let home = env("/home/u");
        let cache = Some(PathBuf::from("/home/u/.cache"));
        assert_eq!(default_base(None, env(""), home), cache);
        assert_eq!(default_base(env(""), None, home), cache);
        assert_eq!(default_base(env(""), env(""), home), cache);
        assert_eq!(default_base(None, env("cache"), home), cache);
        assert_eq!(default_base(None, None, env("")), None);
        assert_eq!(
            default_base(None, env("/xdg"), home),
            Some(PathBuf::from("/xdg"))
        );
        assert_eq!(
            default_base(env("/local"), env("/xdg"), home),
            Some(PathBuf::from("/local"))
        );
    }

    #[cfg(windows)]
    #[test]
    fn an_empty_or_relative_base_folder_is_as_unset_windows() {
        let home = env(r"C:\Users\u");
        let cache = Some(PathBuf::from(r"C:\Users\u\.cache"));
        assert_eq!(default_base(None, env(""), home), cache);
        assert_eq!(default_base(env(""), None, home), cache);
        assert_eq!(default_base(None, env("cache"), home), cache);
        assert_eq!(default_base(None, None, env("")), None);
        assert_eq!(
            default_base(env(r"C:\Local"), None, home),
            Some(PathBuf::from(r"C:\Local"))
        );
    }

    #[test]
    fn a_cache_folder_inside_the_source_tree_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("pipelines-never-made");
        assert!(cache_dir_at(&inside).is_err());
        assert!(!inside.exists());
    }

    #[test]
    fn env_var_with_prefers_luna_and_falls_back_to_legacy_larp() {
        let env = MapEnv::new()
            .with("LARP_HOST_FLOAT", "1")
            .with("LUNA_CACHE_DIR", r"D:\luna\cache")
            .with("LARP_CACHE_DIR", r"D:\legacy\cache")
            .with("LOCALAPPDATA", r"C:\Users\test\AppData\Local");
        assert_eq!(env_var_with(&env, "HOST_FLOAT").as_deref(), Some("1"));
        assert_eq!(env_var_with(&env, "LUNA_HOST_FLOAT").as_deref(), Some("1"));
        assert_eq!(
            env_var_with(&env, "CACHE_DIR").as_deref(),
            Some(r"D:\luna\cache")
        );
        let cfg = Config::load_with(&env).expect("load_with");
        assert_eq!(cfg.cache_dir, PathBuf::from(r"D:\luna\cache"));
        assert_eq!(
            cfg.data_dir,
            PathBuf::from(r"C:\Users\test\AppData\Local\luna\data")
        );
    }

    #[test]
    fn unified_bool_parsers_handle_whitespace_and_case() {
        assert!(!parse_bool_default_off(None));
        assert!(!parse_bool_default_off(Some(" 0 ")));
        assert!(parse_bool_default_off(Some(" YES ")));
        assert!(parse_bool_default_on(None));
        assert!(parse_bool_default_on(Some("1")));
        assert!(!parse_bool_default_on(Some(" Off ")));
    }
}
