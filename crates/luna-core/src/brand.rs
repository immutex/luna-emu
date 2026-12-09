//! Single source of truth for Luna's fork identity, binary name, environment
//! prefix, and source-tree guard markers.
//!
//! Renaming or rebranding the workspace touches this module and `Cargo.toml`
//! package names instead of thousands of scattered literals.

/// Display name used in logs, window titles, and diagnostics.
pub const APP_NAME: &str = "Luna";

/// Lowercase identifier used for default cache/data directories and binary name.
pub const APP_ID: &str = "luna";

/// Executable file stem (`luna.exe` on Windows, `luna` on Unix).
pub const BIN_NAME: &str = "luna";

/// Primary environment-variable prefix (`LUNA_*`).
pub const ENV_PREFIX: &str = "LUNA_";

/// Legacy environment-variable prefix accepted transparently as fallback when
/// the corresponding `LUNA_*` variable is unset.
pub const LEGACY_ENV_PREFIX: &str = "LARP_";

/// Source-tree marker file checked by [`crate::policy::ensure_outside_repo`].
pub const ROOT_MARKER: &str = ".luna-root";

/// Legacy source-tree marker also rejected by [`crate::policy::ensure_outside_repo`]
/// so outputs never land in an older clone either.
pub const LEGACY_ROOT_MARKER: &str = ".larp-root";

/// Default window class / title prefix.
pub const WINDOW_TITLE: &str = "Luna";

/// Formats a canonical environment variable name (`LUNA_<SUFFIX>`).
pub fn env_key(suffix: &str) -> String {
    let clean = strip_prefix(suffix);
    format!("{ENV_PREFIX}{clean}")
}

/// Formats the legacy fallback environment variable name (`LARP_<SUFFIX>`).
pub fn legacy_env_key(suffix: &str) -> String {
    let clean = strip_prefix(suffix);
    format!("{LEGACY_ENV_PREFIX}{clean}")
}

/// Strips a leading `LUNA_` or `LARP_` prefix if already present.
pub fn strip_prefix(name: &str) -> &str {
    name.strip_prefix(ENV_PREFIX)
        .or_else(|| name.strip_prefix(LEGACY_ENV_PREFIX))
        .unwrap_or(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_key_normalizes_plain_primary_and_legacy_names() {
        assert_eq!(env_key("HOST_FLOAT"), "LUNA_HOST_FLOAT");
        assert_eq!(env_key("LUNA_HOST_FLOAT"), "LUNA_HOST_FLOAT");
        assert_eq!(env_key("LARP_HOST_FLOAT"), "LUNA_HOST_FLOAT");
        assert_eq!(legacy_env_key("HOST_FLOAT"), "LARP_HOST_FLOAT");
        assert_eq!(legacy_env_key("LUNA_HOST_FLOAT"), "LARP_HOST_FLOAT");
        assert_eq!(legacy_env_key("LARP_HOST_FLOAT"), "LARP_HOST_FLOAT");
    }
}
