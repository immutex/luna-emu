# ADR-0002: Fork Brand Identity (`luna`) and `LUNA_*` / `LARP_*` Compatibility

- **Status**: Accepted
- **Context**: Rebranding the fork from `larp` to `luna` risked breaking existing user launcher scripts, CI environments, and `%LOCALAPPDATA%` setups that still export `LARP_*` environment variables or `.larp-root` markers.
- **Decision**:
  1. Centralize all brand constants in `crates/luna-core/src/brand.rs` (`APP_NAME`, `APP_ID`, `BIN_NAME`, `ENV_PREFIX="LUNA_"`, `LEGACY_ENV_PREFIX="LARP_"`).
  2. Route environment lookups through `luna_core::config::{env_var, env_var_os, env_var_result}` backed by the injectable `EnvSource` trait (`OsEnv` / `MapEnv`). Every lookup checks `LUNA_<KEY>` first and transparently falls back to `LARP_<KEY>`.
  3. Unify boolean parsing in `luna_core::config::{parse_bool_default_off, parse_bool_default_on}` so whitespace and case (`0`/`off`/`false`/`no` vs `1`/`on`/`true`/`yes`) behave identically across all crates.
  4. Protect both `.luna-root` and `.larp-root` in `luna_core::policy::ensure_outside_repo`.
- **Consequences**: Existing `LARP_*` batch scripts continue working with zero breakage while new scripts and documentation standardize on `LUNA_*` and `luna.exe`.
