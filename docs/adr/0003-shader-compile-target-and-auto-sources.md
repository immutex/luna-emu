# ADR-0003: Shader `CompileTarget` Snapshot and Build-Time `sources()` Generation

- **Status**: Accepted
- **Context**: Historically, adding a new Rust module under `crates/luna-shader/src/` required manually updating `sources()` in `lib.rs`, and both `shader_cache.rs` and `pipeline/manifest.rs` independently queried 9 global getters (`view_heap_limit`, `host_uses_wave32`, `host_nvidia`, `host_float_bits`, etc.) to compute cache identities — causing drift risk whenever a new lowering knob was introduced.
- **Decision**:
  1. Generate `luna_shader::sources()` automatically in `crates/luna-shader/build.rs` by scanning `src/**/*.rs` (excluding `emit/by_hash/*.rs` and `emit/sites/table.rs`) and emitting `cargo:rerun-if-changed`.
  2. Encapsulate all shader-translation target parameters in an immutable, `Hash`-able `luna_shader::CompileTarget` struct with a deterministic `cache_fingerprint()` consumed by both `shader_cache` and `pipeline::manifest`.
  3. Split monolithic shader lowering (`emit/lower.rs`) and bitcode optimization (`emit/bitcode/opt.rs`) into cohesive submodules without altering emitted DXIL bytes.
- **Consequences**: Stale shader cache reuse from unregistered source files or forgotten capability flags becomes structurally impossible.
