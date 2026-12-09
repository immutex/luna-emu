# ADR-0004: Modular GPU Subsystems and Title-Hook Inversion

- **Status**: Accepted
- **Context**: `crates/luna-gpu` grew into multi-thousand-line monoliths (`host.rs` ~20.7k LOC) with circular raw-pointer teardown hooks into `draw` and `memory`, while `luna-hle` depended directly on `luna-game` and `luna-gpu/src/dof.rs` hardcoded build `1.0.2.1` shader hashes.
- **Decision**:
  1. Organize `luna-gpu` around cohesive subsystem directories with zero-overhead runtime boundaries:
     - `host/` (`device`, `flights`, `list`, `present`, `retirement`, `seh`)
     - `upload/` (`heapfeed`, `ownedslab`, `pieces`, `staging`, `watch`, zero-allocation `DirtyWindow` RAII guard)
     - `textures/` (`events`, `heap`, `mips`, `send`, `streamed`)
     - `descriptors/` (`heap`, `host`, `stage`, `slotfree`, `tablefill`, decoupled `register_heap_drop_hook`)
  2. Move build `1.0.2.1` `dof.rs` to `luna-game`, define title-agnostic contracts in `luna-core::title` (`SettingsCatalog`, `Function`, `SettingsManagerSpec`, `SpatialAudioSpec`, `TitleAdapter`), remove `luna-game` from `luna-hle`'s production dependencies, and inject `DefaultTitleAdapter` at the `apps/luna` startup root.
- **Consequences**: Crate dependencies stay strictly acyclic (`apps/luna -> luna-game -> luna-core`, `apps/luna -> luna-hle -> luna-gpu -> luna-core`), zero ceremonial wrapper layers sit on hot paths, and each GPU subsystem is cleanly scoped.
