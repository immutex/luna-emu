# ADR-0004: Deep GPU Subsystem Modules and Title-Hook Inversion

- **Status**: Accepted
- **Context**: `crates/luna-gpu` grew into several multi-thousand-line files (`host.rs` ~19.7k LOC, `draw.rs` ~8.5k, `descriptor/host.rs` ~6.0k, `texevents.rs` ~4.7k) coupled via ~1,500 process-global statics and circular raw-pointer callbacks. Meanwhile, `luna-hle` depended directly on `luna-game`, and `luna-gpu/src/dof.rs` hardcoded title build `1.0.2.1` RVAs.
- **Decision**:
  1. Organize `luna-gpu` around five deep subsystem modules with explicit boundaries and testable seams:
     - `host/` (`retirement`, `flights`, `present`, `list`, `seh`, `device`)
     - `upload/` (`UploadBroker`, `StagingAllocator`, `CopySink`, `DirtyPageTracker` with `DirtyWindow` RAII)
     - `textures/` (`TextureStreamer`, `MipStreamEvent`, `TextureCopySink`, `DescriptorMirror`)
     - `descriptors/` (`DescriptorSpace`, `TableCompiler`, `DescriptorBackend`)
     - `pipeline/` (`PipelineStore`, `PreloadObserver`, preserving PR `#376` `blobs.rs`)
  2. Invert title-specific hooks behind a `TitleAdapter` composition root in `apps/luna` and trait ports (`TitleSettingsPort`, `TitleInputPort`, `TitleDofHooks`) in `luna-hle` / `luna-gpu`, eliminating the `luna-hle -> luna-game` dependency.
- **Consequences**: Subsystem state machines can be unit-tested deterministically without a D3D12 device or live game process, while hot paths retain zero-overhead static dispatch / `OnceLock` singletons in production.
