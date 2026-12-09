# ADR-0001: Strict Native Windows PSO Blob Scoping

- **Status**: Accepted (Hard Invariant — inherited from upstream PR `#376`)
- **Context**: D3D12 `ID3D12PipelineState::GetCachedBlob()` outputs driver- and hardware-specific binary blobs. Reusing a blob across different adapters, driver versions, or PIX attach states causes silent driver crashes, `DXGI_ERROR_DEVICE_REMOVED`, or corrupted shaders.
- **Decision**: Native Windows PSO blob directories under `<cache>/pipelines/` MUST be scoped by complete host identity `(adapter, driver version, PIX state)`. Legacy unscoped Windows blob directories are ignored on disk; incomplete host identity falls back to in-memory-only reuse and never writes unscoped blobs to disk.
- **Verification**: `cargo test -p luna-gpu --lib legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory` MUST always pass and is enforced in CI.
