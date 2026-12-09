# Luna Architecture Glossary

Canonical domain vocabulary and crate boundaries for the **Luna** Xbox Series compatibility layer (forked and reorganized from `larp`).

## Workspace Crates

| Crate | Responsibility | Key Seams / Entrypoints |
| --- | --- | --- |
| `apps/luna` | CLI front end (`luna.exe`), title runner, offline shader translator, mod loader | `main`, `run`, `translate`, `mods`, `TitleAdapter` |
| `crates/luna-core` | Fork identity (`brand`), unified environment/config (`config`), repo-guard (`policy`), logging, i18n | `brand`, `EnvSource` (`OsEnv`/`MapEnv`), `RuntimeConfig`, `switch` |
| `crates/luna-pe` | PE/COFF image parsing for console executables and DLLs | `PeImage` |
| `crates/luna-loader` | Native PE loader, import resolver, TLS/SEH setup, detour patching | `Loader` |
| `crates/luna-formats` | Console binary formats: BCPack textures, XMA audio, GFX/tile layouts | `bcpack`, `xma`, `texture` |
| `crates/luna-shader` | GFX10 (RDNA2) ISA decoder, IR, DXIL emitter, bitcode optimizer, `dxil.dll` validator | `CompileTarget`, `emit::translate`, `sources()` (auto-generated) |
| `crates/luna-gpu` | Xbox D3D12.X → host D3D12 translation runtime: host flights, retirement, uploads, textures, descriptors, pipelines, raytracing, upscalers, overlay | `host/`, `upload/`, `textures/`, `descriptors/`, `pipeline/`, `rt` |
| `crates/luna-hle` | High-level OS/WinRT/XDK/DirectStorage/input/audio emulation & F10 settings runtime | `TitleSettingsPort`, `TitleInputPort`, `dstorage`, `audio`, `settings` |
| `crates/luna-pipeline` | Shared offline/runtime pipeline descriptor serialization | `pipeline` |
| `crates/luna-game` | Title-specific RVAs, detours, settings catalog, controller prompts, and decoders | `TitleAdapter` |
| `crates/luna-tracy` | Optional Tracy profiler instrumentation (`--features tracy`) | `zone!`, `frame_mark` |

## Core Runtime Concepts

- **Flight (`host::flights`)**: One GPU submission batch paired with a monotonically increasing fence value (`FlightId`). Resources, staging slices, and descriptors created or touched by a flight stay alive until `RetirementGate` observes GPU completion of that fence.
- **Retirement Gate (`host::retirement`)**: Tracks `started` vs `finished` flight fence values, queues deferred COM/resource releases, and drains them asynchronously via a bounded reaper thread so the title's submit thread never stalls on `IUnknown::Release`.
- **Upload Broker (`upload`)**: Unified CPU-to-GPU upload pipeline combining dynamic staging slabs (`staging`), owned copy slabs (`ownedslab`), piece uploads (`pieces`), dirty-page tracking (`DirtyPageTracker` / `watch`), and coalesced heap-feed packing (`heapfeed`).
- **Texture Streamer (`textures`)**: Coordinates streamed mip residency events (`MipStreamEvent`), host texture realization (`Hosted::texture`), descriptor mirroring (`DescriptorMirror`), and VRAM budget eviction under a single lock hierarchy.
- **Descriptor Space (`descriptors`)**: Translates title GPU descriptor heaps and views into host D3D12 heaps (`DescriptorSpace`), compiles bind tables (`TableCompiler`), and recycles staged descriptor slots across flights.
- **Compile Target (`luna_shader::CompileTarget`)**: Immutable, hashable snapshot of host GPU shader-translation capabilities (`wave32`, `nvidia`, `native_f16`, `host_float_bits`, `view_heap_limit`, `view_title_limit`, `loop_limit`, `opt_flags`). Both `shader_cache` and `pipeline::manifest` hash its fingerprint directly.
- **PSO Blob Scoping (PR `#376`)**: Native Windows D3D12 PSO cache blobs (`pipeline::blobs`) are strictly scoped by `(adapter LUID/PCI ID, driver version, PIX attached)` so mismatched driver/adapter blobs are never fed back to D3D12.
- **Title Adapter (`TitleAdapter`)**: Outermost composition seam injecting title-specific detours, settings catalogs, and hooks into generic `luna-hle` / `luna-gpu` runtimes without inverting crate dependencies.
