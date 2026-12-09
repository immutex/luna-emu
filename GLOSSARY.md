# Luna Architecture Glossary

Canonical domain vocabulary and crate boundaries for the **Luna** Xbox Series compatibility layer.

## Workspace Crates

| Crate | Responsibility | Key Entrypoints |
| --- | --- | --- |
| `apps/luna` | CLI front end (`luna.exe`), title runner, offline shader translator, mod loader | `main`, `run`, `translate`, `mods` |
| `crates/luna-core` | Fork identity (`brand`), unified `LUNA_`/`LARP_` env/config (`config`), repo-guard (`policy`), title-agnostic schemas (`title`), logging, i18n | `brand`, `config`, `title::TitleAdapter`, `switch` |
| `crates/luna-pe` | PE/COFF image parsing for console executables and DLLs | `PeImage` |
| `crates/luna-loader` | Native PE loader, import resolver, TLS/SEH setup, detour patching | `Loader`, `detour` |
| `crates/luna-formats` | Console binary formats: BCPack textures, XMA audio, GFX/tile layouts | `bcpack`, `xma`, `texture` |
| `crates/luna-shader` | GFX10 (RDNA2) ISA decoder, IR, DXIL emitter, bitcode optimizer, `dxil.dll` validator | `CompileTarget`, `emit::translate`, auto-generated `sources()` |
| `crates/luna-gpu` | Xbox D3D12.X → host D3D12 runtime: host flights, retirement, uploads, textures, descriptors, pipelines, raytracing, upscalers, overlay | `host/`, `upload/`, `textures/`, `descriptors/`, `pipeline/`, `rt` |
| `crates/luna-hle` | Title-agnostic Xbox OS/WinRT/XDK/DirectStorage/input/audio emulation & F10 settings runtime | `dstorage`, `audio`, `settings` |
| `crates/luna-pipeline` | Shared offline/runtime pipeline descriptor serialization | `pipeline` |
| `crates/luna-game` | Title-specific RVAs, detours, build `1.0.2.1` DoF table, settings catalog, controller prompts | `DefaultTitleAdapter`, `hooks`, `settings`, `dof` |
| `crates/luna-tracy` | Optional Tracy profiler instrumentation (`--features tracy`) | `zone!`, `frame_mark` |

## Core Runtime Subsystems (`luna-gpu`)

- **`host/` (`device`, `flights`, `list`, `present`, `retirement`, `seh`)**: D3D12 device/adapter init (including PR `#376` Windows PSO identity), async GPU flight scheduling and landing, command-list recording (`HostList`), swapchain presentation (`Presenter`/`Meter`), flight-fenced COM retirement/reaper, and SEH title-memory copy helpers.
- **`upload/` (`heapfeed`, `ownedslab`, `pieces`, `staging`, `watch`)**: Unified CPU-to-GPU upload and write-watch subsystem with parallel Write-Combined staging fills (`heapfeed`) and zero-allocation RAII `DirtyWindow` write-watch scoping.
- **`textures/` (`events`, `heap`, `mips`, `send`, `streamed`)**: Streamed texture events, mip residency budgeting, and graphics-queue texture upload/copy drains.
- **`descriptors/` (`heap`, `host`, `stage`, `slotfree`, `tablefill`)**: Title-to-host descriptor heap translation, staging, slot reclamation, and decoupled heap-drop hook broadcasts (`register_heap_drop_hook`) breaking reverse coupling into `draw` and `memory`.
- **`pipeline/` (`blobs`, `created`, `host`, `make`, `manifest`, `samplers`)**: Shader translation caching and PR `#376`-scoped PSO blob persistence keyed directly on `luna_shader::CompileTarget`.
