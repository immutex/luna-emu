<p align="center">
  <img src="assets/logo.png" alt="Luna" width="520">
</p>

# Luna

[![CI](https://github.com/immutex/luna-emu/actions/workflows/ci.yml/badge.svg)](https://github.com/immutex/luna-emu/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

Luna is a Windows compatibility layer for running an Xbox Series title natively from game files you supply. It is a fork of LarpCity's larp (built on VIctory and the original larp by CNF) that tracks upstream fixes while cutting frame preparation time and keeping the codebase split into smaller modules.

> [!IMPORTANT]
> This repository contains no game files, game code, or game assets. Luna is not affiliated with or endorsed by any game developer or publisher, including Microsoft. Use it only with software you lawfully own, and check the laws that apply where you live. Licensed under [GPL-3.0-or-later](LICENSE).

## Benchmarks

All three runs were recorded on the same PC (RTX 5060 8 GB, Ryzen 5 5500X3D, 32 GB RAM, Windows 11, Series S profile) against the same game folder. Gameplay windows cover frames with more than 1,000 draws.

- Luna (2026-12-14, 3 h 14 min, 1,219 gameplay windows): 1080p, DLSS Balanced, FG 3x, full textures, 100% draw/crowd/traffic, hardware RT low.
- Larp upstream (2026-12-10, cold first run): 1080p, DLSS Balanced, FG 2x.
- VODKA v0.7.0 (2026-12-13, 2 min captured log, 7 gameplay windows): 1920x1200, DLSS Performance, FG 2x, hardware RT off, textures 2 levels down, uniform low quality, 80% draw, 75% crowd, 50% traffic, with `LARP_D3D12_DRED=hw` and ASI hooks loaded.

| Metric | Luna | Larp (upstream) | VODKA v0.7.0 |
|---|---:|---:|---:|
| Median gameplay FPS (base) | 27.4 | 19.4 | 13.5 |
| Median frame time | 36.5 ms | 51.5 ms | 73.8 ms |
| 95th percentile present interval | 41.6 ms | n/a | 251.2 ms |
| CPU time preparing a frame | 3.3 ms | 13.1 ms | 10.9 ms |
| Peak VRAM in use | 6,443 MB | 6,382 MB | 5,265 MB |
| Frame generation timer resets | 0 (3 h 14 min) | 86 | 66 (2 min) |
| Hitch warnings (>100 ms stalls) | 0 (3 h 14 min) | n/a | 117 (2 min) |
| Binary size | 18.5 MB | 18.4 MB | 27.8 MB |
| Tests in tree | 2,327 | 1,357 | n/a |
| Largest non-test source file | 3,094 lines | 19,697 lines | n/a |

Routes and settings differed across runs, so treat these figures as indicative. Luna ran full textures and hardware RT low for over three hours with no crashes or hitch warnings at 91% median GPU utilization. VODKA's lower peak VRAM reflects RT off and textures lowered two levels; even at those settings it hit regular ~200 ms stalls (and averaged 20.5 FPS with 2,308 hitch warnings across a 20-minute RT-off session on the same PC).

Full-corpus shader translation produces identical output to upstream across all 26,148 programs (202 s vs 230 s in a contended side-by-side run).

## Features

- Supports Series S and Series X profiles with DLSS, FSR, and Streamline or FSR frame generation.
- Translates console shaders to DXIL locally and caches compiled pipelines per GPU, driver, and PIX mode.
- Uses a dedicated raw-input thread for mouse and keyboard, with an in-game settings menu (F10), keyboard driving, and DualSense triggers and haptics.
- Includes `zip-logs`, `startup-report`, `translate`, a fixed benchmark flight (`LARP_BENCH_ROUTE=downtown`), and log analysis scripts in `tools/`.

## Quick start

Build on Windows 10 or 11 x64 using the Rust toolchain in `rust-toolchain.toml` and the Windows 10/11 SDK:

```powershell
cargo build --release -p luna
```

Copy `target\release\luna.exe` into the `bin\` folder of your runtime package (which supplies `shader-replace\`, `dlss\`, `streamline\`, and `D3D12\`). Point the package at your game folder once, then start with `series-s.cmd` (8 to 12 GB VRAM) or `series-x.cmd` (16 GB and up).

On NVIDIA cards, raise the driver shader heap once from an elevated PowerShell (`--mb 1024` on 8 GB cards):

```powershell
.\bin\luna.exe nv-profile --mb 2048
```

See [docs/setup-and-quickstart.md](docs/setup-and-quickstart.md) for full setup and laptop iGPU notes.

## Reporting a problem

Attach a log bundle along with your GPU, driver version, CPU, RAM, and profile (`series-s` or `series-x`):

```powershell
& "C:\path\to\Larp\bin\luna.exe" zip-logs
```

Review the bundle before uploading. Common profile paths are redacted automatically, though file names and custom paths can still slip through. Report security issues privately per [SECURITY.md](SECURITY.md).

## Documentation

| Guide | Contents |
|---|---|
| [Setup and quick start](docs/setup-and-quickstart.md) | Folder layout, first run, save migration |
| [Troubleshooting and crash codes](docs/troubleshooting-and-crashes.md) | Exit codes, device-removed fixes, common errors |
| [Controls and input](docs/controls-and-input.md) | Keyboard and mouse, controllers, `controls.ini` |
| [Environment variables](docs/environment-variables.md) | Every `LARP_*` and `LUNA_*` switch |
| [Benchmark route](docs/benchmark-route.md) | The fixed flight and how to measure a lap |
| [Releases](docs/releases.md) | Package selection and download verification |
