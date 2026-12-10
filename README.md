<p align="center">
  <img src="assets/logo.png" alt="Luna" width="520">
</p>

# Luna

[![CI](https://github.com/immutex/luna-emu/actions/workflows/ci.yml/badge.svg)](https://github.com/immutex/luna-emu/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

Luna is a compatibility layer that runs an Xbox Series title natively on Windows, from game files you supply yourself. It is a fork of LarpCity's larp compatibility layer. The fork tracks upstream, ports its fixes and pull requests, and keeps the code reorganized into smaller files with a larger test suite.

This repository contains no game files, game code, or game assets. Luna is not affiliated with or endorsed by any game developer or publisher, including Microsoft. The project exists to study how the console graphics and system APIs map to their PC equivalents, for interoperability and education. Run it only with games you lawfully own.

## Luna compared with Larp

Measured on the same machine (RTX 5060 8 GB, Ryzen 5 5500X3D, 32 GB RAM), same game folder, same settings (Series S profile, DLSS balanced, frame generation 2x), one profiling run each on 2026-12-10. Only gameplay frames count (over 1,000 draws per frame). The upstream run was its first ever on this machine, so its caches were cold. The routes driven differ, so treat the FPS gap as indicative rather than exact.

| Metric | Larp (upstream) | Luna |
|---|---|---|
| Median gameplay FPS | 19.4 | 26.4 |
| Median frame time | 51.5 ms | 37.9 ms |
| CPU time preparing a frame | 13.1 ms | 4.3 ms |
| Peak VRAM in use | 6,382 MB | 6,169 MB |
| Frame generation timer resets | 86 | 5 |
| Binary size | 18.4 MB | 16.9 MB |
| Tests in the tree | 1,357 | 1,705 |
| Largest source file | 19,697 lines | 2,599 lines |

Shader translation over the full title corpus produces identical results on both: 26,148 programs, with the same DXIL emission counts per stage. Luna translated the corpus faster in a side-by-side run (202 s vs 230 s, both runs contended by a live game session).

## What Luna does

- Runs the title on Windows in Series S or Series X profiles, with DLSS, FSR, and frame generation through Streamline or FSR.
- Translates console shaders to DXIL on your machine, then reuses cached shaders and compiled pipelines on later runs. A warm startup reaches the first rendered frame in well under a minute.
- Gives you a settings menu during play (F10), custom keyboard and mouse controls, keyboard driving, and DualSense support.
- Records enough in its log to diagnose a run after the fact: build and exe hash, OS, CPU, GPU, chosen options, VRAM use, and per-queue timing when card times are on.
- Ships the tools used for the comparison above: `zip-logs` for a shareable log bundle, `startup-report` for startup timings, `translate` for offline shader translation, and analysis scripts under `tools/` (`frame-report`, `measure`, `queue-report`).
- Offers a fixed benchmark flight (`LARP_BENCH_ROUTE=downtown`) so frame times can be compared across builds on the same route, at the same time of day, in the same weather.

## Quick start

You need your own copy of the game. No game content is included here.

From source, on Windows 10 or 11 x64 with the Rust toolchain from `rust-toolchain.toml` and the Windows 10/11 SDK:

```powershell
cargo build --release -p luna
```

Copy `target\release\luna.exe` into the `bin\` folder of a Larp package (a release zip, or your existing runtime folder, which provide `shader-replace\`, `dlss\`, `streamline\`, and `D3D12\`). Point the package at your game folder once, then launch with `series-s.cmd` (8 to 12 GB VRAM cards) or `series-x.cmd` (16 GB and up). On NVIDIA, raise the shader heap once from an administrator PowerShell:

```powershell
.\bin\luna.exe nv-profile --mb 2048
```

Use `--mb 1024` on 8 GB cards. Full setup steps, including the integrated graphics fix for laptops, are in [docs/setup-and-quickstart.md](docs/setup-and-quickstart.md).

## Reporting a problem

Generate a log bundle and attach it to an issue, with your GPU, driver version, CPU, RAM, and profile (`series-s` or `series-x`):

```powershell
& "C:\path\to\Larp\bin\luna.exe" zip-logs
```

Check the bundle before sharing. It redacts common profile paths, but look at file names and contents anyway. For security issues, do not open a public issue with exploit details. See [SECURITY.md](SECURITY.md) for the private reporting path.

## Documentation

| Guide | Contents |
|---|---|
| [Setup and quick start](docs/setup-and-quickstart.md) | Folder layout, first run, save migration |
| [Troubleshooting and crash codes](docs/troubleshooting-and-crashes.md) | Exit codes, device-removed fixes, common errors |
| [Controls and input](docs/controls-and-input.md) | Keyboard and mouse, controllers, `controls.ini` |
| [Environment variables](docs/environment-variables.md) | Every `LARP_*` and `LUNA_*` switch |
| [Benchmark route](docs/benchmark-route.md) | The fixed flight and how to measure a lap |
| [Releases](docs/releases.md) | Which package to download, verifying a download |

## Legal

Luna is open-source software, licensed under the GPL-3.0-or-later. See [LICENSE](LICENSE). It is built on LarpCity's larp compatibility layer and the projects that layer credits, including VIctory and the original larp by CNF. Check the laws that apply to you. Nothing here grants rights to any game, and no game material is distributed with this project.
