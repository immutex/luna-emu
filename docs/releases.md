# Releases

## Channels

| Channel | Who it is for |
|---|---|
| Windows (NVIDIA) | NVIDIA GPUs on Windows |
| Windows (AMD) | AMD Radeon GPUs on Windows. Use this build, not the NVIDIA one. |
| Linux/Proton | Linux, SteamOS, and Proton with vkd3d-proton |

Version numbers are `MAJOR.MINOR.PATCH`: patch releases carry fixes, minor releases add features, major releases may break compatibility.

## Files in each release

| File | Use it when |
|---|---|
| `luna-vX.Y.Z-windows-nvidia-FULL.zip` | NVIDIA, first install. Complete ready-to-run `Larp\` folder. |
| `luna-vX.Y.Z-windows-nvidia-UPDATE.zip` | NVIDIA, updating an existing `Larp\` folder. Replaces `bin\luna.exe` only. |
| `luna-vX.Y.Z-windows-amd-FULL.zip` / `-UPDATE.zip` | Same, for AMD Radeon. |
| `luna-vX.Y.Z-linux-proton-FULL.zip` / `-UPDATE.zip` | Same, for Linux/Proton. |

The FULL zip is the whole package (`configure.cmd`, `series-x.cmd`, `series-s.cmd`, `bin\luna.exe`, `bin\dlss\`, `bin\fsr\`, `bin\D3D12\`, `bin\shader-replace\`). No game files are included. You supply your own game folder.

## Updating

Extract an UPDATE zip over your existing `Larp\` folder. Saves, settings, and caches stay where they are. Starting from an empty `cache\` forces a full shader recompile, so keep the folder.

Windows pipeline blobs are stored per adapter, driver version, and PIX mode (`cache\pipelines\blobs-windows-v1-<adapter>-<driver>-plain`), so a driver update starts a clean blob folder instead of colliding with older drivers. You can move `cache\pipelines` to another drive with `LARP_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `settings.ini`.

## Shader and pipeline cache label

Every release notes state what updating does to your cache:

| Label | Meaning |
|---|---|
| **NONE** | No recompile. Drop-in `luna.exe` update. |
| **PARTIAL** | Pipelines for new or changed features are created on first launch. The existing shader cache is reused. |
| **FULL** | The shader translator or replacement shaders changed. First launch recompiles all shaders and pipelines, which can take a while. Keep your `cache\` folder; it is invalidated automatically. |

## Verifying a download

Release notes may list a SHA-256 for the archive, and GitHub shows a digest for each uploaded asset. Hash the downloaded archive before extracting it: the ZIP hash is not the hash of `bin\luna.exe` inside it.

PowerShell:

```powershell
Get-FileHash .\the-file.zip -Algorithm SHA256
```

Linux:

```bash
sha256sum the-file.zip
```
