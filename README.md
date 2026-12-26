# Forge3D

**Forge3D** is a local, offline-capable, AI-assisted 3D asset creation studio for Windows 11 that integrates directly with Blender.

It is designed for serious, artist-directed and autonomous 3D asset creation without mandatory cloud services, paid APIs, external accounts, or uploading user assets to third parties.

## Current Milestone: Phase 2 (Local AI Image-to-3D Generation — Complete & Verified)

Forge3D combines the Phase 1 / 1.1 native Windows desktop foundation (PySide6, OpenGL 3.3 Core viewport, 9-slot references, Blender 5.2 Live/Background bridge, progressive 8-step potion bottle demo) with the Phase 2 local AI generation stack:

- **Isolated AI Worker (`D:\Forge3D\.venv-ai`)**: Direct `hy3dgen v2.0.2` (`Tencent-Hunyuan/Hunyuan3D-2`) on PyTorch `2.14.1+cu126` with CUDA enabled on RTX 4070 Ti SUPER — completely separate from the desktop UI and Blender.
- **Functioning Model Manager**: Confirmation-gated resumable downloads, SHA-256 & safetensors header verification, disk-space checks, Load/Unload VRAM controls, and zero duplicate HuggingFace caches (`H:\Forge3D\Models`).
- **Multiview Generation Panel**: Real `Hunyuan3D-2mv` parameters (1–4 views, Draft/Balanced/High/Custom presets, seed/randomize, sequential candidates, low-VRAM CPU offload, auto-unload, processed AI input preview, 13-stage progress & peak VRAM telemetry).
- **Non-Destructive Geometry & Blender Integration**: Raw AI meshes preserved untouched; optional cleaned working copy; non-destructive import into `Forge3D_Generated` collection with `Mat_Forge3D_StudioClay`.

- **Primary Model Installed (`H:\Forge3D\Models\tencent\Hunyuan3D-2mv`)**: `4.59 GiB` `fp16` safetensors verified offline (`52.4s` cold load, `~22s` cached reload, `5.3–5.8 GiB` peak VRAM on RTX 4070 Ti SUPER; `26.6s` single-image Balanced, `47.3s` 4-view Balanced, `104.8s` 4-view High).
- **Strict Offline & Cancellation**: Loopback-only socket guard (`FORGE3D_STRICT_OFFLINE=1`) prevents external calls; mid-inference cancellation stops cleanly in `~1.3s` with immediate recovery on the same worker.

## Verified Target Hardware

| Component | Host Specification |
| --- | --- |
| OS | Microsoft Windows 11 Home 10.0.26300 (64-bit) |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (16,376 MiB VRAM, CC 8.9) |
| Driver / CUDA | Driver 595.79 / CUDA Driver 13.2 |
| CPU | AMD Ryzen 9 7900X (12 cores / 24 threads) |
| Memory | 32 GB DDR5 (31.1 GB usable) |
| Blender | Blender 5.2.3 LTS (bundled Python 3.13.13) |
| Desktop Python | Python 3.13.3 in isolated `d:\Forge3D\.venv` |

## Quick Setup & Launch

1. **Create the isolated Python 3.13 environment** (run once):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_venv.ps1
   ```
2. **Launch Forge3D**:
   - Double-click `launch_forge3d.bat`, **or**
   - Run `.\launch_forge3d.ps1` from PowerShell.
3. **Run CLI environment diagnostics**:
   ```powershell
   .\.venv\Scripts\python.exe -m forge3d --diagnostics
   ```
4. **Run automated tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## Default Directories

- Projects: `H:\Forge3D\Projects` (configurable in Settings)
- Exports: `H:\Blender Assets` (configurable in Settings; safe versioned naming prevents overwriting existing assets)
- App Settings & Logs: `%APPDATA%\Forge3D\`

## Privacy & Offline Guarantee

- No mandatory cloud APIs or external accounts.
- No telemetry or asset uploads.
- IPC binds strictly to `127.0.0.1` with a per-session random authentication token.
- Model weights are never downloaded automatically without displaying sizes and requiring explicit user confirmation (Phase 2+).

## Documentation Index

- [MODEL_SETUP.md](MODEL_SETUP.md) — Local model installation, offline layout, `transformers 5.x` compatibility, and troubleshooting
- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, 3-environment isolation, IPC security, and extension points
- [ROADMAP.md](ROADMAP.md) — Phase 1–9 development plan
- [DEVELOPMENT.md](DEVELOPMENT.md) — Developer workflow, coding standards, adding Blender tools
- [DEPENDENCIES.md](DEPENDENCIES.md) — Verified environment, Phase 1 dependencies, Phase 2 AI backend research
- [TESTING.md](TESTING.md) — Test suites and verification checklists
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Live milestone tracker and test results
