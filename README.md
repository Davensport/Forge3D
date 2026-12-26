# Forge3D

**Forge3D** is a local, offline-capable, AI-assisted 3D asset creation studio for Windows 11 that integrates directly with Blender.

It is designed for serious, artist-directed and autonomous 3D asset creation without mandatory cloud services, paid APIs, external accounts, or uploading user assets to third parties.

## Current Milestone: Phase 1 (Foundation & Blender Integration)

Phase 1 delivers the native Windows desktop foundation:

- **PySide6 Desktop Studio**: Dark charcoal workspace with resizable/collapsible panels, persistent layout, high-DPI scaling, and clean creative-software ergonomics.
- **Interactive 3D Viewport**: Genuine OpenGL viewport supporting orbit/pan/zoom, Solid / Material Preview / Wireframe shading, orthographic & perspective views, Before/After checkpoint comparison, and Reference Image overlay.
- **Multi-Image Reference System**: 9 clearly labeled slots (Front, Back, Left, Right, Top, Bottom, 3/4 Front, 3/4 Rear, Detail), anatomical Left/Right convention, drag-and-drop & clipboard paste, non-destructive OpenCV processing (crop, rotate, mirror, background removal, scale normalization), proportion consistency warnings, and transparent backend view routing.
- **Blender 5.2 LTS Integration**: Custom `forge3d_bridge` add-on communicating over authenticated localhost-only TCP IPC (`127.0.0.1`, ephemeral port, 256-bit token, strict tool allowlist). Supports both **Live GUI** and **Background Headless** execution, mode switching via synchronized checkpoint/relaunch, and PID-scoped Emergency Stop.
- **Progressive Medieval Potion Bottle Demo**: Real 8-step `bmesh` modeling pipeline (curved glass flask, fluting & foot rim, elixir liquid, forged brass neck rings & rivets, shoulder clasps, carved cork stopper, crimson wax seal, and 5 Principled BSDF materials) used to exercise live updates, pause/resume/cancel, checkpoint restoration, and GLB/BLEND export.
- **Project Management & Diagnostics**: Atomic saves with `.bak` crash recovery, SQLite job/operation/checkpoint history, safe non-overwriting exports, hardware/VRAM monitoring, and readable diagnostics.

> **Honest Scope Note**: Phase 1 does **not** include local AI inference or an autonomous VLM agent. Future Phase 2+ features (local image-to-3D generation, AI vision inspection, autonomous refinement loops) are represented honestly in the UI as disabled/upcoming controls with no fabricated outputs.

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

- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, 3-environment isolation, IPC security, and extension points
- [ROADMAP.md](ROADMAP.md) — Phase 1–9 development plan
- [DEVELOPMENT.md](DEVELOPMENT.md) — Developer workflow, coding standards, adding Blender tools
- [DEPENDENCIES.md](DEPENDENCIES.md) — Verified environment, Phase 1 dependencies, Phase 2 AI backend research
- [TESTING.md](TESTING.md) — Test suites and verification checklists
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Live milestone tracker and test results
