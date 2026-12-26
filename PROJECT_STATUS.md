# Forge3D Project Status

**Current Phase**: Phase 1 — Foundation & Blender Integration *(Complete — Awaiting Review & Approval)*  
**Last Updated**: 2026-12-26  
**Target Host**: Windows 11 Home 10.0.26300 / RTX 4070 Ti SUPER (16 GB) / Ryzen 9 7900X / 32 GB RAM / Blender 5.2.3 LTS

## Milestone Checklist

- [x] Environment inspection (OS, GPU, drivers, VRAM, RAM, disks, Python, Blender 5.2, Git, VS 2022)
- [x] Core project scaffolding (`pyproject.toml`, `requirements.txt`, `.gitignore`, `scripts/setup_venv.ps1`, Git init)
- [x] Isolated Python 3.13.3 `.venv` setup (`PySide6 6.12.1`, `PyOpenGL 4.0.0`, `numpy 2.5.5`, `trimesh 5.2.6`, `opencv-python 5.1.0.95`, `Pillow 13.0.0`, `pydantic 2.14.4`, `psutil 7.2.2`, `pytest 9.2.0`, `pytest-qt 4.5.0`)
- [x] Documentation (`README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `DEVELOPMENT.md`, `DEPENDENCIES.md`, `TESTING.md`, `PROJECT_STATUS.md`)
- [x] Core infrastructure (`config`, `core`, `hardware`, `project`, `models`)
- [x] Multi-image reference system (`references/`: 9 slots, anatomical convention, OpenCV processing, consistency checks, backend view routing)
- [x] Blender 5.2 add-on (`forge3d_bridge`), authenticated local-only TCP IPC bridge, Tool Registry, 8-step Medieval Potion Bottle
- [x] Interactive OpenGL 3D viewport (`viewport/`: Solid / Material Preview / Wireframe, Persp/Ortho, Compare Ghost/Split, Reference Overlay)
- [x] PySide6 desktop UI & Windows launch scripts (`ui/`, `launch_forge3d.ps1`, `launch_forge3d.bat`)
- [x] Automated test suite passing (**13/13 passed in 6.96s**)

## Verified Test Results

- Command: `$env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\python.exe -m pytest -v`
- Result: **13 passed in 6.96s**
  - `test_blender_integration.py::test_blender_ipc_potion_bottle_checkpoints_and_exports` — PASSED (real Blender 5.2.3 LTS headless IPC, auth rejection, allowlist rejection, 8-step potion bottle build, checkpoint save/restore rollback, GLB & BLEND export, Trimesh reload verification, clean owned-PID shutdown)
  - `test_config_and_project.py` (3 tests) — PASSED
  - `test_hardware_and_blender_detect.py` (2 tests) — PASSED
  - `test_references.py` (2 tests) — PASSED
  - `test_tool_registry.py` (2 tests) — PASSED
  - `test_ui_smoke.py` (1 test) — PASSED
  - `test_viewport_and_mesh.py` (2 tests) — PASSED
- CLI Diagnostics: `.\.venv\Scripts\python.exe -m forge3d --diagnostics` — PASSED
- Launcher Check: `.\launch_forge3d.ps1 -CheckOnly` — PASSED

## Issues Found & Fixed During Phase 1

1. **Windows stdout pipe deadlock in Background Blender mode**: Blender glTF export emits verbose progress to stdout; using an unread `subprocess.PIPE` filled the Windows pipe buffer at Step 7 and blocked Blender. Fixed in `src/forge3d/blender/process.py` by redirecting background stdout/stderr to a temp log file that is read on premature exit and cleaned up on shutdown.
2. **Diagnostics Python path**: `detector.py` called `shutil.which("python")` (which returned Python 3.15 on `PATH`) instead of `sys.executable`. Fixed to report the actual interpreter (`D:\Forge3D\.venv\Scripts\python.exe`).

## Honest Deferred Items (Not Implemented in Phase 1)

- Local image-to-3D AI inference (`Hunyuan3D-2mv`, `Hunyuan3D-2`, `TripoSG`, `Step1X-3D`, `TRELLIS`, `ComfyUI`) — deferred to **Phase 2**.
- Multi-angle standardized renders, depth/normal capture, silhouette overlap scoring, and VLM visual inspection — deferred to **Phase 3**.
- Autonomous refinement loop, headless sculpt alternatives, and region-locked deformation — deferred to **Phase 4**.
- Automated UV unwrapping, PBR texture synthesis, and baking — deferred to **Phase 5**.
- Character base meshes, rigging, weight painting, extended overnight orchestration, and Godot export presets — deferred to **Phases 6–9**.
- Live interactive GUI OpenGL visual check & Live↔Background relaunch manual QA should be performed by the user on the desktop session during Phase 1 review.

## Next Gate

Do **not** begin Phase 2 until Phase 1 is reviewed and approved.
