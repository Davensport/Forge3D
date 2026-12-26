# Forge3D Testing Guide

## 1. Automated Test Suites

Run the entire suite from `d:\Forge3D`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

| Test Module | Marker | Scope |
| --- | --- | --- |
| `tests/test_config_and_project.py` | unit | `AppSettings` persistence, project scaffold creation/open, atomic save & `.bak` crash recovery, SQLite CRUD, safe non-overwriting export naming |
| `tests/test_references.py` | unit | All 9 slots, anatomical Left/Right metadata, untouched original copy, OpenCV crop/rotate/mirror/background-removal/normalization, consistency warning detection, backend view routing |
| `tests/test_hardware_and_blender_detect.py` | unit | Hardware environment detection, `nvidia-smi` parsing, Blender 5.2 detection |
| `tests/test_tool_registry.py` | unit | Valid/invalid Pydantic parameter validation, allowlist rejection for unknown tools |
| `tests/test_viewport_and_mesh.py` | unit | `OrbitCamera` math/presets/projections, `MeshLoader` GLB/OBJ geometry & stats |
| `tests/test_blender_integration.py` | `blender` | Real headless Blender 5.2 IPC launch, auth token rejection, 8-step Medieval Potion Bottle build, checkpoint save/restore rollback, GLB & BLEND export, `trimesh` verification, clean PID shutdown |
| `tests/test_ui_smoke.py` | `ui` | Offscreen PySide6 `MainWindow` launch, navigation pages, temp project creation, reference slot addition, clean shutdown |
| `tests/test_gl_desktop_validation.py` | `ui` + unit | Dark palette luminance check, regression check banning legacy `glBegin`/`glEnd`, and visible real-GPU OpenGL 3.3 Core desktop validation (grid, resize, orbit/pan/zoom, shading, presets, live Blender 5.2 Medieval Potion Bottle, reference overlay, Ghost & Split comparison) |
| `tests/test_phase2_model_manager.py` | unit | Model catalog completeness, download plan, local HTTP Range cancel/resume (`.part` preservation), SHA-256 & safetensors header verification, safe removal |
| `tests/test_phase2_generation.py` | unit + AI worker | Aspect-preserving 512×512 preprocessing, all 5 multiview routing combinations, zero-dependency Union-Find mesh validator & non-destructive cleanup, 13-stage job runner lifecycle/cancel/OOM/invalid mesh rejection, real `.venv-ai` worker auth/missing-model/crash-recovery |
| `tests/test_phase2_blender_assets.py` | `blender` | Real headless Blender 5.2 asymmetric test totem creation, 4-view orthographic RGBA rendering (`front`/`back`/`left`/`right` distinction), and non-destructive `import_generated_asset` into `Forge3D_Generated` collection with `Mat_Forge3D_StudioClay` |

### Selective Runs

```powershell
# Fast unit tests only
.\.venv\Scripts\python.exe -m pytest -v -m "not blender and not ui"

# Blender 5.2 end-to-end integration test only
.\.venv\Scripts\python.exe -m pytest -v -m blender

# UI smoke test only (offscreen)
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -v -m ui

# Real desktop GPU OpenGL 3.3 Core validation (visible window, NVIDIA GPU)
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest -v tests/test_gl_desktop_validation.py
```

## 2. Manual Phase 1 Verification Checklist

1. Launch via `launch_forge3d.bat` or `.\launch_forge3d.ps1`.
2. Confirm dark studio layout, resizable/collapsible Left, Right, and Bottom panels, and clean typography.
3. Verify Bottom Panel → **Hardware & VRAM** displays live RTX 4070 Ti SUPER VRAM, CPU %, and RAM %.
4. Create a new project in a test directory and verify folder scaffold & `project.db`.
5. Drag-and-drop or browse a reference image into **Front** and **Left** slots; confirm anatomical tooltip and editor dialog (crop, rotate, mirror, background removal, normalize).
6. Navigate to **Blender Connection** and verify Blender 5.2.3 LTS is detected.
7. Launch Blender in **Background Mode**, run the **Medieval Potion Bottle (8 Steps)** demo, verify live viewport updates after each step, test **Pause / Resume**, inspect mesh metrics, save/restore checkpoints, and compare Before/After checkpoint in the viewport.
8. Switch to **Live Mode** (verify safe checkpoint & relaunch opens visible Blender 5.2 with the potion bottle). Edit slightly, click **Sync Manual Edits**, and verify viewport updates.
9. Export `.glb` and `.blend` and confirm existing files in `H:\Blender Assets` are never overwritten.
10. Close Forge3D and confirm the Forge3D-owned Blender process exits cleanly without touching any unrelated Blender instance.
