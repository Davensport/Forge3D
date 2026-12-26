# Forge3D Dependencies & Compatibility Matrix

## 1. Verified Host Environment (Measured 2026-12-25)

| Component | Detected Value |
| --- | --- |
| OS | Microsoft Windows 11 Home 10.0.26300 (64-bit) |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (16,376 MiB VRAM, Compute Cap 8.9) |
| NVIDIA Driver | 595.79 (CUDA Driver Version 13.2) |
| CPU | AMD Ryzen 9 7900X (12 cores / 24 threads) |
| System RAM | 31.1 GB usable (32 GB DDR5) |
| Storage Free | `C:` 176.03 GB, `D:` 863.59 GB, `H:` 1,856.15 GB |
| Blender | Blender 5.2.3 LTS (`C:\Program Files\Blender Foundation\Blender 5.2\blender.exe`) |
| Blender Python | 3.13.13 |
| Desktop Python | 3.13.3 (`C:\Users\Dylan\AppData\Local\Programs\Python\Python313\python.exe`) |
| Other Python | 3.15.2 (default on `PATH` — intentionally **not** used for `.venv`) |
| Git | 2.56.1.windows.1 (via GitHub Desktop) |
| C++ Build Tools | Visual Studio Community 2022 (`17.14.19`), MSVC `14.44.35207` |
| WSL2 | `wsl.exe` present; no distro / WSL subsystem installed yet |
| `nvcc`/`cmake`/`ninja` | Not on `PATH` |

## 2. Phase 1 Desktop Environment (`d:\Forge3D\.venv`)

| Package | Version Constraint | Latest Verified Wheel (Py 3.13) | Purpose |
| --- | --- | --- | --- |
| `PySide6` | `>=6.7,<7.0` | `6.12.1` | Native Windows desktop UI & OpenGL widget |
| `PyOpenGL` | `>=3.1.7` | `4.0.0` | OpenGL bindings for interactive 3D viewport |
| `numpy` | `>=2.0` | `2.5.5` | Matrix math, mesh arrays, image buffers |
| `trimesh` | `>=4.4` | `5.2.6` | GLB/OBJ/STL loading & mesh inspection |
| `opencv-python` | `>=4.10` | `5.1.0.95` | Reference image crop/rotate/GrabCut/alignment |
| `Pillow` | `>=10.4` | `13.0.0` | Reference image I/O, alpha, thumbnails |
| `pydantic` | `>=2.7,<3.0` | `2.14.4` | Structured schema & IPC parameter validation |
| `psutil` | `>=6.0` | `7.2.2` | CPU/RAM telemetry & PID-scoped process control |
| `pytest` *(dev)* | `>=8.0` | `9.2.0` | Automated unit & Blender integration tests |
| `pytest-qt` *(dev)* | `>=4.4` | `4.5.0` | Offscreen PySide6 widget smoke testing |

## 3. Blender 5.2.3 LTS API Compatibility Notes

Verified directly against the installed `blender.exe`:

- `bpy.ops.export_scene.gltf`: Present (GLB/glTF export).
- `bpy.ops.wm.obj_import` / `bpy.ops.wm.obj_export`: Present.
- `bpy.app.timers`: Present (used for non-blocking main-thread IPC dispatch in Live GUI mode).
- `bpy.ops.object.shade_smooth_by_angle`: Present.
- `Material.use_nodes = True`: Triggers `DeprecationWarning` (scheduled for removal in Blender 6.0). Forge3D guards with `if not getattr(mat, "node_tree", None): mat.use_nodes = True`.
- `Principled BSDF` sockets verified: `'Base Color'`, `'Metallic'`, `'Roughness'`, `'IOR'`, `'Alpha'`, `'Transmission Weight'`, `'Coat Weight'`, `'Specular IOR Level'`, `'Emission Color'`, `'Emission Strength'`.

## 4. Phase 2 Local AI Model Research (Not Yet Installed)

> None of the packages or weights below are installed or downloaded in Phase 1. They will live in an isolated AI inference environment (or optional ComfyUI / WSL2 backend) in Phase 2 after explicit user confirmation.

| Candidate | Repository | Views | Est. VRAM | License | Windows Notes |
| --- | --- | --- | --- | --- | --- |
| **Hunyuan3D-2 (Shape DiT)** | `Tencent-Hunyuan/Hunyuan3D-2` | Single | ~6–10 GB | Tencent Hunyuan 3D Community License *(note regional terms)* | Supported on Windows; easiest via `ComfyUI-Hunyuan3DWrapper` or isolated venv |
| **Hunyuan3D-2mv (Shape)** | `Tencent-Hunyuan/Hunyuan3D-2` | Multi-view | ~6–10 GB | Tencent Hunyuan 3D Community License *(note regional terms)* | Primary multiview geometry candidate; requires transparent PNG inputs |
| **Hunyuan3D-Paint (Texture)** | `Tencent-Hunyuan/Hunyuan3D-2` | Multi-view | ~12–16 GB | Tencent Hunyuan 3D Community License | Run split-stage (unload shape first) to stay inside 16 GB VRAM; custom rasterizer needs MSVC/CUDA toolchain |
| **TRELLIS (v1)** | `microsoft/TRELLIS` | Single | ~16 GB | MIT *(note `nvdiffrast` dependency terms)* | Fits 16 GB sweet spot; newer TRELLIS.2 targets 24 GB+. C++ / CUDA extensions are smoother in WSL2 |
| **TripoSG** | `VAST-AI-Research/TripoSG` | Single | ~8–16 GB | MIT | Lightweight 1.5B rectified-flow mesh generator; fast fallback option |
| **Step1X-3D** | `stepfun-ai/Step1X-3D` | Single | ~16 GB | Apache 2.0 | 1.3B geometry DiT + SDXL texture module; permissive commercial license |
| **ComfyUI Local Backend** | `comfyanonymous/ComfyUI` | Configurable | Backend-dependent | GPL-3.0 | Optional local inference host (Windows Portable) for rapid wrapper updates |
