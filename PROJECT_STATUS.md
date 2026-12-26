# Forge3D Project Status

**Current Phase**: Phase 2 — Local AI Image-to-3D Generation *(Implementation & Automated Tests Complete — Awaiting Model Weight Download Confirmation for Live AI Benchmarks)*  
**Last Updated**: 2026-12-26  
**Target Host**: Windows 11 Home 10.0.26300 / RTX 4070 Ti SUPER (16 GB, CUDA Driver 13.2, Driver 595.79) / Ryzen 9 7900X / 32 GB RAM / Blender 5.2.3 LTS

## Completed Milestones

### Phase 1 & 1.1 — Foundation, Blender 5.2 Bridge, OpenGL 3.3 Core & Dark Theme
- [x] Native PySide6 studio shell, dark `QPalette` + QSS theme, high-DPI icons, responsive reference panel
- [x] Modern OpenGL 3.3 Core viewport (`QOpenGLShaderProgram` + VAOs + VBOs + `_ViewportOverlayWidget`)
- [x] 9-slot multi-image reference system with OpenCV non-destructive editing & consistency warnings
- [x] Authenticated localhost-only Blender 5.2 IPC bridge (`forge3d_bridge`), Live & Background modes, PID-scoped Emergency Stop
- [x] Progressive 8-step Medieval Potion Bottle demo (verified live at ~2.2s), checkpoints, GLB/BLEND exports
- [x] Real-GPU desktop OpenGL 3.3 validation passed with zero GL errors

### Phase 2 — Local AI Image-to-3D Generation (Independent Implementation Complete)
- [x] **Backend Selection (Option A)**: Direct `hy3dgen v2.0.2` (`Tencent-Hunyuan/Hunyuan3D-2`) inside isolated `D:\Forge3D\.venv-ai` (PyTorch `2.14.1+cu126`, CUDA verified `True` on RTX 4070 Ti SUPER; `4.83 GiB` disk usage; desktop `.venv` untouched at `0.89 GiB`)
- [x] **Functioning Model Manager**: Full metadata catalog (13 required fields, exact verified HF file sizes & SHA-256), pre-download confirmation dialog with disk-space check, resumable/cancellable HTTP Range downloader, SHA-256 + safetensors header verification, Load/Unload/Remove/Open Dir controls
- [x] **Multiview Reference Preprocessing**: Aspect-preserving 512×512 RGBA cutouts + white-background encoder previews, anatomical Left/Right orientation verified across all 14 official `Hunyuan3D-2mv` example sets, explicit used vs retained view routing, Processed AI Input Preview dialog
- [x] **Isolated AI Worker (`worker_server.py`)**: Authenticated `127.0.0.1` ephemeral TCP IPC, single-loaded-model VRAM policy, free-VRAM pre-check, `HF_HUB_OFFLINE=1` enforcement, per-step diffusion callbacks (`callback_steps=1`), immediate cancellation, CUDA OOM handling (never silently switches models), crash restart recovery
- [x] **13-State Generation Job Runner**: Queued → Preparing References → Validating Environment → Loading Model → Running Inference → Extracting Geometry → Validating Mesh → Importing Forge3D → Importing Blender → Saving Checkpoint → Completed / Cancelled / Failed; SQLite `generations` table + sidecar `.meta.json`
- [x] **Non-Destructive Mesh Handling**: Raw mesh preserved untouched in `meshes/generated_raw/`; zero-dependency Union-Find connected-component & geometry validator; optional cleaned working copy; non-destructive Blender `import_generated_asset` into `Forge3D_Generated` collection with `Mat_Forge3D_StudioClay`
- [x] **Workspace UI Integration**: `Generate` tab in `RightPanel` (real `hy3dgen` parameters only, Draft/Balanced/High/Custom presets, seed/randomize, candidate list & actions), AI settings in `SettingsPage`, indeterminate progress support in `BottomPanel`, Emergency Stop covering both Blender & AI worker PIDs
- [x] **Asymmetric Test Asset & 4-View Orthographic Renderer**: Implemented in Blender 5.2 (`create_asymmetric_test_asset`, `render_orthographic_references`); visually verified `front.png`, `back.png`, `left.png`, `right.png`

## Pending Gate for Phase 2 Sign-Off

- [ ] **User confirmation to download `tencent/Hunyuan3D-2mv` weights (`4.59 GiB` / `4,928,151,562` bytes)** into `H:\Forge3D\Models\tencent\Hunyuan3D-2mv\`
- [ ] Run genuine single-image & multiview AI inference benchmarks on the rendered asymmetric test totem
- [ ] Verify asymmetric left/right feature placement and record measured load time, inference time, peak VRAM, vertex/triangle counts, and defect report

## Retained Known Backlog Items (from Phase 1.1)

- Transparency sorting artifacts in Forge3D's custom viewport when viewing layered glass and liquid materials
- Future Blender-powered high-quality render preview
- Additional manual validation of interruption controls and Live/Background mode switching

## Next Gate

Do **not** begin Phase 3 until Phase 2 live inference benchmarks are completed and approved.
