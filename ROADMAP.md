# Forge3D Development Roadmap

## Phase 1 — Foundation & Blender Integration *(Current)*
- [x] Environment inspection & documentation baseline
- [x] Isolated Python 3.13 virtual environment & PySide6 desktop shell
- [x] Interactive OpenGL 3D viewport (Solid, Material Preview, Wireframe, Compare, Reference Overlay)
- [x] Atomic project management, SQLite history, safe export handling
- [x] 9-slot multi-image reference manager with OpenCV processing & consistency warnings
- [x] Authenticated local-only Blender 5.2 IPC bridge (`forge3d_bridge`)
- [x] Live GUI & Background Headless modes + safe checkpoint/relaunch switching
- [x] Progressive 8-step Medieval Potion Bottle genuine geometry demo
- [x] Pause / Resume / Stop / PID-scoped Emergency Stop / Checkpoint save & restore
- [x] Hardware/VRAM monitor, diagnostics, Windows launch scripts, automated tests

## Phase 2 — Local Image-to-3D Generation *(Implementation Complete — Awaiting Weight Download Approval for Live Benchmarks)*
- [x] Isolated AI worker environment (`D:\Forge3D\.venv-ai`, PyTorch `2.14.1+cu126`, `hy3dgen v2.0.2` `--no-deps`)
- [x] Backend adapter abstraction (`GenerationBackendAdapter`) + `Hunyuan3DLocalBackend` over authenticated localhost IPC
- [x] Functioning Model Manager (exact HF manifests, pre-download confirmation, resumable HTTP Range download, SHA-256 + safetensors header verification, Load/Unload/Remove)
- [x] Multiview reference preprocessing & preview (aspect-preserving 512×512 cutouts, verified anatomical Left/Right alignment, explicit retained view reporting)
- [x] 13-state generation job runner, sequential VRAM candidate generation, cancellation, CUDA OOM handling, non-destructive validation, Blender `Forge3D_Generated` import
- [ ] Download `tencent/Hunyuan3D-2mv` weights (`4.59 GiB`, pending user confirmation) & run genuine single-view/multiview benchmarks on asymmetric test asset

## Phase 3 — Vision, Standardized Rendering & Geometry Inspection
- Standardized multi-angle Blender Cycles/EEVEE render suite (orthographic & 3/4)
- Depth map & normal map capture
- Silhouette overlap & landmark alignment metrics (OpenCV)
- Enhanced self-intersection and surface continuity checks
- Local Vision-Language Model (VLM) adapter for defect identification

## Phase 4 — Autonomous Modeling, Sculpting & Refinement Loop
- Structured agent loop: Observe → Plan → Checkpoint → Modify → Render → Evaluate → Accept/Revert
- Direct `bmesh` sculpting alternatives for headless execution alongside Live GUI brush tools
- Stall detection, regression protection, natural-language intervention parsing
- Region-specific geometry locking (vertex group protection across refinement passes)

## Phase 5 — Materials, UV Mapping & Texturing
- Automated UV unwrapping & packing
- Split-stage local texture generation (Hunyuan3D-Paint / SDXL-based PBR) within 16 GB VRAM
- Normal, AO, curvature, roughness & metallic baking
- Principled BSDF material library

## Phase 6 — Specialized Character Engine
- Licensed, animation-ready anatomical base meshes
- Body proportion & facial landmark fitting
- Separate eyes, teeth, fingers, clothing layers, hair cards

## Phase 7 — Retopology, Rigging & Deformation Testing
- Target game-budget retopology & LOD generation
- Skeleton generation, skinning, weight painting
- Pose/animation deformation stress checks

## Phase 8 — Extended Autonomous Processing & Optimization
- Overnight (4–12h) and Precision (12–24h) multi-candidate refinement orchestration
- Intelligent checkpoint pruning & disk usage management
- Thermal/VRAM watchdog and automatic recovery

## Phase 9 — Godot Export, Validation & Windows Packaging
- Dedicated Godot 4.x export preset (orientation, transforms, PBR, skeletons, animations, collisions, LODs)
- Automated export validation suite
- Packaged Windows distribution & installer
