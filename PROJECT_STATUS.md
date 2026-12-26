# Forge3D Project Status

**Current Phase**: Phase 1.1 — Runtime Bug Fixes & UI Refinement *(Complete — Awaiting Review & Approval)*  
**Last Updated**: 2026-12-26  
**Target Host**: Windows 11 Home 10.0.26300 / RTX 4070 Ti SUPER (16 GB, OpenGL 3.3.0 Core, Driver 595.79) / Ryzen 9 7900X / 32 GB RAM / Blender 5.2.3 LTS

## Phase 1.1 Fixes Completed

- [x] **Resolved OpenGL `GLError(1282, invalid operation, baseOperation=glEnd)`**:
  - Root cause: `GL.glLineWidth(1.6)` was called inside `glBegin(GL_LINES)` / `glEnd()` in `_draw_grid_and_axes()`, which OpenGL forbids and reports at `glEnd()`.
  - Fix: Rewrote `src/forge3d/viewport/gl_viewport.py` on **modern OpenGL 3.3 Core** (`QOpenGLShaderProgram` + VAOs + VBOs + `#version 330 core` studio shaders) with zero `glBegin`/`glEnd` or fixed-function calls, keeping full PyOpenGL error checking enabled.
- [x] **Core-Profile-safe viewport overlay**:
  - Replaced `QPainter(QOpenGLWidget)` inside `paintGL()` with a transparent mouse-passthrough child widget (`_ViewportOverlayWidget`) so HUD pills, split comparison divider, empty-state hint, and reference image overlay render crisply over OpenGL 3.3 Core.
- [x] **Dark theme & QPalette consistency**:
  - Added `build_dark_palette()` and `apply_theme(app)` in `src/forge3d/ui/theme.py` so Windows Light Mode never leaks white surfaces into `QScrollArea`, `QGroupBox`, `QCheckBox`, `QComboBox`, or dialogs.
  - Added bundled crisp checkmark SVG (`src/forge3d/ui/assets/check_white.svg`) for `QCheckBox::indicator:checked`.
  - Fixed `&&` mnemonic escaping on `Jobs && History` and `Hardware && VRAM` tabs.
- [x] **Viewport toolbar polish**:
  - Added programmatic vector icons (`src/forge3d/ui/icons.py`), unclipped auto-width camera buttons (`Front`, `Back`, `Left`, `Right`, `Top`, `3/4`, `Frame`), initial `"Persp"` label, separators, and opacity percentage readout.
- [x] **Responsive Reference Panel & Operations Panel**:
  - Eliminated horizontal scrolling in `LeftPanel` via `_ResponsiveRefScrollArea` (automatically switching 1↔2 columns cleanly with zero clipping) and enabled word-wrap on the potion bottle step list in `RightPanel`.
- [x] **Real-GPU desktop validation & regression tests**:
  - Added `tests/test_gl_desktop_validation.py` testing dark palette luminance, absence of legacy `glBegin`/`glEnd`, and full visible desktop validation on the RTX 4070 Ti SUPER (empty viewport, resizing, orbit/pan/zoom, Solid/Material/Wireframe, Persp/Ortho, camera presets, real 8-step Blender 5.2 Medieval Potion Bottle, Reference Overlay, Ghost & Split comparisons).
  - Visually inspected captured real-desktop screenshots to verify theme, typography, checkmark visibility, toolbar layout, zero horizontal scrollbars, HUD overlays, and 3D rendering.

## Verified Test Results (Phase 1.1)

- **Offscreen suite**: `$env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\python.exe -m pytest -v` → **15 passed, 1 skipped in 7.14s**
- **Real desktop GPU validation**: `.\.venv\Scripts\python.exe -m pytest -v tests/test_gl_desktop_validation.py` → **3 passed in 8.91s** (zero GL errors across all rendering modes & overlays on NVIDIA GeForce RTX 4070 Ti SUPER OpenGL 3.3.0 Core)

## Deferred to Phase 2+ (Not Started)

- Local AI image-to-3D generation (`Hunyuan3D-2mv`, `TripoSG`, `Step1X-3D`, `TRELLIS`, `ComfyUI`) — Phase 2.
- Multi-angle standardized renders, depth/normal capture, silhouette overlap, and VLM inspection — Phase 3.
- Autonomous refinement loop, headless sculpting, region locks — Phase 4.
- Materials/UV/texture synthesis & baking, character engine, rigging, extended runs, Godot export — Phases 5–9.

## Next Gate

Phase 2 is **NOT** approved yet — awaiting user review of Phase 1.1.
