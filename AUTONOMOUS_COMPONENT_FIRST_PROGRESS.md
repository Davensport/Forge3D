# Autonomous Component-First Generation — Durable Progress Log

**Started**: 2026-12-27  
**Repository**: `D:\Forge3D`  
**Evaluation Root**: `H:\Forge3D\Evaluation\component_first_v01`  
**Showcase Root**: `H:\Forge3D\GodotShowcase_Autonomous`

## Status by Phase

- [x] **Phase 0**: Baseline SHA-256 hashes recorded and re-verified (**553/553 byte-identical**, `bad=0, missing=0`) for existing `H:\Forge3D\Projects\*` benchmarks.
- [x] **Phase 1**: Root-cause texture white-bleed repair (`projection.py`, `desktop_texturing.py`, `quality_control.py`) + preserved-GLB face-flip & tangent fix (`fidelity_ops.py`, `modular_ops.py`) + Wheel V1 derived-copy repair verified (**pre `global=3.51%, max_isl=56.96%` → post `global=0.0%, max_isl=0.06%`**).
- [x] **Phase 2**: Local object understanding (`Qwen3-VL-8B-Instruct-GGUF` via `D:\llama.cpp\llama-server.exe` + upgraded `identifier.py`), genuine depth-aware GrabCut semantic segmentation (`segmentation.py`), recursive decomposition (`decomposition.py`), 10-strategy engine (`strategy_engine.py`), and logical-glTF-node mechanical validator (`mechanical_validator.py`). Fixed `analyze_images` VLM call, undefined workbench drawer vars, multi-primitive glTF spoke grouping, and spoke sensitivity (`6->6`, `8->8`, `10->10`, `ring_rms <= 0.001`).
- [x] **Phase 3**: Pure Blender 5.2 hierarchical component-first builders (`component_first_ops.py`) + `modular_ops.py` multi-part wheel joining + ToolRegistry/executor wiring.
- [x] **Phase 4**: Expanded Component Library (`search_components`, variants, versions, `make_instance_unique`, `replace_matching_instances`), `AssetWorkflowRunner` Autonomous Component-First mode, and PySide6 desktop UI integration (`WorkflowPanel`, `ComponentsPanel` with `QHeaderView.Stretch` + auto-reload on completion, `AssetLibraryPage`, `MainWindow`).
- [x] **Phase 5**: Automated tests (`36 passed` targeted offscreen + `3/3` real-GPU OpenGL 3.3 Core), Real-World Acceptance Tests A–E, Godot 4.7.2 Interactive Showcase (`10/10` GLBs verified `RC=0, ok=True`), all **22 PNG proof sheets + 2 motion GIFs** generated (`24s` via direct `GLTFDocument`) and visually inspected (5 visual-audit defects caught, fixed, regenerated, and re-inspected), `0` orphaned processes, and **553/553** baseline hashes intact.

## Visual Audit Remediation Summary (2026-12-28)

1. **Secondary Hand-Truck missing wheels (Sheet 13)**: `build_reused_wheel_secondary_assembly()` only grabbed `imported[0].data` (one rivet). Fixed to join multi-part hierarchical wheel GLBs, apply transforms, center bbox, and align thin axis to `X`. Both reused 8-spoke wheels now mount cleanly.
2. **Workbench rear-edge prop remnants & mortar hide token (Sheets 14–15)**: Removed `is_back_rail` exemption from main tabletop and upper shelf cuts + strict validator; tightened upright margin to `0.115 * w`; added `"Mortar"`, `"Open_Book"`, `"Scroll"` to `hide_tokens`. Upper shelf is 100% clean (`44` edge verts); main tabletop retains minor outer-edge slivers (`200` verts — strictly flagged `empty_clean=False` for honest reporting) and procedural pestle stick in hidden state.
3. **Wheel V1 override ~2× scale (Sheet 12)**: `replace_component_in_assembly()` matched `Socket_wheel_left`/`Socket_wheel_right` empty markers alongside wheels. Fixed to exclude `"socket"` nodes and use orientation-invariant diameter scaling (`max(rep_ext)`). Both Wheel V1 wheels now fit at exact scale and `replaced_count=2`.
4. **Sword exploded preview (Sheet 17)**: Added weapon-part explode offsets (`blade`, `crossguard`, `gem`, `grip`, `pommel`) in `render_component_state_preview()`.
5. **Sheet 22 metrics & Sheet 08 honest disclosure**: Updated Sheet 22 to read verified `mechanical_validation_wheel_left/right` (`passed=True`, 8 spokes, `0.0°` err, `circ=0.00562`) and spoke sensitivity (`6->6, 8->8`). Sheet 08 subtitle accurately discloses preserved AI side-wall contact shadows.

## Key Verified Root Causes Found in Audit

1. **Medieval Cart Wheel V1 White Bleed (1.27% global, 0 QC warnings)**:
   - Processed front/back wheel references (`09de15dc.png`, `6bdad3a1.png`) are opaque RGB (`alpha_min=255`).
   - `_border_connected_foreground_mask()` flood-filled only from outer image borders, leaving ~25.9–26.7% pure-white enclosed spoke holes marked `fg=True`.
   - This produced `ref_fg_luma_p90 = 0.998 >= 0.88`, disabling MV-Adapter white hallucination suppression, silencing the `WHITE_BACKGROUND_CONTAMINATION` QC warning, and projecting pure white strips onto spoke sides and inner rims.
   - Global 1.27% threshold also missed severe localized contamination concentrated on individual spoke-side UV islands.

2. **Medieval Cart V3 & Sword V1 Black Texture Blotches**:
   - `_extract_zone_object()` ran `bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))` on ALL preserved faces after `merge_vertices=True`, flipping ~30% of front-wall faces on `Cart_CargoBody` (ORIG `nz<0`: 41.3% -> FID `nz<0`: 71.5%!).
   - `_export_modular_scene()` also omitted `export_tangents=True`.

3. **Available Local AI Models & Runtimes (Zero New Downloads)**:
   - `tencent/Hunyuan3D-2mv` (`.venv-ai`)
   - `Qwen/Qwen3-VL-8B-Instruct-GGUF` (`Q8_0` + `F16 mmproj`) via `D:\llama.cpp\llama-server.exe`
   - `huanngzh/mv-adapter` + `stabilityai/stable-diffusion-xl-base-1.0` + `madebyollin/sdxl-vae-fp16-fix` (`.venv-tex`)
   - `prs-eth/marigold-iid-appearance-v1-1` + `prs-eth/marigold-iid-lighting-v1-1` (`.venv-tex`)
   - `Blender 5.2.3 LTS`, `Godot 4.7.2`, `xatlas 0.0.11`, `OpenCV 5.1`, `Trimesh 5.2.6`, `PySide6 6.12.1`
