# Forge3D Project Status

**Current Phase**: Phase 4 Milestone 4A Complete & Verified — Pending Approval for Milestone 4B ([PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md))  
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

### Phase 2 — Local AI Image-to-3D Generation (Complete & Live-Verified)
- [x] **Backend Selection (Option A)**: Direct `hy3dgen v2.0.2` (`Tencent-Hunyuan/Hunyuan3D-2`) inside isolated `D:\Forge3D\.venv-ai` (PyTorch `2.14.1+cu126`, CUDA verified `True` on RTX 4070 Ti SUPER; `4.83 GiB` disk usage; desktop `.venv` untouched at `0.89 GiB`)
- [x] **Primary Model Installed & Verified**: `tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv/model.fp16.safetensors` + `config.yaml` + `LICENSE` + `NOTICE`, `4.59 GiB / 4,928,203,062 bytes`) installed to `H:\Forge3D\Models\tencent\Hunyuan3D-2mv\`; SHA-256 `d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c` & safetensors header (`1,645` tensors) verified (`installed_verified`)
- [x] **Functioning Model Manager**: Full metadata catalog (13 required fields, exact verified HF file sizes & SHA-256), pre-download confirmation dialog with disk-space check, resumable/cancellable HTTP Range downloader, SHA-256 + safetensors header verification, Load/Unload/Remove/Open Dir controls
- [x] **Multiview Reference Preprocessing**: Aspect-preserving 512×512 RGBA cutouts + white-background encoder previews, anatomical Left/Right orientation verified mathematically and visually on real 3D output (zero rotation or mirroring needed), explicit used vs retained view routing, Processed AI Input Preview dialog
- [x] **Isolated AI Worker (`worker_server.py`)**: Authenticated `127.0.0.1` ephemeral TCP IPC, single-loaded-model VRAM policy, free-VRAM pre-check, **strict loopback-only offline socket guard (`FORGE3D_STRICT_OFFLINE=1`)** + `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`/`HF_DATASETS_OFFLINE=1`, lossless `transformers 5.x` DINOv2 weight-key remapping (`_remap_dinov2_v4_to_v5`), safe `enable_model_cpu_offload` components setup, GPU-synchronized stage timings (`load`, `inference`, `mesh_extraction`), per-step diffusion callbacks (`callback_steps=1`), immediate cancellation, CUDA OOM handling (never silently switches models), crash restart recovery
- [x] **13-State Generation Job Runner**: Queued → Preparing References → Validating Environment → Loading Model → Running Inference → Extracting Geometry → Validating Mesh → Importing Forge3D → Importing Blender → Saving Checkpoint → Completed / Cancelled / Failed; SQLite `generations` table + sidecar `.meta.json` (with `inference_seconds` & `mesh_extraction_seconds`)
- [x] **Non-Destructive Mesh Handling & Blender Fixes**: Raw mesh preserved untouched in `meshes/generated_raw/`; zero-dependency Union-Find connected-component & geometry validator; optional cleaned working copy; non-destructive Blender `import_generated_asset` into `Forge3D_Generated` collection with `Mat_Forge3D_StudioClay`; fixed Blender IPC `120s` idle socket timeout (`server.py` + single stale-socket reconnect retry in `protocol.py`) and viewport `Left`/`Right` camera preset yaw signs (`camera.py`)
- [x] **Workspace UI Integration**: `Generate` tab in `RightPanel` (real `hy3dgen` parameters only, Draft/Balanced/High/Custom presets, seed/randomize, candidate list with stage timings & actions), AI settings in `SettingsPage`, indeterminate progress support in `BottomPanel`, Emergency Stop covering both Blender & AI worker PIDs
- [x] **Live GPU Benchmarks, Orientation, Offline & Cancellation Verification**:
  - Benchmark project saved for inspection at `H:\Forge3D\Projects\Phase2_Asymmetric_Benchmark` (`0.13 GiB`, includes `00_original_ground_truth` + 3 candidate checkpoints, exported GLBs, `04_all_four_clay_lineup.blend`, and `renders/phase2_clay_comparison_grid.png`)
  - **First cold load (probe)**: `52.44s` (`4,918.5 MiB` VRAM resident); **OS page-cached reloads**: `22.03–22.75s`
  - **Single-Image Balanced (s42, 30 steps, 256³)**: `load=22.09s`, `infer=13.41s`, `mc=13.21s`, `total=26.62s`, `peak=5,310 MiB`, `126,498v / 252,988t` (`0` non-manifold, `29` degen, `2` components, watertight=`True`) — front matches well, back hallucinates a second cone instead of dorsal fin and cylinder instead of rectangular shield
  - **4-View Balanced (s42, 30 steps, 256³)**: `load=22.75s`, `infer=33.87s`, `mc=13.46s`, `total=47.33s`, `peak=5,687 MiB`, `157,140v / 314,276t` (`0` non-manifold, `26` degen, `2` components, watertight=`True`) — all 4 asymmetric features correctly oriented and proportioned
  - **4-View High (s42, 50 steps, 380³)**: `load=22.03s`, `infer=59.51s`, `mc=45.25s`, `total=104.75s`, `peak=5,820 MiB`, `348,860v / 697,720t` (`4` non-manifold, `99` degen, `2` components, watertight=`False`) — crisper flat surfaces/edges; denser mesh with minor marching-cubes defects
  - **Offline test**: External socket connect to `huggingface.co:443` actively blocked; `0` files created in empty temp `HF_HOME`/`TORCH_HOME`
  - **Live mid-inference cancel & recovery**: Cancelled at step `5/30` in `1.33s` (`0` DB rows written), then completed recovery run (`seed=99`, `83,668v / 167,336t`, `21.78s`) on same worker

### Phase 2.1 — Critical Freeze Root Cause, Async Pipeline & Recovery (Complete)
- [x] **Root Cause Identified**: `MainWindow._on_gen_candidate_ready` ran `load_model_file` synchronously on the Qt main thread. Calling `geom.vertex_normals` in Trimesh without `scipy` triggered `summed_loop()` (`O(V × F)`, ~`366.3 billion` comparisons for the 247k-vert / 494k-tri Treasure Chest), permanently stalling the GUI even though AI generation, Live Blender import, checkpoint save, and DB completion had all finished in `114.9s`.
- [x] **O(F) Vectorized Mesh Loader & Validator**: Replaced Trimesh lazy normals/edge/component calls with `np.bincount` angle-weighted normals, 1D packed-`int64` edge sorting, and `.tolist()` Union-Find (`~0.14s` vs `~10 min` freeze); added GLSL normal zero-length guard.
- [x] **Fully Non-Blocking Desktop Architecture**: Added async viewport loading (`load_model_async` / `load_compare_model_async`), reusable `BackgroundTaskWorker` (`src/forge3d/ui/async_tasks.py`) covering Blender IPC, checkpoints, exports, AI load/unload, cleanup copies, and SHA-256 verification.
- [x] **Watchdog & Stage Diagnostics**: Millisecond thread-identified logging (`[threadName:threadId]`), `log_stage` timers on every generation/load/GL stage, and `GuiResponsivenessWatchdog` capturing full thread stack traces into `%APPDATA%\Forge3D\logs\gui_freeze_dumps.log` on `>= 2.0s` stalls (surfaced in **Diagnostics** page).
- [x] **Blender Clean Startup & Parent Watchdog**: Removed only untouched factory-startup `Cube` (`8v/6f`) in clean Forge3D sessions (`FORGE3D_CLEAN_STARTUP=1`, preserving all user-created objects); decoupled raw mesh preservation from Blender post-import failures; added `blender_session_changed` live status updates; added `FORGE3D_PARENT_PID` watchdog in `worker_server.py` (and terminated leaked `01:25 AM` worker, freeing `6.6 GiB` VRAM).
- [x] **Project Recovery & `Treasure Chest Test`**: Added `src/forge3d/project/recovery.py` + **File → Recover Interrupted Jobs & Candidates…**; recovered `H:\Forge3D\Projects\Treasure Chest Test` (WAL committed, `247,094v / 494,204t` raw mesh preserved, added cube-free checkpoint `recovered_gen_c1_s42_clean`).
- [x] **Visible Desktop Validation (`scripts/validate_phase2_1_desktop.py`)**:
  - Stage A (open recovered 247k Treasure Chest): `max_stall_ms=78.0 ms`, `0` stalls > 250ms, `0` GL errors
  - Stage B (`Balanced + Viewport Only`, 247k/494k): `max_stall_ms=173.3 ms`, `0` freeze dumps, `Completed`
  - Stage C (`Balanced + Live Blender + Checkpoint`, 247k/494k): `max_stall_ms=95.1 ms`, `0` freeze dumps, `Blender: Live`, `0` startup Cube
  - Stage D (`High + Live Blender + Checkpoint`, **546k/1.09M tris**): `max_stall_ms=195.6 ms`, `0` freeze dumps, `Blender: Live`, `2` objects preserved, zero orphaned processes on close
  - Progress bar now resets cleanly from indeterminate to `100%` (`0%` on failure) in `BottomPanel.set_job_summary`.

## Actual Disk Footprint (2026-12-26)

- `D:\Forge3D\.venv`: `0.89 GiB` (`0.95 GB`)
- `D:\Forge3D\.venv-ai`: `4.83 GiB` (`5.19 GB`)
- `H:\Forge3D\Models\tencent\Hunyuan3D-2mv`: `4.59 GiB` (`4.93 GB`, only approved primary model files)
- `H:\Forge3D\Models\AtomicChat\Qwen4-35B-A3B-Uncensored-GGUF`: `0.84 GiB` (`899.3 MB`, authorized `mmproj-Qwen4-35B-A3B-F16.gguf` only)
- `H:\Forge3D\Models\Qwen\Qwen3-VL-8B-Instruct-GGUF`: `9.19 GiB` (`9,868.5 MB`, authorized `Q8_0` + `F16 mmproj`, SHA-256 verified)
- `H:\Forge3D\Projects\Phase2_Asymmetric_Benchmark`: `0.13 GiB` (`0.14 GB`)
- Free disk space: `D:` `857.70 GiB`, `H:` `1,851.42 GiB`

### Phase 3 — Local AI Vision, Inspection & Visual Quality Analysis (3A–3D Complete; 3E Observe-Then-Compare Implemented & Evaluated — NOT Yet Production-Ready)
- [x] **3A — Standardized Rendering & Viewport/UI Upgrades**: 10-angle nondestructive Blender 5.2 inspection suite (`clay`, `silhouette`, 16-bit linear `depth`, `normal`, `ao`, `wireframe`, `original_material`) with content-addressed cache (`pipeline_version=3` symmetric 5-light sculptural AgX+AO clay rig) and `cameras.json`; 5 viewport lighting presets + Clay shader + exposure + grid-below-asset + fixed progress/ETA resets + on-demand Blender EEVEE Studio Preview.
- [x] **3B — Deterministic Geometry & Reference Comparison**: `O(F)` / `O(F log F)` topology inspection (confirmed defects vs possible floaters) + isotropic silhouette registration (fixed 1024-vs-512 scale mismatch bug!), Red/Blue missing/excess overlays, and left/right asymmetry consistency checking.
- [x] **3C — Regions, Reporting, Scoring & Inspect UI**: Depth-aware 2D→3D projection (strictly excluding occluded back faces), manual rectangular ROI dialog & regional ref provenance, Pydantic schemas (incl. `verification_status`, `evidence_provenance`), SQLite `inspections` table, JSON/HTML export, transparent 8-indicator Quality Scorecard (`N/A` when unmeasured), candidate report diffs, read-only Phase 4/4.5 agent interfaces, and full `InspectionPanel` workspace.
- [x] **3D — GPU Resource Manager & Local VLM Architecture**: `GpuResourceManager` (sequential VRAM unloading, reserve, pinning, OOM recovery), interchangeable `VisionBackendAdapter` (`LlamaCppVisionBackend` + `TransformersVisionBackend` + `ExternalOpenAIVisionBackend` + `.venv-vision` script), category-specific anti-hallucination prompts, bounded-retry structured JSON validation (incl. `<think>` stripping), `.gguf` header checks, and Model Manager/Settings wiring.
- [x] **3E — Hybrid Inspection Architecture (`v5`, `obs_v5` + Phase 3B+ CV + `src/forge3d/inspection/hybrid.py`)**: Audited and reconciled `v4` findings (`33` unique across 13 assets, `37` total across 4 JSON sections with 2 repeated negative controls; `27` was an earlier summary arithmetic error). Replaced chest-biased `PROP`/`PRECISION` slots with 7 domain-neutral geometric slots + post-Stage-1 reference component inventory + observed-description Stage 3 neutral probes + zero-diff `summary`/`completeness_label` synthesis. Upgraded Phase 3B CV with multi-start body-anchored isotropic alignment, distance-transform thickness filtering, canonical anatomical-side tagging, negative-space `filled_opening`/`extra_opening` detection, independent front/back + L/R asymmetry axes, and clay depth/normal relief helper (`analyze_clay_surface_relief`). Added `hybrid.py` (3 tiers: `quick_deterministic`, `standard_hybrid`, `deep_comprehensive`) and `eval_metrics.py` (GT mask & 3D AABB accuracy vs coverage). Validated via 3-tier frozen workflow (zero extra downloads):
  - **Deterministic-Only (Phase 3B+ CV, zero VLM)**: **`8/9` (`88.9%`)** recall on unique procedural defects, **`0/4` (`0%`)** FPs on all negative controls, **`4/4` (`100%`)** measured localization accuracy on fresh Tier-3 holdout (`f3d_ov=1.0`, `rec=0.96–0.99`, `side_ok=4/4`; misses interior-only `fused_geometry`).
  - **Hybrid (CV + `obs_v5` VLM)**: **`9/9` (`100%`)** unique procedural defect recall (including interior `fused_geometry`, filled opening, missing stabilizer, duplicated exhaust), **`0` confirmed / `0` critical FPs** on all 4 negative controls (`0` total on 3/4), **peak RAM `74.6%`** (`23,766 MiB`, `8.08 GiB` free), **warm cache `244.2s → 23.3s` (`10.5×`)**, **`1` retry / `0` fallbacks** across `220` Stage 1 obs, **`67 passed, 1 skipped` pytest**, desktop **`max_stall_ms=141.2 ms`, `0` runtime stalls > 250ms, `0` GL errors**.
  - **Preserved freeze dump diagnosis**: Confirmed intermittent `2.15–3.38s` startup stall originates inside `win.show()` → `GLViewportWidget.resizeEvent` (NVIDIA OpenGL 3.3 Core context creation after heavy CUDA/llama.cpp runs), not Forge3D Python inspection logic.
  - **Key honest limitation**: While CV-backed findings are high-precision & 100%-accurately localized, **VLM-only findings** remain noisy (`~41%` non-rejected precision, `0/8` GT localization accuracy on Tier-3 holdout VLM-only items) and real-world assets still miss fine semantic cues (chest dup gem, Scout Human eyelids). See `TESTING.md` §4 for exact tables & detectability boundaries.

## Retained Known Backlog Items (from Phase 1.1, 2 & 3E)

- Transparency sorting artifacts in Forge3D's custom viewport when viewing layered glass and liquid materials
- Future Blender-powered high-quality render preview
- Additional manual validation of interruption controls and Live/Background mode switching
- Raw `Hunyuan3D-2mv` meshes are dense (`253k–698k` tris) with minor marching-cubes defects (`2` disconnected components, `26–99` degenerate triangles, and `4` non-manifold edges at `380³`); retopology & decimation are scoped to Phase 7
- VLM-only precision & localization accuracy gap: `Qwen3-VL-8B` uncorroborated `count_mismatch`/`missing_component`/`extra_or_duplicated_component` claims still generate false positives with loose/misplaced bboxes (`0/8` GT accuracy on Tier-3 VLM-only items vs `4/4` on CV-backed items), and Stage 1 latency averages `8.56s/img`.
- Intermittent cold-start `2.15–3.38s` OpenGL 3.3 Core driver context creation stall inside `win.show()` → `GLViewportWidget.resizeEvent` right after heavy GPU inference (captured in `gui_freeze_dumps.log`; runtime remains `<= 141.2 ms`).

### Phase 3 Formal Readiness Classification

| Layer | Classification | Summary |
| --- | --- | --- |
| **A. Deterministic Mesh Integrity** | **Implemented & Validated** | Production-ready `O(F)` measurement; cleanup still requires safety guards |
| **B. Deterministic Reference & Silhouette CV** | **Implemented & Validated** *(outer envelope)* | `100.0%` precision, `88.9%` recall (`8/9`), `100%` Tier-3 GT localization, `0/4` control FPs; blind to interior-only seams |
| **C. AI-Assisted Semantic Inspection (`Qwen3-VL-8B`)** | **Experimental / Advisory-Only** | `99.5%` JSON valid, `74.6%` peak RAM, `10.5–21.4×` warm cache; `~41%` precision & `0/8` Tier-3 GT accuracy — **never** edit-authoritative |
| **D. Hybrid Evidence Aggregation** | **Implemented & Validated** *(advisory)* | `100%` (`9/9`) recall across controlled defects, non-erasure provenance; requires Authority Gating for Phase 4 |
| **E. Autonomous Repair Authorization** | **Not Implemented** *(gated)* | Read-only hooks exist in `agent_interface.py`; zero autonomous edits implemented yet |

### Phase 4 — Milestone 4A: Transactional, Deterministic-First Refinement Engine (Complete & Verified)
- [x] **Transactional Refinement Infrastructure (`src/forge3d/refinement/`)**: Immutable raw asset SHA-256 verification before/after every run, `WorkingCopySandbox` (atomic temp→`fsync`→`os.replace` promotion + crash-recovery `state.json`), `DefectCluster` consolidation (multi-view & multi-channel, non-lossy `ai_notes`), decoupled **Authority Gate** (`EvidenceTier` Tier 1/2/3 strictly separated from `OperationRiskTier` T0–T4; AI-only **never** auto-authorized; default `suggest_only`; T2 hard-blocked on real user projects), `RefinementBudget` + `CorrectionAttemptTracker` + stall detection, 11-category **Accept/Reject Oracle** (no aggregate score can mask any regression; exact spatial protected-region correspondence & preexisting-SI Moller verification), journaled `RepairTransaction`, SQLite `refinement_runs` & `refinement_steps` tables, startup crash recovery (`project/recovery.py`), and `prune_checkpoints` protection against deleting the sole recoverable checkpoint.
- [x] **6 Guarded Blender 5.2 Repair Ops (`blender_addon/forge3d_bridge/repair_ops.py`)**: Pure stdlib + `bpy`/`bmesh`/`mathutils` implementations registered in `ToolRegistry` & `tool_executor.py`: `clean_degenerate_geometry` (T0), `remove_doubles_safe` (T0, preserves UV seams, sharp edges, materials, separate closed shells), `recalculate_normals` (T0, skips open thin shells), `fill_small_holes` (T1, protects open shells & locked openings), `remove_small_floaters_guarded` (T1, protects symmetric pairs, intentional parts, & locked bounds), and `boolean_carve_region` (T2 controlled proof, Blender 5.2 `EXACT`/`FLOAT`/`MANIFOLD`, shape-aware contour prism cutter with border-thickness, rear-geometry, `ref_guard`, and alignment rejection safeguards).
- [x] **Verified Validation & Visual Proof (`scripts/run_phase4a_validation.py`, `183.42s`, `PASS`)**:
  - **Controlled Defects (4/4 PASS, `0` protected damage, `locked_disp=0.0`, `protected_mask_iou=1.0`)**: `synthetic_mesh_integrity` (`3.04s`, `degen: 2→0, bad_n: 16→0, float: 3→0`), `t3_missing_arch_opening` (`16.70s`, `open: 2→0, iou: 0.825→0.983`), `t3_duplicated_rear_exhaust` (`21.34s`, `iou: 0.912→0.976`), `duplicated_asymmetry` (`20.54s`, `iou: 0.960→0.982`).
  - **Negative Controls & Safety Guards (8/8 PASS, `0` edits)**: `clean_asym_control`, `t3_clean_multi_part_control`, `neg_intentional_small_accessories`, `neg_intentional_open_shell`, `neg_thin_neighboring_walls`, `neg_protected_rear_geometry`, `neg_ambiguous_alignment`, `neg_already_correct_cube`.
  - **Rollback & Recovery (5/5 PASS)**: protected-region breach (`29 ms`), simulated timeout (`55 ms`), user cancel (`2 ms`), simulated Blender crash + headless relaunch (`1,353 ms`), and interrupted journal restart recovery (`recovery_interrupted_transaction`).
  - **Isolated `Treasure Chest Test` T0 Smoke (`10.91s`)**: `degen: 52→0` on disposable copy (`H:\Forge3D\Projects\Treasure Chest Test` untouched, SHA-256 byte-identical). **Honest caveat**: Blender's GLB export split normals into flat faces on the imported chest mesh (`dup_v: 8→1,219,243, loops: 0→485,950` in raw un-welded `process=False` view); smooth-shading preservation on GLB re-export is queued for Milestone 4B.
  - **Regression & Real-GPU Desktop**: **`79 passed, 1 skipped` in `75.83s`**; `tests/test_gl_desktop_validation.py` **`3 passed` in `5.77s`**; `validate_phase3_desktop.py` **`max_stall_ms=198.5 ms`, `stalls_over_250ms=0`, `gl_errors=0`**; `0` AI-only authorizations; `0` orphaned processes; peak RSS **`207.4 MiB`**, total sandbox disk **`113.72 MiB`**.
  - **Visual Proof Reports**: `milestone4a_proof/milestone4a_report.html`, `milestone4a_report.md`, and 6 before/after & rollback PNG panels in conversation artifacts.

## Next Gate

Milestone 4A is complete and verified. **Pending explicit user approval before starting Milestone 4B** (protected deformation vertex-group masks, smooth-shading GLB re-export fix, seam-sliver cleanup options, and silhouette envelope push/pull). Do NOT advance into 4B, 4C, 4D, 4.5, or texturing until approved.
