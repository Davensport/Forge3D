# Forge3D Project Status

**Current Phase**: Phase 3 — Local AI Vision, Inspection & Visual Quality Analysis *(Milestones 3A–3D Complete; Observe-Then-Compare v3 Validated Across 5 Suites — Strong Memory/Localization/Zero-Retry Gains, Recall/Precision Still Below Production Gate)*  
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
- [x] **3E — Observe-Then-Compare v3 Refinement & 5-Suite Frozen Validation (`Qwen3-VL-8B Q8_0`, `-c 16384`, `--load-mode none`)**: Upgraded `src/forge3d/vision/observe_compare.py` (`obs_v3`, `diff_v2`, `verify_v2`) with canonical category+universal slots, extensible `extra_components`, stemming/alias normalization, meta-slot/`count=0` suppression, deduplicated mandatory Stage 2A diffs, minified Stage 2B enrichment with hard non-suppression + deterministic localization hydration, neutral 6-way Stage 3 probes (never rejecting on omission), single mesh preload, PIL `.close()` + `gc.collect()` pressure safeguards, and `--load-mode none`. **Major verified gains**: peak RAM **`31,377 → 23,161 MiB` (`98.5% → 72.7%`, `-8.2 GiB`)**, `100%` first-try valid JSON (`0` retries / `0` fallbacks across 13 runs), `21.4×` warm-cache speedup (`314.0s → 14.7s`, `42/42` hits), **`100%` 2D bbox propagation** (`27/27` findings, up from `0/2` in `obs_v2`; `26/27` 3D face projections + `1` honest no-depth-hit tag), **caught & confirmed duplicated chest gemstone**, **Drake eyes/scales/claws**, **Scout Human facial/eye issues**, **0 findings on Scout Head & identical clay self-check**, and **2/2 confirmed on unseen holdout `shape_swap`**. **Remaining gaps blocking production readiness**: generic prop-slot wording misfired on simple procedural/cylinder geometry (missed `missing_component` & `holdout_missing_side_pipe`, Stage 3 wrongly rejected `duplicated_asymmetry`'s `unintentional_symmetry`), and `clean_asym_control` / `holdout_clean_lighting_control` still emitted `2` slot-mislabel findings each (`0` critical FPs across all controls). See `TESTING.md` §4.

## Retained Known Backlog Items (from Phase 1.1, 2 & 3E)

- Transparency sorting artifacts in Forge3D's custom viewport when viewing layered glass and liquid materials
- Future Blender-powered high-quality render preview
- Additional manual validation of interruption controls and Live/Background mode switching
- Raw `Hunyuan3D-2mv` meshes are dense (`253k–698k` tris) with minor marching-cubes defects (`2` disconnected components, `26–99` degenerate triangles, and `4` non-manifold edges at `380³`); retopology & decimation are scoped to Phase 7
- Observe-Then-Compare v3 precision/recall gap on generic prop geometry: fixed prop-slot names (`panel_grooves_or_planks`, `top_lid_or_upper_structure`, `upper_panel_emblem_or_ornament`) cause Stage 1/3 mismatches on non-chest props/machinery; Stage 3 neutral probes need actual observed component shape/name phrasing (not raw slot titles) and category-agnostic geometric-object slot sets before declaring Phase 3 production-ready.
- Cold-start `validate_phase3_desktop.py` run immediately after the 44-minute benchmark recorded a transient `3385.3 ms` startup stall and `max_stall_ms=273.8 ms` (`1` stall > 250ms, `0` GL errors); warm re-run immediately passed at `max_stall_ms=179.7 ms`, `0` stalls > 250ms, `0` GL errors.
- On zero-diff runs (`Scout Head Test`, `scout_head_identical_clay_self`), `completeness_label` still defaults to `"uncertain"` with empty `summary`.

## Next Gate

Do **NOT** declare Phase 3 production-ready yet and do **NOT** begin Phase 4 / 4.5. **Recommended next step (zero extra downloads):** decouple `prop`/`precision` canonical slots from chest-specific labels, pass each observation's actual observed component `shape` + visual descriptor into Stage 3 neutral probes (instead of raw slot titles), add explicit zero-diff `summary`/`completeness_label` synthesis, and reduce Stage 1 latency before re-benchmarking.
