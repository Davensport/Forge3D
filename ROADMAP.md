# Forge3D Development Roadmap

> **Post-Audit Alignment (2026-12-27 — R0)**: Following the independent technical audit ([`FORGE3D_TECHNICAL_AUDIT.md`](FORGE3D_TECHNICAL_AUDIT.md), commit `1e6f4df`), Forge3D adopted **Strategy B** (permissive-first AI-assisted texturing + templates + regional geometry + unified novel-view evaluation). **Phases 1–5A.2.1 below are preserved intact as completed history.** New work follows the **Revised Post-Audit Roadmap (R0–R8+)** below.

---

## Long-Term Universal Product Objective *(Approved Direction)*

Forge3D aims to let a user upload **one or more reference images** and automatically produce high-quality, optimized, textured, game-ready 3D assets (with optional artist-directed refinement throughout):

1. Automatic reference analysis.
2. Intelligent asset decomposition.
3. Automatic component identification and segmentation.
4. Complete base geometry generation.
5. Independent high-resolution regional generation.
6. Anatomical reconstruction where appropriate (templates for hands/fingers/eyes/heads).
7. Automatic component fitting and assembly.
8. AI-assisted coherent texturing.
9. Physically appropriate material generation.
10. Automatic visual and geometric quality evaluation.
11. Mesh optimization and topology preparation.
12. UV generation and texture baking.
13. LOD and collision generation.
14. Future rigging and animation preparation.
15. Godot-compatible export.
16. Optional artist-directed refinement throughout.

**Supported Universal Asset Categories (Zero Character-Specific Core Assumptions):**
Humans · Creatures · Animals · Props · Weapons · Armor · Architecture · Furniture · Vehicles · Vegetation · Modular Equipment · Custom Objects.

### Permanent Requirement: Local Runtime Autonomy & Unattended Batch Operation *(D12)*

Antigravity is the **development tool** — Forge3D must own the runtime intelligence and processing capabilities. After installation, Forge3D must independently generate, inspect, diagnose, correct, regenerate, and export assets **100% locally and offline**, including unattended batch generation of large asset libraries without subscription limits, external API calls, cloud inference, or per-generation token costs.

- **Required Future Runtime Capabilities**:
  - Deterministic geometry and material validation
  - Local AI-assisted visual inspection *(preserving the frozen Phase 3E VLM system until its accuracy is properly reevaluated)*
  - Reference similarity evaluation
  - Anatomical and functional validation
  - Automatic targeted correction & regional regeneration
  - Configurable quality thresholds, bounded retry, and rollback mechanisms
  - Confidence-based escalation to user review
  - Unattended batch processing with persistent job queues and recovery
  - Resource-aware GPU and RAM scheduling
  - Fully offline application operation after installation
- **Mandatory 5-Bucket Attribution During Development**: Never silently treat external-agent visual inspection as completed Forge3D automation. Reports must distinguish: (1) problems detected automatically by Forge3D, (2) problems detected via external agent inspection, (3) corrections performed automatically by Forge3D, (4) corrections requiring developer-written adjustments, and (5) corrections requiring artistic user judgment. Convert recurring inspection and correction techniques into reusable production code where practical.
- **Future Zero-Intervention Validation Gate**: Future end-to-end validation (R5 / R8+) must generate previously unseen assets through the **actual Forge3D application** without Antigravity intervention, asset-specific code changes, or manual developer corrections.

---

## Approved Architectural Decisions (D1–D11)

| ID | Decision | Status | Summary |
| --- | --- | :---: | --- |
| **D1** | Overall Strategy | Approved | Strategy B, starting with high-value no-download wins from Strategy A (R1) |
| **D2** | Licensing | Approved | Retain existing `Hunyuan3D-2mv`; prefer permissive licenses for new additions; do not deepen Tencent exposure without explicit review |
| **D3** | Additional Downloads | Approved (Gated) | R2 prep only during R1; actual downloads/installs require separate explicit user approval |
| **D4** | Python Environments | Approved | Keep desktop `.venv` on Python `3.13`; allow per-worker isolated pinned Python (`3.10`/`3.11`) for future AI workers |
| **D5** | Existing Refinement / VLM | Approved | Freeze new feature development on Phase 4 refinement engine & Phase 3E VLM inspection (maintain & bug-fix only; do not delete) |
| **D6** | Evaluation & Stopping Rule | Approved | Unified evaluation harness (`scripts/forge3d_eval.py`), compact PNG sheets, novel-view testing, reusable stage cache, two-strikes rule, preserve 4-tier testing |
| **D7** | Anatomical Templates | Approved | Reusable CC0 / permissive / in-house templates for hands, fingers, eyes, heads |
| **D8** | Reference Preservation | Approved | Primary-reference preservation, confidence-aware secondary integration, provenance separation (original / corrected / inferred / procedural / AI) |
| **D9** | Texture Studio UI | Approved | Defer interactive Texture Studio UI (old 5A.3) until after R3 hero Drake milestone (→ **R7**) |
| **D10** | Advanced Technologies | Approved | Defer Strategy C (`TRELLIS.2`, `Hunyuan-2.1 PBR`, `SAM 3D Body`) until evidence justifies per asset category |
| **D11** | Generalization Testing | Approved | Test unfamiliar holdout assets (hard-surface, architecture, vegetation, weapons) in **R5** |
| **D12** | Local Runtime Autonomy | Approved | Forge3D owns all runtime generation, inspection, diagnosis, correction, regeneration, batch queueing, and export locally/offline (zero Antigravity/cloud/token dependency); preserve frozen VLM inspection until reevaluated; zero-intervention unseen-asset validation |

---

## Revised Post-Audit Roadmap (R0–R8+) & Reconciliation

| Milestone | Status | Scope | Reconciles Previous Plan |
| --- | :---: | --- | --- |
| **R0** — Architectural Alignment & Efficiency | **Implemented (2026-12-27)** | Update docs/roadmap, freeze Phase 4/3E features (D5), document D1–D11, Python per-worker policy (D4), two-strikes rule (D6) | Replaces pending `5A.3 → 5A.4 → 4.5C → 5B` order |
| **R1** — Existing Pipeline Corrections & Unified Evaluation | **Implemented (2026-12-27)** | Lighting/AO policy, controlled A–F ablation, primary-view projection + guarded DIS flow, reusable stylized material mode + unsupervised auto-zones, depth-aware occluder mask, procedural eye socket analysis/test, Scout hand diagnostics, calibrated Blender↔Godot AgX + Sky-IBL parity, `scripts/forge3d_eval.py`, stage caching, `GodotShowcase_R1` | High-value Strategy A no-download subset |
| **R2** — AI-Assisted Texturing Comparison & Fusion | **R2-A & R2-B Accepted (2026-12-27)** | **R2-A** (`4a9be4f`): isolated `.venv-tex`, 5 SHA-256-verified models (`14.784 GiB`), user selected **V3 MV-Adapter** base + **V1 R1** facial detail (rejected V0/V2/V4). **R2-B** (`c7ae157`): user accepted **V5** AI-first regional fusion as preferred Drake texture baseline | Locks V5 texture direction |
| **R3-A** — Regional Geometry Foundation & Head Reconstruction | **Accepted (2026-12-27)** (`d3dc12f`) | Stage 7 MV-Adapter per-view VAE (`8,157.5 MiB`, `43.15s`, `SSIM=0.9998`, `5.0×`/`7.4×` faster); universal regional schemas/pipeline; `512³` `FlashVDM` head matrix (`R1`/`R2`/`R3`); derived `R2` preview (`12p/1f`) + `70k` proxy (`78.25%` head); Scout+Chest validation; 4 clay/wire sheets + `GodotShowcase_R3A` | Establishes universal regional geometry base |
| **R3-B** — Functional Eyes, Eyelids & Mouth Anatomy | **Implemented & Polished (2026-12-27)** (`310fa65`) | Repaired watertight `R2` (`bd 304→0, deg 451→0`); balanced proxy; sealed zero-gap closed mouth, buccal inner cheeks, mandible-fitted gums, varied interlocking fangs, muscular 3-bone tongue, glTF-exportable procedural micro-scaled eyelids, expanded 3D painted-eye erasure | Resolves R3-B user artistic review defects |
| **R3-C** — Individual Digits, Claws & Extremities | **Implemented (2026-12-27)** (`6323f67`, `b0490b2`) | Auto wrist/ankle detection, BFS flood-fill shard-free trim, Drake 4-digit clawed hands & 3-toe feet (scaled UV palms, zero dorsal claw slivers), Scout representative 5-finger human hand w/ opposable thumb & full-fist/wave animation fix | Replaces fused creature/human mittens |
| **R3-D** — Organic Assembly & Topology Refinement | **Implemented (2026-12-27)** (`6323f67`) | Protected Taubin neck-seam collar smoothing & lift (`26,164` verts, `bd=0/nm=0/deg=0/loops=0`), category/style-configurable `TriangleBudgetProfile`, regional protection zones, per-component triangle accounting | Prepares coherent balanced hero mesh |
| **R3-E** — Complete Hero Drake, Godot & App Workflow | **Implemented (2026-12-27)** (`b0490b2`, `ce6ace6`) | Complete 4K `Drake_Hero_R3E.glb` (`33.7 MB`, `108,010` tris, `54` bones, `19` Actions, `116.1s`), verified `GodotShowcase_R3E` (`ok=True, 18 meshes, 24 mats, 0 errors`, `ps1/bat` tested), regional/state ref architecture (`a3553bc`), desktop `Pipeline` tab (`WorkflowPanel`) | First usable end-to-end Forge3D workflow |
| **R4** — Human Reconstruction Using Reusable Technology | Proposed *(Next: Full Body)* | Full Scout base-head/body wrap, refined human eye sockets, Rigify rig + full-body deformation stress test (representative 5-finger hand already proved in R3-C) | Former Phase 6 + humanoid slice of Phase 7 |
| **R5** — Generalization Across Unfamiliar Categories | Proposed | 3+ unseen holdout assets (hard-surface vehicle/architecture, vegetation, weapons) with zero per-asset code (D11) | Eliminates 3-asset overfitting |
| **R6** — Intelligent Automated Asset Decomposition | **Foundational Modular Slice Implemented (2026-12-27)** *(Full SAM/VLM + Geometry Nodes preserved)* | Universal geometry/ref component identifier, `Standard`/`Hybrid`/`Modular` modes, instanced Cart wheels/axle/handles, Workbench hollow sliding drawers & glass/liquid props, Sword modular parts & gem swap, `ComponentLibraryManager`, `GodotShowcase_Modular` | Brings modular generation & library reuse forward while preserving full R4/R5/R6/R7/R8+ |
| **R7** — Interactive Texture Studio UI | Proposed *(Deferred by D9)* | OpenGL 3.3 Core PBR viewport (`sampler2D` GGX), channel/coverage/provenance/zone modes, live editing, `Forge3D_Textured` sync | Former Phase `5A.3` |
| **R8+** — Rigging, Optimization, Strategy C & Packaging | Proposed *(Deferred by D10)* | `UniRig` non-humanoid rigging, LOD/collision export, overnight autonomous mode, conditional Strategy C backends (`TRELLIS.2`, `Hunyuan-2.1`, `SAM 3D Body`), Windows installer | Former Phases `5B`, `7`, `8`, `9` |

---

## Completed Historical Milestones (Phases 1–5A.2.1)

## Phase 1 — Foundation & Blender Integration *(Complete & Verified)*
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

## Phase 2 — Local Image-to-3D Generation *(Complete & Live-Verified)*
- [x] Isolated AI worker environment (`D:\Forge3D\.venv-ai`, PyTorch `2.14.1+cu126`, `hy3dgen v2.0.2` `--no-deps`)
- [x] Backend adapter abstraction (`GenerationBackendAdapter`) + `Hunyuan3DLocalBackend` over authenticated localhost IPC
- [x] Functioning Model Manager (exact HF manifests, pre-download confirmation, resumable HTTP Range download, SHA-256 + safetensors header verification, Load/Unload/Remove)
- [x] Multiview reference preprocessing & preview (aspect-preserving 512×512 cutouts, verified anatomical Left/Right alignment, explicit retained view reporting)
- [x] 13-state generation job runner, sequential VRAM candidate generation, cancellation, CUDA OOM handling, non-destructive validation, Blender `Forge3D_Generated` import
- [x] Downloaded & verified `tencent/Hunyuan3D-2mv` (`4.59 GiB`, SHA-256 verified) and completed live offline GPU single-view/multiview benchmarks on RTX 4070 Ti SUPER
- [x] Phase 2.1 async `O(F)` mesh loading/validation, `GuiResponsivenessWatchdog` stack dumps, clean startup Cube removal, parent PID watchdog & project recovery

## Phase 3 — Local AI Vision, Inspection & Visual Quality Analysis *(3A–3E Implemented & Evaluated — Deterministic-First Hybrid Architecture Adopted)*
- [x] **3A**: Standardized 10-angle nondestructive Blender 5.2 inspection rendering pipeline (`clay`, `silhouette`, `depth`, `normal`, `ao`, `wireframe`, `original_material`, content-addressed cache, `pipeline_version=3`), viewport lighting presets (`Neutral Studio`, `Sculpt Inspection`, `Soft Studio`, `High Contrast`, `Original Material`), clay shader, exposure, grid-below-asset controls, fixed progress reporting, and on-demand Blender EEVEE Studio Preview
- [x] **3B**: Deterministic `O(F)` / `O(F log F)` geometry inspection engine (non-manifold, boundary loops, degenerate, NaN/Inf, duplicates, connected components & floater heuristic, inconsistent winding, watertight/volume, aspect ratios, polygon density, bounded self-intersection/thin-region/curvature checks) + Phase 3B+ multi-start isotropic silhouette comparison, thickness filtering, negative-space opening detection (`filled_opening`/`extra_opening`), and front/back + L/R asymmetry axes
- [x] **3C**: Depth-aware visibility-correct 2D→3D region projection, manual rectangular ROI selector, regional reference provenance & 1024px close-ups, versioned Pydantic inspection report schemas, SQLite indexing, JSON/HTML export, transparent 8-indicator Quality Scorecard (`N/A` when unmeasured), candidate report diffs, read-only agent advisory interfaces, and full Inspect Workspace UI
- [x] **3D**: Centralized `GpuResourceManager` (sequential residency, VRAM reserve, OOM recovery, pinning), interchangeable `VisionBackendAdapter` (`LlamaCppVisionBackend`, `ExternalOpenAIVisionBackend`, `TransformersVisionBackend`), category-specific anti-hallucination prompts, bounded-retry structured JSON validation, `.gguf` header verification, and Model Manager/Settings integration
- [x] **3E**: Installed & verified `Qwen3-VL-8B-Instruct Q8_0` + `F16 mmproj` (`9.19 GiB`, zero extra deps); implemented **Observe-Then-Compare (`obs_v5`) + Hybrid Fusion (`hybrid.py`) + GT Evaluator (`eval_metrics.py`)**; completed frozen 3-tier validation. **Readiness split**: Deterministic mesh & CV layers validated (`100%` CV precision, `88.9%` recall, `100%` fresh holdout localization accuracy, `0/4` control FPs); uncorroborated VLM-only findings remain **advisory-only** (`~41%` precision, `0/8` Tier-3 GT accuracy). See [PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md) §1.

## Phase 4 — Reversible, Deterministic-First Geometry Refinement *(4A–4D Complete & Verified — See [PHASE4_ARCHITECTURE.md](PHASE4_ARCHITECTURE.md))*
- [x] **4A — Transactional Repair Loop & Deterministic T0/T1/T2-Proof**: Immutable raw SHA-256 guard, `WorkingCopySandbox`, `RepairTransaction`, `DefectCluster` consolidation, Deterministic-First Authority Gate (`suggest_only` default; Tier 3 AI-only **never** auto-edits; T2 restricted to isolated validation fixtures), SQLite `refinement_runs`/`refinement_steps`, crash recovery, 6 pure `bpy`/`bmesh` guarded repair ops, shape-aware contour prism cutter with border/rear/alignment guards, 11-category Accept/Reject Oracle (with spatial protected-region & preexisting-SI Moller verification), automatic rollback (`2–55 ms`, crash relaunch `1,353 ms`), isolated `Treasure Chest Test` T0 smoke, HTML/MD visual proof panels, **`79 passed, 1 skipped`**, desktop **`max_stall_ms=198.5 ms`, `0` GL errors**
- [x] **4A.1 — Geometry Integrity, Export Fidelity & Repair Quality Hardening**: Fixed GLB normal-attribute fabrication (`export_normals=has_vertex_normals_attr`, `merge_vertices=True`) & degenerate hole-punching (manifold-safe edge collapse); verified exact byte-identical `RT1=RT2=RT3` (`8,896,328 B`) & repaired re-export (`8,894,276 B`, `deg=0, bd=0, nm=0`) on `Treasure Chest Test` disposable copy; separated 13 render-vs-geometric topology metrics; added `residuals.py`, `clean_boolean_residual_fragments` (`T2`), bounded tight/conservative cutters, explicit `RepairOutcome` (`fully_repaired` / `improved_but_incomplete` / `rejected` / `rolled_back` / `requires_human_review` / `unchanged`), frozen-camera multi-view + wireframe close-up panels, standalone base64-embedded HTML report (`4.83 MB`), 3 fresh generalization fixtures, 6 actual post-edit rollback validations (all targeted checks PASS), **`88 passed, 1 skipped` + `3/3` real-GPU**, desktop **`max_stall_ms=224.9 ms`, `0` GL errors**
- [x] **4B — Protected Deformation Masks & Silhouette Envelope Correction**: Persistent quantized geodesic vertex groups (`Forge3D_Target_*`, `Forge3D_Lock_*`) with zero air-gap leakage, 5 headless `bmesh` deformation modes + `blend_seam_and_cleanup_residual`, DT-gradient multi-view silhouette correction solver with conflict/radial detection, bounded 3-candidate + baseline search, index-safe pre/post deformation gates, **9/11** dev `fully_repaired`, **4/4** controls, **7/7** unsafe rollbacks, **2/3** residual seam cases upgraded to `fully_repaired` (`t3_duplicated_rear_exhaust` `0.991`, `duplicated_asymmetry` `0.993`), **2/4** fresh holdouts `fully_repaired` (reported separately), real-world audit + dense 771k-vert Drake mask benchmark (`17.03s`, all 4 source SHA-256 intact), standalone HTML report (`4.17 MB`), **`98 passed, 1 skipped` + `3/3` real-GPU**, desktop **`max_stall_ms=228.8 ms`, `0` GL errors**
- [x] **4C.1 — Surface Quality, Evaluation Integrity, Performance Optimization & Real-World Readiness**: Canonical `Red=Missing, Blue=Excess` semantics unified across overlays/proofs/cards + inverse-registered clay ROIs + unclipped structured proposal footers + Clay Normal-Grad diagnostic tile; independent per-defect `DefectCompletionRecord` tracking + vectorized `O(F log F)` surface-quality/crater/cavity evaluation separating `reference_fidelity_ok` from `surface_quality_ok` (`h4c_multi_defect_twin_bulge_dent` honestly reclassified from 4C's false `fully_repaired` → `improved_but_incomplete`, `1/2` unresolved); manifold-safe `adaptive_subdivide`, Hermite root taper, inverse-edge-length tangential Taubin smoothing, progressive dent bowl recovery, and opposite-view slice consistency; `StageProfiler` + persistent `render_bridge` + early rejection + shared checkpoints (**`228.92s → 121.12s`, `1.89×` profiler; `3,364s → 1,592s`, `2.11×` full suite**); `4/4` fresh unseen 4C.1 holdouts reported separately; disposable-copy `T0` hygiene **PASS** on `Treasure Chest Test` (`deg 52→0, bd 0→0`) & `Drake Creature Test` (`deg 1,022→5, bd 0→0`) with all 4 sources intact; **`115 passed, 1 skipped` + `3/3` real-GPU**, desktop **`max_stall_ms=227.2 ms`, `0` GL errors**, `0` orphans; standalone HTML (`19.40 MB`)
- [x] **4D — Live Blender Sync, Approval Workspace UI & Budget Governance**: `Refine Studio` UI (`RefineWorkspacePanel`, `Approval`/`Protected`/`SyncConflict` dialogs, `Refine History` timeline, `F11` expanded viewport), OpenGL 3.3 Core `normals`/`curvature`/draggable `wipe` compare & 3D `Target`/`Protected`/`Defect` overlays (with Z-up↔Y-up AABB conversion), 4 approval modes (`suggest_only` default, `approve_each`, `supervised_auto_safe`, `bounded_auto_verified`), non-destructive `dry_run_no_commit` previews, stale approval invalidation, non-bypassable `can_accept` gates, persistent branching SQLite `refinement_timeline`/`refinement_rejections`, paired contour-shift detection (`contour_deviation` → `T2 deform_localized_region`, never blind trim), live Blender `Forge3D_Refined` sync w/ manual-edit conflict block/pull & disconnect recovery, `ManagedRenderWorker` RSS/job/idle boundary recycling, permanent 4-tier testing workflow, **`7/7` Tier 1 (`1.81s`), `2/2` Tier 2, `13/13` Tier 3 real-GPU acceptance (`PASS`, `166.61s`, `gl_errors=0`, `orphans=0`, `originals_sha256_intact=True`), `124 passed, 1 skipped` full offscreen pytest, `3/3` real-GPU desktop (`7.78s`)**, standalone embedded HTML (`4.53 MB`, 14 real screenshots). Targeted post-4D Drake `T2` paired contour-shift fix committed locally (`2015bba`, `18/18` mandatory gates PASS on disposable Drake copy).

## Phase 4.5 — Universal Modular Asset System & Regional Reconstruction *(4.5A–4.5B Complete & Verified; 5A+ Pending Approval — See [PHASE4_5_ARCHITECTURE.md](PHASE4_5_ARCHITECTURE.md))*
- [x] **4.5A — Universal Component Architecture, Region Selection & Regional Generation**: Asset-agnostic Pydantic component/socket/assembly schemas (zero character-hardcoding), 13-value `AssetCategory`, SQLite `assemblies`/`components`/`component_sockets`/`component_history`/`texture_sets` tables, `oriented_plane`/`oriented_box`/`geodesic_seed_radius`/`connected_component` extraction (`component_ops.py`), auto-cropped + dedicated component refs with override precedence, `Components` (`Parts`) workspace UI + GL 3.3 Core gizmos & ray picking, live sequential `Hunyuan3D-2mv` regional generation (`Drake Head` `618k`/`581k` verts from 4 dedicated refs; `Treasure Chest` lock variant `74k` verts), `Scout Head` `22`-island & `4.84×` boundary-density audit, `all_originals_sha256_intact=True`, **`135 passed, 1 skipped` + `3/3` real-GPU**, standalone HTML proof (`3.42 MB`).
- [x] **4.5B — Component Fitting, Socket Assembly & Seam Integration** *(Committed `85061a7`)*: Mode 1 Rigid/Detachable Socket Assembly (`Treasure Chest` repaired lock mount, trimmed band-free lock variant, repeated swap/restore, articulated lid `0°/35°/70°` around rear `Socket_lid_hinge`) + initial Mode 2 Localized Collar-Band Seam Merge + `Forge3D_Assembly` live Blender sync w/ manual-edit conflict block & pull + Godot-compatible modular GLB export verifier (`godot_engine_import_tested=False`, not installed).
- [x] **4.5B.1 — Localized Seam Quality Hardening & Safety Gate Integrity** *(Committed `63bfc3f`)*: Replaced single-step index-ratio zipper with boundary-loop conditioning (cut-rim triangulation + live-`BMVert` collapse/split), arc-length cyclic phase alignment, multi-ring cubic Hermite transition loft (`11–14` rings capping density jump `<= 1.32×`), local edge flipping, exact BFS half-edge normal propagation, and exact narrow-phase `intersect_ray_tri` self-intersection verification. Added anti-spoofing 4-state `AssemblySafetyReport` (`passed`/`passed_with_warnings`/`failed`/`unverified`) with all 5 counts on the UI badge and disabled Accept on `failed`/`unverified`. Eliminated baked `Original_Ghost` double-head/4-horn preview bug (`3` nodes → strictly `2` nodes). Standalone data-driven HTML proof (`8.28 MB`).
- [x] **4.5B.2 — Attachment Boundary Preparation & Organic Transition Quality**: Fixed Blender 5.2 `bmesh.ops.subdivide_edges` cross-island `BMVert` handle invalidation inside `_condition_boundary_edges`, added universal axial cross-section pedestal auto-clip (`CandidatePrepSpec.auto_detect_pedestal_clip`) and boundary compatibility diagnostics, and upgraded lofting to 2-ring tangent smoothing + Fritsch-Carlson monotonic axial Hermite clamping. Matched oblique Scout collar cut (`z=0.716, +20°` host / `z=-0.820, +20°` cand) removed `109v` protruding chin shelf: **Scout `PASSED (13p/0w/0f/0u)`** (`cand cond=[916,0]`, `0.0%` slivers, max AR `2.65`, `45.4°` dihedral, `0` SI / `0` inv / `0.000000` disp); **Drake C2 regression `PASSED (13p/0w/0f/0u)`** (`dihedral 113.5° → 35.5°`, max AR `8.84 → 4.32`, `0.0%` slivers, 2-horn silhouette intact). Standalone data-driven HTML proof (`7.47 MB`).

## Phase 5 — Materials, UV Mapping & Texturing *(5A.1–5A.2.1 Complete & Verified — 5A.3+ Pending User Review — See [PHASE5_ARCHITECTURE.md](PHASE5_ARCHITECTURE.md))*
- [x] **5A.1 — Master Archival, Proxy Optimization, UV Unwrapping & Cycles Baking** *(Complete & Verified 2026-12-26, `c115733`)*: Promoted all 3 masters to permanent `H:\Forge3D\Projects\` (`Drake_C2_Master`, `Scout_Human_Master`, `Treasure_Chest_Modular_Master`, zero temp path leaks, `SHA256_MANIFEST.json`), restored `default_projects_dir` & configured existing `Godot 4.7.2`, added global `FORGE3D_CONFIG_DIR` pytest isolation, installed `xatlas 0.0.11` (MIT, `cp313` wheel) + Smart UV fallback, calibrated continuous feature-weighted decimation (`Drake 35k/70k/120k`, `Scout 48k`, `Chest 11,998t` 3-part rigid split), Cycles `CUDA` high-to-low `2K/4K` baking (Normal, AO, Curvature, Cavity, Component ID, Pos/Nrm EXR, **`99.901%–99.993%`** true RGB ray coverage), and live headless **Godot 4.7.2** import smoke (`ok=True`, `0` errors)
- [x] **5A.2 — Multi-View Ref Projection, Delighting, Unseen Fill, Zone PBR & Godot Export** *(Complete & Verified 2026-12-27, `9e386e1`)*: Blender 5.2 raw `.f32` EXR/depth export + exact `"glTF Material Output"` shared packed `ORM` GLB export, depth-buffered domain-scaled projection with dedicated component precedence (`Drake Head`, `Scout Head`), Lab balance & smooth disagreement sharpening, Tier-A deterministic delighting, asymmetry-guarded symmetry mirroring + pull-push/Telea fill + procedural wood interior (`Chest` `38.4%` box / `23.7%` lid), 13 universal PBR presets & editable material zones, corrected `Chest` lock-swap SHA-256 hash isolation (`True`) & 5A.1 UV/missed-ray audits, and live **Godot 4.7.2 Vulkan Forward+** import + in-engine screenshot proof (`ok=True`, `0` errors on Drake, Scout & Chest)
- [x] **5A.2.1 — Texture Fidelity, Projection Accuracy & Material Integrity** *(Complete & Verified 2026-12-27)*: Fixed cage self-intersection (`uv_raster.py` analytical UV rasterizer `p99=0.70–0.89 mm`, BVH-clamped adaptive safe cage, `sanitize_baked_normal_and_ao()` -> **`0` inverted normals** across all 5 components); fixed `xatlas` UV-split island deletion in `_keep_largest_island_bm()`; added universal `clip_side` clip-boundary-aware registration (`Scout head:front IoU=0.9588`, eliminated double-eye illusion); smooth `dominant_view` softmax partitioning; non-destructive `align_rigid_attachment_to_socket()` + host `occluder_mask` (`Chest Root=6.60%, Lid=1.78%` excluded behind lock, zero ghost lock); bilateral/specular-invariant material cleanup; calibrated Blender↔Godot 4.7.2 neutral parity (`BL=46.4 / GD=47.9`, `0` errors); AI feasibility review (`StableDelight`/`MV-Adapter`/`Hunyuan3D-Paint`, research only). Honest verdicts: **all 3 `VISUALLY PASSED WITH LIMITATIONS`**. `175 passed, 1 skipped` offscreen + `3 passed` real-GPU GL.
- [ ] **5A.3 — Interactive Texture Studio & OpenGL 3.3 Core PBR Viewport** *(Proposed — Pending User Approval)*: OpenGL 3.3 Core `sampler2D` Cook-Torrance GGX PBR shader, channel/coverage/provenance/zone inspection modes, high-poly vs proxy wipe compare, `Texture` tab with interactive material-zone editing, version history, Restore Original, and Live Blender `Forge3D_Textured` sync
- [ ] **5A.4 — Optional AI Delighting & Pure-Diffusers Unseen Fill** *(Proposed, Approval-Gated)*: Model Manager manifests for optional `StableDelight` (`Apache 2.0`, `~3.3 GB`) and/or pure-Diffusers `MV-Adapter` `ig2mv_sdxl` (`~10.8 GB`, **zero `nvdiffrast`**) behind `GpuResourceManager` sequential residency
- [x] **4.5C — Modular Component Libraries, Variants, Geometry Nodes & Assisted Segmentation** *(Core Library & Fidelity-Preserving Modular Hybrid Complete 2026-12-27; optional Geometry Nodes / `SAMPart3D` remain future enhancements)*: Shared `H:\Forge3D\ComponentLibrary\` with immutable SHA-256 reuse, 4-mode workflow (`Standard` / `Fidelity Hybrid` / `Draft Modular` / `Detailed Modular`), master-harmonized 1K/2K PBR, automated visual fidelity QC & rollback, and interactive 3-way Godot 4.7.2 showcase. Original R4/R5/R6/R7/R8+ objectives preserved intact.
- [ ] **5B — Complete Local PBR Texturing Pipeline** *(Proposed — Pending User Approval)*: Full AI PBR decomposition/synthesis (e.g., `StableMaterials` or optional future `Hunyuan3D-Paint-2.1` after Windows/license review), cross-component palette harmonization, seam healing, and 4K Principled BSDF material library

## Phase 6 — Specialized Character & Creature Systems *(Proposed — Pending Approval)*
- [ ] Licensed, animation-ready anatomical base meshes
- [ ] Body proportion & facial landmark fitting
- [ ] Separate eyes, teeth, fingers, clothing layers, hair cards

## Phase 7 — Retopology, Rigging & Deformation Testing *(Proposed — Pending Approval)*
- [ ] Target game-budget retopology & LOD generation
- [ ] Skeleton generation, skinning, weight painting (leveraging `rig_bone_hint` sockets from Phase 4.5)
- [ ] Pose/animation deformation stress checks

## Phase 8 — Extended Autonomous Processing & Optimization *(Proposed — Pending Approval)*
- [ ] Overnight (4–12h) and Precision (12–24h) multi-candidate refinement orchestration
- [ ] Intelligent checkpoint pruning & disk usage management
- [ ] Thermal/VRAM watchdog and automatic recovery

## Phase 9 — Godot Export, Validation & Windows Packaging *(Proposed — Pending Approval)*
- [ ] Dedicated Godot 4.x export preset (orientation, transforms, PBR, skeletons, animations, collisions, LODs)
- [ ] Automated export validation suite
- [ ] Packaged Windows distribution & installer
