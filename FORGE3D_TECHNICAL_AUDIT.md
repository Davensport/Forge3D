# Forge3D — Independent Technical & Architectural Audit

**Audit date**: 2026-12-27  **Baseline commit**: `61df7b8` (Milestone 5A.2.1)  **Scope**: Documentation only. No code, assets, models, or dependencies were changed.
**Host**: RTX 4070 Ti SUPER 16 GB · Ryzen 9 7900X · 32 GB DDR5 · Windows 11 · ~2 TB SSD

**Evidence base.** I read the following directly:
- `AGENTS.md`, `PROJECT_STATUS.md`, `ROADMAP.md`, `PHASE4/4_5/5_ARCHITECTURE.md` headings and key sections, `TESTING.md`, `DEPENDENCIES.md`.
- The source tree: line counts for every module, plus a full read of `texturing/pipeline.py`, `delighting.py`, the registration code in `projection.py`, the generation presets, and the per-asset zone builders in `scripts/`.
- Every embedded image from `milestone45a_report.html`, `milestone45b2_report.html`, `milestone5a1_report.html`, `milestone5a2_report.html` and **`milestone5a2_1_report.html`** (I extracted and viewed them).
- The raw proof renders and Godot screenshots under `milestone5a2_1_proof/`.
- The original references and the final `base_color.png` / `ao.png` atlases in `H:\Forge3D\Projects\*_Master`.

Technology claims come from two independent research passes over official repositories, model cards and LICENSE files. Each claim carries one of these tags:
- **[V]**: verified against a primary source.
- **[V-2nd]**: secondary or community source.
- **[E]**: my estimate.

No hardware benchmarks were run during this audit, so every timing on your machine is **[E]**.

---

## 1. Executive Assessment

**Bottom line.** Forge3D's *infrastructure* is solid and worth keeping:
- Authenticated IPC and Blender bridge.
- Isolated workers.
- GPU residency management.
- Async UI.
- Immutable masters and SHA-256 protection.
- Cycles baking.
- glTF / Godot export.

The *asset quality* problem is **not** a polish problem. It comes from four structural limits, and further milestones of deterministic tuning will not remove them:

1. **The geometry is the ceiling.**
   - Hunyuan3D-2mv at `octree_resolution` 256–380 across a whole body cannot resolve fingers, eyelids, eyeballs, teeth or thin straps.
   - Scout's hands are mittens. His eyes are closed slits sculpted into deep sockets. The Drake's hands are blobs carrying three claws.
   - No texture technique can fix this.
2. **Texturing projects four inconsistent 2D images onto geometry that doesn't match them, and the alignment can't compensate.**
   - The references are AI-generated turnaround images. They are not mutually consistent: hair volume, beard shape and face proportions differ between views.
   - They are registered with **only isotropic scale and translation**, onto orthographic renders. There is no feature correspondence and no non-rigid warp.
   - The result is the hair/skin patches, beard blotches and smeared eyes in the proof renders.
3. **Lighting is counted twice.**
   - The references already contain baked key light, shadows and ambient occlusion.
   - The pipeline then adds a baked AO map (ORM.R), a tangent normal map, and real-time shading of generated geometry whose eye sockets and brow are deeper than in the reference.
   - The result is the "raccoon-eye", darkened final PBR. This is the main reason Scout's **Final PBR (H) looks worse than Front-Only Raw (C)** (see §4.1).
4. **The "universal" pipeline is hand-tuned per asset.** Material zones are hand-written per asset in validation scripts (`_build_scout_zone_config()` etc.), with hard-coded world-space bounding boxes and RGB prototypes. The same applies to cut planes (`z=0.716, +20°`), detach offsets and manual scales. Nothing in the texturing path runs unattended on a new asset.

**Independent verdicts** (details in §3):

| Asset | Previous verdict | My verdict |
| --- | --- | --- |
| Drake C2 | Passed with limitations | **Best of the three.** Acceptable as a *prototype at gameplay distance*. **Fails close-up** (eyes, hands, neck band). |
| Scout Human | Passed with limitations | **Fails** as a hero or close-up character. Marginal as a distant NPC. |
| Treasure Chest | Passed with limitations | **Fails style fidelity.** A simple hand-modelled chest would beat it. |

**Where effort went.** By line count, the project has put roughly:
- ~12.7k lines into a Phase 4 deterministic mesh-refinement engine.
- ~15k lines into one-off per-milestone validation and proof scripts.
- ~80 MB into HTML proof reports.

This is far more than went into the few levers that actually determine perceived quality: better geometry, better source images, learned delighting and materials, and correct UV texel allocation.

**Recommendation (details in §12–14).** Stop polishing the deterministic texture pipeline. Re-architect around four ideas:
- **Projection-first, generation-completed texturing**, with learned per-view delighting and PBR.
- **Template- and procedural-based anatomically sensitive parts**: hands, eyes, teeth, base topology.
- **Higher-resolution regional geometry.**
- **A single golden-asset visual harness** that judges assets from viewpoints that are *not* the reference cameras.

Start with a **timeboxed texture bake-off on the Drake** (§13). It answers the most important open question, *"what does a modern generative texturer buy us over projection on this hardware?"*, in about a week instead of another milestone.

---

## 2. Existing Architecture Assessment

### 2.1 Systems worth retaining (demonstrated value)

| System | Location | Why keep it |
| --- | --- | --- |
| Authenticated loopback IPC, offline guards, PID-scoped Emergency Stop, parent-PID watchdog | `blender/`, `generation/worker_server.py`, `blender_addon/forge3d_bridge/server.py` | Correct, secure and reusable as the template for every new model worker |
| `GpuResourceManager` (sequential residency, reserve, pinning, OOM handling) | `hardware/gpu_manager.py` | Exactly what 16 GB needs once there are 3–5 models in the pipeline |
| Isolated worker pattern (`.venv-ai`, `.venv-vision`) | `scripts/setup_*` | Required by every recommended model: each needs its own Python/CUDA pin |
| Model Manager (manifests, resumable download, SHA-256, license display) | `models/` | Directly reusable for new models |
| O(F) NumPy mesh loader, async UI, freeze watchdog | `viewport/`, `ui/async_tasks.py`, `diagnostics/` | Proven fix for real freezes on 1M+ tri meshes |
| Immutable raw outputs, atomic writes, SQLite WAL, archival with SHA manifest | `project/`, `core/` | Correct non-destructive foundation |
| Cycles high-to-low baking with BVH-clamped adaptive cage and bake sanitizer | `texturing/baking.py`, `texture_ops.py` | Took real work to get right (`0` inverted normals); still needed with any texturer |
| Analytical UV rasterizer (position / normal per texel) | `texturing/uv_raster.py` | Fast, exact; the basis for any projector or generative re-bake |
| Depth-buffered projection core with provenance and confidence maps | `texturing/projection.py` | Keep as the **photo layer**. Replace its registration (§10) |
| Component / socket / assembly schemas, rigid sockets, seam integration (Mode 1/2) | `components/`, `assembly_ops_bl.py` | Needed for hands / head / equipment attachment in the recommended architecture |
| Packed-ORM glTF export and Godot headless import smoke | `texture_ops.py`, `texturing/godot_smoke.py` | Real end-to-end validation path |

### 2.2 Systems requiring improvement

| System | Problem | Improvement |
| --- | --- | --- |
| Reference registration (`register_reference_to_render_silhouette`) | Scale and translation only, against **orthographic** renders. Assumes refs are orthographic and mutually consistent | Estimate the camera per ref (ortho vs perspective, focal length). Add a **dense non-rigid 2D warp** of ref onto render (OpenCV DIS optical flow on edge/normal maps now; RoMa (MIT) later). Make front the master view and weight other views by confidence |
| UV strategy (xatlas on decimated triangle proxy) | Scout: **489 islands, 50.5 % packing**. Drake: 626 islands, 46.5 %. Faces and hands are split into many small charts (see `Scout_Human_Master\…\base_color.png`), so facial texel density is very low and seams cross the face | Clean retopo first (§11). Use seam-guided charts. Give head and hands their **own material / texture set**, or scale their texel density 2–4×. Target ≥70 % packing |
| Delighting (`delighting.py`) | Heuristic: glare clamp, AO lift (max +0.14), linear per-zone normal-slope removal. Cannot remove cast shadows, baked AO or rim light. The stage comparison shows F ≈ E (nearly a no-op) | Learned per-view intrinsic decomposition (Marigold-IID-Lighting / Appearance, OpenRAIL++) **before** projection. Keep the heuristic as fallback |
| Material zones (`materials.py` + per-asset configs in `scripts/`) | Hand-written per asset: Lab colour prototypes plus world-space AABBs. Not automatable. Misclassifies stylized art: the chest's matte navy bands became metallic and render as black chrome in Godot | Automatic: SAM 2.1 / SAM 3 masks on the references, labelled by the already-installed Qwen3-VL. Learned roughness/metalness from Marigold-IID-Appearance. Preset choice from the label, with the user able to edit |
| Unseen fill (symmetry mirror, pull-push/Telea, procedural wood) | Produces smears and visible boundaries (chest interior diamond, lid top streaks) | Generative completion for low-confidence texels only (§10) |
| Generation presets | Whole-body generation at 256–380 resolution; regional generation used only for heads | Use regional generation at **512** for every detail-critical part, plus template parts (§9). Use 2mv-turbo / FlashVDM for fast drafts [V-2nd] |
| Texturing is script-only | `Phase5A2Pipeline` is not wired into the UI; each asset needs a custom validation script | One `AssetPipeline` orchestrator with cached stages, callable from the UI |

### 2.3 Unnecessarily complicated systems

1. **Phase 4 refinement engine (`refinement/`, 12,728 lines, 25 files).**
   - What it contains: authority tiers T0–T4, an 11-category oracle, 4 approval modes, a DT-gradient silhouette solver, iterative tube-slice correction, four fixture generations, and three visual-report generators.
   - The idea of deforming an AI mesh until its silhouette matches is sound in principle. In practice, regenerating the region or replacing it with a template beats deformation every time the defect is semantic (missing horn, fused fingers).
   - **Recommendation:** freeze it. Keep `sandbox.py`, `transaction.py` and the SHA guard. Do not extend the solver.
2. **Phase 3E VLM inspection (`vision/`, `inspection/hybrid.py`).** Measured VLM-only precision is about 41 %, with 0/8 localization on held-out data. **Recommendation:** freeze it. Reuse Qwen3-VL only for *naming* parts and materials, where VLMs are strong, never for localization or acceptance.
3. **Per-milestone validation scripts (`scripts/run_phase*_validation.py`, ~14.9k lines) and self-contained HTML reports (4–22 MB each).** Each milestone re-implements rendering, panels, metrics and asset-specific configuration. **Recommendation:** replace them with one parameterised harness (§12.3).
4. **Seam-quality machinery for head swaps** (`assembly_ops_bl.py`, 2.1k lines: 13-check safety gate, Hermite lofting, monotone clamping, 14 collapse passes). It works and should stay. The point is that it became necessary only because the base mesh and the regional head come from independent generations at different densities. Template-based parts with known boundary loops (§9) avoid most of this.

### 2.4 Systems that should be replaced (justified)

| Replace | With | Justification |
| --- | --- | --- |
| Heuristic delighting as the primary path | Learned intrinsic decomposition per view | Evidence: F ≈ E in the Scout A–H study; baked shadows survive |
| Hand-authored material zone configs | SAM masks + VLM labels + learned roughness/metal | Required for "universal"; current configs are per-asset code |
| Deterministic unseen fill as the final answer | Generative completion (Hunyuan3D-Paint or MV-Adapter diffusion stage) for low-confidence texels | Projection cannot invent consistent unseen surfaces; mirroring and inpainting smear |
| Decimate + xatlas as the "game-ready" mesh for characters | Template wrap (humanoids) or QuadriFlow quad retopo + seam UV | Decimated triangle soup isn't animation-ready and wastes texels |
| Hunyuan3D-2mv as the *only* geometry source | 2mv (or 2.1) plus template / procedural parts, with an option for TRELLIS.2 | Fingers, eyes and hard-surface details exceed its resolution |

### 2.5 Missing functionality (ranked by impact on visual quality)

1. Learned delighting and PBR estimation.
2. Generative texture completion.
3. Dense / non-rigid reference-to-render correspondence and camera estimation.
4. Anatomical templates: hands, eyeballs, teeth, eyelids, base head and body topology.
5. Retopology with clean UV seams and texel-density control.
6. Reference consistency check, or consistent multi-view synthesis, before generation.
7. Automatic part proposal (SAM + VLM).
8. One-click end-to-end pipeline in the UI.
9. LOD chain and Godot import preset (note: Godot 4 already auto-generates LODs on import).
10. Rigging (UniRig / Rigify).
11. Perceptual visual-regression metrics.

### 2.6 Bottlenecks

**Architectural**
- Every stage is driven by bespoke scripts, and stage caching exists only for the 5A.1 bakes.
- There is no single asset graph or job DAG, so every change re-runs long chains by hand.

**Performance**
- Cold Hunyuan load: 22–52 s per worker start.
- CPU marching cubes: 13–45 s at 256–380 resolution.
- `_f32_cache` writes 64 MB per buffer per component.
- Proof generation dominates wall time (each report run takes 50–380 s plus manual review).

**Process**
- Three assets are tuned repeatedly, so there is overfitting and no hold-out set.

### 2.7 Asset-specific workarounds found

- Material zone builders with hard-coded AABBs and RGB values per asset: `scripts/run_phase5a2_validation.py: _build_scout/_drake/_chest_zone_config`.
- Hand-picked cut planes and pitches (Scout `z=0.716/+20°`, cand `z=-0.820/+20°`; Drake `origin=[0,-0.46,0.565], +16°`).
- Hard-coded lock detach offsets and per-asset `clip_side` / domain specs.
- The procedural "wood interior" layer exists for the chest.
- Production code is mostly clean. The asset knowledge lives in scripts, which is good hygiene, but it means **the "universal" claim holds only for code that hasn't yet met a new asset**.

### 2.8 Incorrect or unverified assumptions

1. **References are orthographic and mutually consistent.** They are AI-generated turnarounds: views disagree in hair, beard and face proportions.
2. **Silhouette IoU stands for fidelity.** Scout `head:front IoU = 0.9588`, yet the eyes sit on the brow bone and the face shape differs.
3. **Coverage % stands for quality.** `geom_cov = 99.99 %` and `ref_obs = 86 %` coexist with visibly wrong faces.
4. **Matched-camera renders prove texture quality.** Projecting an image from the camera you view it from reproduces that image on *any* geometry. Acceptance must use **non-source viewpoints**.
5. **Geometry defects can be corrected by deforming a bad mesh.** This holds for contour shifts, not for missing or fused structure.
6. **Heuristic delighting can recover albedo from lit artwork.**
7. **Colour clusters identify physical material in stylized art.**
8. **A decimated proxy plus xatlas is game-ready.**

### 2.9 Validation gaps

- No acceptance views outside the four reference cameras (except a few 3/4 shots).
- No perceptual metric against the reference (masked SSIM or DINO similarity at matched and novel views).
- No blind A/B rating protocol.
- No hold-out assets for texturing.
- Godot validation is an import smoke test plus screenshots, with no in-game lighting or distance tests.
- No deformation or animation test.
- No texel-density report.

---

## 3. Independent Visual Quality Assessment

Inspected from `milestone5a2_1_report.html` panels, raw renders and Godot captures.

### 3.1 Scout Human (48k tris, 2K) — **FAIL (hero / close-up); marginal at distance**

| Aspect | Observation |
| --- | --- |
| Geometry (clay `B`) | Face is broader and harsher than the reference, with a heavier brow. **Eyes are closed slits with no eyeballs or lids.** Moustache is a sculpted ridge. Hair is a lumpy blob with floating flakes. Hands are mitten-like with fused fingers (visible in the 3/4 PBR). Neck seam is still visible |
| Reference fidelity | Clothing layout matches well from the front. Identity is lost: the face does not read as the reference character in 3/4 or profile |
| Texture coherence | Skin-coloured patches inside the hair at both temples; dark beard blotches; brow-tail smears. The left sleeve carries a dark diagonal stripe (leaked strap colour) |
| Lighting / material | Final PBR is too dark and contrasty. **Raccoon eyes** from deep sockets plus AO plus the reference's own baked eye shadow. Skin has a grey, waxy sheen |
| UV / texel density | Atlas is fragmented (489 islands). The face occupies a few small islands, so detail is low and seams run near the face |
| Game usability | Silhouette and clothing are fine for a background NPC at 10 m or more. Unusable for dialogue or close camera. Not riggable for hands |

### 3.2 Drake Creature C2 (70k tris, 4K) — **Best: prototype-acceptable at gameplay distance; fails close-up**

| Aspect | Observation |
| --- | --- |
| Geometry | The regional head (380³, dedicated refs) is genuinely good: horns, spikes, snout. The body is soft and blobby, with scale detail only in texture. **Hands are blobs with 3 large claws (fused, no knuckles).** Neck-to-torso step is visible. Tail is fine |
| Reference fidelity | Colour scheme, horns, pauldron, harness and buckle all read clearly. **Eyes lost**: the bright orange eyes of the reference become thin slits or smears because the generated eye pockets don't line up with the reference eyes |
| Texture coherence | Mostly good on the body front. Smearing on horn sides at grazing angles (3/4 view). Ragged cream/blue boundary on the neck bib. The back and sides are darker and flatter (inferred / mirrored) |
| Material | Zones are just colour clusters: horns, claws and belly scales share one "cream" material. Copper pauldron reads well |
| Game usability | Good silhouette and readable at gameplay distance. Needs eyes, hands and neck fixes for a hero creature |

### 3.3 Treasure Chest Modular (12k tris, 2K) — **FAIL (style fidelity)**

| Aspect | Observation |
| --- | --- |
| Reference style | Clean stylized hand-painted look: matte navy bands, satin gold rivets, warm planks |
| Result (Blender) | Wood grain on the curved lid top is **stretched and streaked**, with white blotches (glare or unseen fill). The lock-hidden state shows a bare brown diamond mount. The interior shows a fill boundary |
| Result (Godot) | **Bands render as glossy black chrome**: the navy is lost because they were classified as metal under dim IBL. The lock is near-black. The lid top is smeared. The plastic-like specular contradicts the matte stylized reference |
| Geometry | Generated as a solid volume, then cut and hollowed. Plank seams and band edges are soft. For this asset class, primitive or procedural reconstruction (box + half-cylinder + extruded bands + instanced rivets) would beat generation outright, in 2–4k tris |
| Modularity | Socket, lid articulation and lock swap work correctly. This system is a real asset |

### 3.4 Earlier milestones (4.5A–5A.1)

**Geometry evidence**
- 4.5A regional heads at 380³ were the single biggest geometry win in the project.
- 5A.1 baking is clean (70k proxy vs master is visually near-identical in clay).
- The same 5A.1 renders already showed the Drake's mitten hands and soft body. That was the time to change geometry strategy rather than proceed to texturing.

**Process issue**
- "Passed with limitations" has repeatedly been given to results that are visibly unacceptable for the stated product goal.
- Proposed rule: a verdict must state the **viewing distance and use-case** it passes for (hero close-up / gameplay mid / background far), judged from **non-reference views**.

---

## 4. Root Causes of Current Quality Problems

### 4.1 Why Scout's "Front-Only Raw" (C) looks better than Final PBR (H)

The A–H panel isolates this cleanly. I attribute the degradation stage by stage:

| Step | What changes | Visible effect | Root cause |
| --- | --- | --- | --- |
| C (front-only, unlit, front camera) | — | Looks almost like the reference | **Projection illusion.** It's rendered from the same camera that projected the photo, *unlit* (`base_color_only`). Any geometry looks right this way, so it is *not* evidence of good texturing. From 3/4 the same texture stretches over the mismatched sockets and brow |
| C → D (multi-view dominant) | Side and back views contribute | Skin patches in the temple hair, beard blotches, brow-tail smears | AI turnaround views are **inconsistent** with each other and with the geometry. Scale + translate registration with an orthographic assumption can't align features. Softmax partitioning picks one view per texel, so view borders become visible seams |
| D → E (colour balance) | Lab balance | Slight evening, same artefacts | — |
| E → F (heuristic delight) | Glare clamp, AO lift, slope removal | **Nearly no change** | Heuristic delight can't remove baked shadow / AO / rim light |
| F → G (unseen fill + zones) | Fill, zones | Base colour ≈ E | — |
| **G → H (neutral PBR)** | Lighting + tangent normal + **AO (ORM.R)** + roughness | **Large drop**: dark sockets, raccoon eyes, waxy skin, overall darker | **Double-counted lighting.** The albedo still contains the reference's baked shading; the AO map darkens again; the generated geometry's deeper sockets and brow cast *additional* real shadows the painted reference never had. Plus skin roughness and specular with no subsurface approximation, and a low-key neutral rig |

**Conclusion.**
- The main losses come from **lighting double-counting combined with geometry/reference mismatch (G→H)**, and from **multi-view inconsistency combined with weak registration (C→D)**.
- Fundamental limits underneath: low facial texel density (UV fragmentation), and eyes that have no eyeball geometry to receive the iris texture.
- Normal-map *errors* are no longer a cause: 5A.2.1 fixed them (`0` inverted).
- Material classification is a minor factor for the face and a major one for the chest.

### 4.2 Root causes ranked across all three assets

1. **Geometry resolution and semantics** (fused fingers, slit eyes, blobby body or hair, soft hard-surface edges). Origin: whole-object latent-vecset generation at 256–380³. Fix: regional 512³, template parts, or sparse-voxel generators at 1024³.
2. **Source image inconsistency.** AI turnaround references disagree across views. Fix: treat front as master. Synthesise *consistent* side and back views from it (MV-Adapter i2mv, or Hunyuan mv) or check consistency first. Use generative completion instead of trusting inconsistent views.
3. **Registration model too weak.** Fix: camera estimation plus dense non-rigid flow, with confidence-weighted blending.
4. **Lighting double-counting.** Fix: learned delight per view. Don't ship baked AO on top of albedo already lit with AO (use AO only where albedo came from generated or unlit sources, or reduce `ao_light_affect` in Godot). Review the neutral rig exposure.
5. **UV / texel allocation.** Fix: retopo, seams, per-part texel density, separate head and hands texture set.
6. **Material inference by colour clustering.** Fix: semantic masks plus learned roughness / metal, with stylized-art presets (matte, non-metal paint) when the reference is stylized.

---

## 5. Current Technology Comparison

Full tables with source URLs were produced during research. This is the decision-relevant subset.

### 5.1 Geometry generation

| Model | Input → Output | Quality vs 2mv | Time on host [E] | VRAM native → optimized | Download [E] | Windows | License | 16 GB confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Hunyuan3D-2mv** (installed) | 1–4 views → mesh | baseline | 27–105 s measured [V, local] | ~5.3–5.8 GB measured [V, local] | 4.6 GB installed | Working | Tencent Hunyuan 2.0 Community | Proven |
| Hunyuan3D-2mv turbo / FlashVDM | same | ≈ baseline, faster | ~5–15 s [E] | ≈ same | +~5 GB | Same code | Same | High |
| **Hunyuan3D-2.1 shape** (3.3B) | 1 img → mesh | Sharper [E]; **single-view only** | 30–60 s [E] | **10 GB** [V README] | ~7 GB | Community; Py3.10 pins | Tencent 2.1 Community | High |
| Hunyuan3D-Omni | img + skeleton / bbox / points → mesh | ≈ 2.1 + pose control | ≈ 2.1 | ~10 GB [V-2nd] | ~7 GB | Community | Tencent | High |
| **TRELLIS.2-4B** | 1 img → mesh + **PBR**, open / thin surfaces | Clearly higher detail [E] | 1–3 min @1024 [E] | **≥24 GB official** [V]; 1024-cascade fits 16 GB via ComfyUI wrappers [V-2nd] | ~16 GB + DINOv3 (gated) | No official Windows; hard CUDA deps | MIT, **but nvdiffrast is NC** [V] and DINOv3 custom | Medium |
| TRELLIS v1 | 1 img → mesh, baked tex | ≈ / softer | 10–30 s | 8–16 GB | ~4 GB | Community fork | MIT (+ nvdiffrast NC) | Medium-high |
| **TripoSG** (1.5B) | 1 img → mesh | ≈ or sharper than 2.0 [E] | <1 min | **≥8 GB** [V] | ~3 GB | Light deps | **MIT** (replace RMBG-1.4 NC) | High |
| Step1X-3D | 1 img → mesh + texture | ≈ 2.x | 1–3 min | 27 GB full [V]; split ~16 GB [E] | ~18 GB | Linux-first | **Apache-2.0** | Low-medium |
| Direct3D-S2 | 1 img → mesh | High detail @1024 | ~1 min | 10 GB @512; **24 GB @1024** [V] | 5–10 GB | Linux | MIT | 512 only |
| Stable Fast 3D / SPAR3D | 1 img → textured mesh | Much lower / lower | ~1 s | 6–10.5 GB | 1–2 GB | Official | Stability Community (<$1M) | High (not useful for quality) |
| SAM 3D Objects | img + mask → shape | Strong on photos | — | **32 GB** [V-2nd] | 10 GB+ | Linux | SAM License | Low |
| Hunyuan3D-2.5 / 3.0 | — | — | — | — | — | — | **No open weights** | N/A |

**Takeaway.**
- No open model reliably produces separated, riggable fingers or proper eyes from a reference.
- **Hunyuan3D-2mv remains one of the very few open models that takes true multi-view input.** Keep it.
- Gains come from three places:
  - Regional generation at 512 (free, already supported up to `le=512`).
  - Template / procedural parts.
  - Optionally TRELLIS.2 for hard-surface and open-surface assets, if its install and licence risks are accepted.

### 5.2 Part decomposition and segmentation

| Tool | Role | VRAM | License | Fit |
| --- | --- | --- | --- | --- |
| **SAM 2.1** | Prompted 2D masks on references | <4 GB | **Apache-2.0** | Best low-risk default |
| SAM 3 / 3.1 | Text / concept-prompted masks ("left hand", "horn") | ~6–8 GB [E] | SAM License (commercial OK, gated, use restrictions) | Best quality for automatic part proposals |
| Grounding DINO + SAM | Open-vocab boxes → masks | 1–3 GB | Apache-2.0 | Mature fallback |
| Florence-2 | Caption / grounding | <4 GB | MIT | Light helper |
| Hunyuan3D-Part (P3-SAM / X-Part) | 3D part segmentation + part completion | ~24 GB full [V-2nd] | Tencent | Later / optional |
| HoloPart / OmniPart / PartCrafter | Part completion / part generation | 8–24 GB | MIT (verify) | Research-grade |
| PartField, PartPacker | 3D parts | — | **NVIDIA non-commercial** | Exclude |
| SAMPart3D | 3D part seg | 8–16 GB | MIT | Hard install, minutes per mesh |

### 5.3 Texturing, delighting and materials

| Tool | Role | VRAM | Download | Windows | License | 16 GB confidence |
| --- | --- | --- | --- | --- | --- | --- |
| **Hunyuan3D-Paint 2.0 (+ Turbo / multiview)** | Mesh-conditioned multi-view texture | ~10–14 GB paint [E]; README "16 GB shape + texture" [V] | 8.6 GB (+4.0 GB delight) [V] | **Code already in `.venv-ai`** [V]; needs `custom_rasterizer` build (needs CUDA Toolkit nvcc, not on PATH) | Tencent 2.0 | **High** |
| **Hunyuan3D-2.1 Paint (PBR)** | Albedo + metal / rough, 4K | **21 GB stock** [V]; works on 16 GB / 11 GB with `mmgp` offload [V issue #15] | 6.4 GB | Painful on Windows. Py3.10 pins. **SD2.1 config now 401 on HF** [V issue #196] | Tencent 2.1 | Medium |
| **MV-Adapter ig2mv SDXL** (diffusion stage only) | Geometry-conditioned 6-view synthesis | ">16 GB" stock [V]; ~9–12 GB with CPU offload + VAE tiling [E] | 3.4 GB + SDXL ~7 GB | Upstream texture code needs **nvdiffrast (NC)** and **cvcuda (Linux-only)** [V]. Use diffusion stage + Forge3D's own projector | **Apache-2.0** + SDXL OpenRAIL++ | Medium-high |
| Step1X-3D texture | Same idea | 27 GB with geometry [V] | 18 GB | Uses Hunyuan rasterizer | Apache-2.0 | Medium |
| TRELLIS.2 texturing | Shape-conditioned PBR | ≥24 GB | 15 GB | Hard | MIT + NC deps | Low-medium |
| **Marigold-IID-Lighting / Appearance v1.1** | Per-view albedo / shading / residual; albedo / rough / metal | ~4–6 GB fp16 [E] | ~2–3 GB fp16 [E] | diffusers-native | **OpenRAIL++** | High |
| **StableDelight** | Specular removal | ~4–6 GB | 3.1 GB | diffusers | **Apache-2.0** | High |
| Hunyuan delight v2.0 | Unlit RGB at 512² | ~3–4 GB | 4.0 GB | Code installed | Tencent | High (low-res) |
| **LaMa (big-lama)** | UV / seam inpainting | ~1 GB | ~0.2 GB | Easy | **Apache-2.0** | High |
| SDXL inpainting | Render-space fill | 6–8 GB | ~7 GB fp16 | Easy | OpenRAIL++ | High |
| **Real-ESRGAN** | View upscaling | 1–2 GB | 64 MB | Easy | **BSD-3** | High |
| Material Anything | Mesh → PBR | ~12 GB+ [E] | 8.5 GB | PyTorch3D (hard) | MIT / Apache | Medium-low |
| FLUX.1 dev Fill / Kontext, SUPIR, RGB↔X, LBM, Sapiens, Zero123++ weights | — | — | — | — | **Non-commercial** | Exclude |
| Era3D / Wonder3D | MV synthesis | — | — | — | **AGPL** | Exclude |
| SeqTex / UniTEX / TEXGen | UV-native | 24–80 GB / unreleased | — | — | — | Not viable |

### 5.4 Retopology, LOD and rigging

| Tool | Role | License | Verdict |
| --- | --- | --- | --- |
| **QuadriFlow** (in Blender Remesh) | Quad remesh | Permissive (inside Blender) | **Use now.** bpy-only, satisfies the add-on rule |
| Instant Meshes | Field-aligned quads (CLI) | BSD-3 | Good alternative (subprocess) |
| QuadWild + Bi-MDF | Best classic quads | **GPL-3** | Subprocess only |
| **meshoptimizer** | Simplify / LOD / vertex-cache | MIT | Use for LODs. Godot 4 already auto-generates LODs on import |
| MeshAnything v1/v2 | AR artist mesh | **S-Lab NC** | Exclude |
| DeepMesh / BPT / FastMesh | AR retopo (≤30k faces, stochastic) | Mixed / unverified | Not production-ready [E] |
| **UniRig** / SkinTokens | Auto skeleton + skin | MIT [V-2nd] | Best permissive auto-rig (Linux-first deps) |
| Puppeteer / MagicArticulate | Rig + skin (+ anim) | Apache-2.0 [V-2nd] | Alternative |
| **Blender Rigify** | Template rigs + auto weights | GPL (in Blender) | Deterministic fallback, available today |

### 5.5 Correspondence and human priors

| Tool | Role | License | Note |
| --- | --- | --- | --- |
| **OpenCV DIS / Farnebäck optical flow** | Dense ref → render warp | Apache-2.0 (OpenCV) | **Already installed.** Immediate registration upgrade |
| **RoMa** | Dense matcher + certainty | MIT | Best permissive learned matcher |
| LoFTR (kornia) | Semi-dense matching | Apache-2.0 | No builds |
| DINOv2 | Semantic features | Apache-2.0 | Similarity metric; feature matching |
| VGGT-1B-Commercial | Camera / depth from refs | Gated, commercial OK [V-2nd] | Detect real ref viewpoints / perspective |
| DUSt3R / MASt3R, original VGGT | — | **NC** | Exclude |
| **SAM 3D Body + MHR** | Body + hands parametric fit from image | SAM License weights; **MHR Apache-2.0** [V-2nd] | Commercial-friendly alternative to SMPL |
| SMPL / SMPL-X / MANO, HaMeR, WiLoR, DECA / EMOCA | Body / hand / face priors | **Non-commercial** | Exclude from shipped product |
| MediaPipe Hands / Face Landmarker | 2D hand / face keypoints | Apache-2.0 [E — verify model cards] | Cheap landmark source for template fitting |

---

## 6. Hardware Feasibility (RTX 4070 Ti SUPER 16 GB / 32 GB RAM)

Rule: **one large model resident at a time**, enforced by the existing `GpuResourceManager`, with each model in its own worker process.

| Stage | Model | Peak VRAM [E unless V] | Peak RAM [E] | Fits? | Time per asset [E] |
| --- | --- | --- | --- | --- | --- |
| Geometry draft | 2mv turbo | ~6 GB | 8 GB | Yes | 5–15 s |
| Geometry final (body) | 2mv @380 | 5.8 GB [V local] | 10 GB | Yes | ~105 s [V local] |
| Regional parts @512 | 2mv | ~6–7 GB | 12 GB | Yes | 1–2 min per part |
| Alt geometry | TRELLIS.2 1024-cascade | 14–16 GB with offload | 20–28 GB | Tight | 1–3 min |
| Ref segmentation | SAM 2.1 / SAM 3 | 2–8 GB | 4 GB | Yes | <5 s per image |
| Per-view delight / PBR | Marigold-IID ×2 + StableDelight | 4–6 GB each, sequential | 6 GB | Yes | 10–30 s per view |
| Generative texture | Hunyuan-Paint 2.0 | 10–14 GB | 16 GB | Yes | 1–3 min |
| Generative texture | Hunyuan-2.1 PBR + mmgp | 12–16 GB | 20–24 GB | Tight | 2–5 min |
| Generative texture | MV-Adapter SDXL + offload | 9–12 GB | 16 GB | Yes | 1–2 min |
| Inpaint / upscale | LaMa, Real-ESRGAN | 1–2 GB | 4 GB | Yes | Seconds |
| Bake / UV / retopo | Blender Cycles CUDA, QuadriFlow | 2.7 GB [V local] | 6 GB | Yes | 1–3 min |
| Rigging | UniRig | 8–12 GB | 12 GB | Yes | <1 min |

**Practical notes**
- **Typical end-to-end time:** about 8–15 min per hero asset, including model swaps [E].
- **Storage:** about 40–60 GB of new weights for Strategy B. You have ~1.85 TB free on H:.
- **32 GB RAM** is enough for sequential runs. It is tight only for TRELLIS.2 / Hunyuan-2.1 with heavy offload. Don't run the Qwen3-VL Q8 server concurrently.
- **Toolchain:** custom CUDA extensions need the CUDA Toolkit (nvcc, currently not on PATH). VS 2022 MSVC 14.44 is already present. Most research repos pin Python 3.10/3.11 and torch 2.4–2.6, so expect one venv per model family (`.venv-tex`, `.venv-trellis`, …). The AGENTS.md "Python 3.13" rule should be relaxed to "3.13 for desktop; per-worker pinned Python as required" (decision D4).

---

## 7. Licensing and Commercial-Use Considerations

1. **Already a dependency:** Hunyuan3D-2mv (Tencent Hunyuan 3D 2.0 Community License).
   - **Not licensed in the EU, UK or South Korea**, including use of *outputs* there.
   - More than 1M monthly active users requires a separate Tencent license.
   - Outputs may not be used to improve non-Hunyuan AI models.
   - Tencent claims no rights in outputs [V].
   - This applies **today**, so the app needs a territory notice no matter which path is chosen.
2. **Same family:** Hunyuan3D-Paint 2.0, Paint 2.1, delight, Omni, Part. Adopting them doesn't change the risk profile; it deepens the dependency.
3. **nvdiffrast is non-commercial (NVIDIA 1-Way Commercial):**
   - It's a hard dependency of TRELLIS / TRELLIS.2, upstream MV-Adapter texturing and many research repos.
   - **Forge3D should never ship nvdiffrast.** Use its own rasterizer (Blender, `uv_raster.py`, GL 3.3) or Tencent's `custom_rasterizer`.
4. **Permissive stack (commercial-safe, subject to re-reading each LICENSE):**
   - Geometry: TripoSG (MIT), Step1X-3D (Apache), TRELLIS.2 weights (MIT, but see nvdiffrast and DINOv3).
   - Texturing: MV-Adapter (Apache) + SDXL (OpenRAIL++), Marigold (OpenRAIL++), StableDelight (Apache), LaMa (Apache), Real-ESRGAN (BSD).
   - Segmentation and matching: SAM 2.1 (Apache), RoMa (MIT).
   - Mesh and rigging: meshoptimizer (MIT), UniRig (MIT), Puppeteer (Apache).
5. **Custom but commercial-permitting:**
   - SAM License (SAM 3, SAM 3D Body): gated, prohibited-use list.
   - DINOv3 License.
   - VGGT-1B-Commercial.
   - Stability Community License: free under $1M annual revenue.
6. **Exclude from the shipped product:**
   - SMPL / SMPL-X / MANO and HaMeR / WiLoR.
   - DECA / EMOCA, DUSt3R / MASt3R, original VGGT.
   - PartField / PartPacker, MeshAnything.
   - FLUX.1-dev Fill / Kontext, SUPIR, RGB↔X, LBM, Sapiens, Zero123++ weights, RMBG-1.4.
   - AGPL Era3D / Wonder3D.
7. **GPL tools** (Blender, QuadWild, StableGen add-on): run as separate processes; never link. This is already Forge3D's Blender pattern.
8. **Template assets:** any base head, body or hand meshes must be CC0 or owned. MakeHuman / MPFB2 base assets are reported to be CC0 [E — verify before use]. Alternatively, author an in-house template set once.

---

## 8. Recommended Generation Architecture

Replace "one generator call → fix it later" with a **layered asset graph**. Each node is a cached, content-addressed stage that can be re-run on its own.

```mermaid
flowchart TD
    R["User references (1..N images)"] --> RA["Reference analysis: SAM masks, VLM part/material labels, camera estimate, view-consistency check"]
    RA --> MV{"Consistent multi-view?"}
    MV -- "no / single image" --> SYN["Consistent view synthesis from master front (MV-Adapter i2mv or Hunyuan mv)"]
    MV -- yes --> G
    SYN --> G["Base geometry: Hunyuan3D-2mv (draft turbo, final 380-512)"]
    RA --> PLAN["Part plan: keep-fused / regional / template / procedural / rigid-socket"]
    PLAN --> REG["Regional generation @512 (head, horns, weapons)"]
    PLAN --> TPL["Template parts (hands, eyeballs, teeth, lids, base topology)"]
    PLAN --> PROC["Procedural hard-surface (bands, rivets, planks, panels via Geometry Nodes)"]
    G --> ASM["Assembly: sockets + seam integration (existing 4.5B)"]
    REG --> ASM
    TPL --> ASM
    PROC --> ASM
    ASM --> TOPO["Retopo / template wrap + seam UVs + texel density"]
    TOPO --> BAKE["High-to-low bake (existing)"]
    BAKE --> TEX["Texturing (Sec. 10)"]
    TEX --> QA["Golden harness: novel-view perceptual metrics + contact sheet"]
    QA --> EXP["LODs + Godot GLB (existing export)"]
```

**Rules**
- Geometry from the generator is the **shape authority for silhouette and volume**. Templates are the authority for **anatomy and topology**. Procedural parts are the authority for **hard-surface regularity**.
- Spend generation budget where a human looks: head and face, hands, focal props. Accept fused geometry for belts, scales and folds; texture and normal maps carry those.
- Always keep at least 2 seeds per regional part and pick with the harness (cheap at 512³, ~1–2 min each).
- **Draft-then-final:** a turbo draft (seconds) for layout and part planning, then final resolution only for approved parts.

---

## 9. Intelligent Component Decomposition Architecture

### 9.1 Decision table: how to produce each part

| Part type | Examples | Best method | Why |
| --- | --- | --- | --- |
| Large organic mass | torso, legs, tail, cloak | **Keep fused** from base generation | Generator is good at volume; seams add risk |
| Detail-critical organic | head / face, horns, creature snout | **Regional generation @512** with dedicated or cropped refs (existing 4.5A) | Proven big win (Drake head) |
| Anatomically constrained | **hands / fingers, eyeballs, eyelids, teeth, tongue, ears (optional)** | **Template + fit** | No open generator produces these reliably; templates give topology, UVs and rig-readiness |
| Hard-surface regular | chest bands, rivets, planks, panels, wheels, windows | **Procedural** (Geometry Nodes, primitive fitting) | Exactness, low polycount, crisp edges |
| Rigid equipment | weapons, shields, pauldrons, locks, helmets | **Regional generation + rigid socket** (existing Mode 1); later a library | Swappable; independent texture set |
| Repeated small items | buttons, buckles, studs, scales | **Texture / normal only**, or instancing | Not worth geometry |
| Thin sheets | capes, leaves, banners, hair cards | Template cards / shell extrusion; TRELLIS.2 optional | Watertight generators thicken or fuse sheets |

**Budget: 5–12 components per asset, not hundreds.** Scout example: body (fused), head (regional), 2 hands (template), 2 eyeballs (template), satchel (keep fused). That makes 7.

### 9.2 Automatic part proposal

1. **VLM naming** (Qwen3-VL, already installed): "List the visible parts and their materials" → structured JSON with a fixed category vocabulary. This is advisory only.
2. **Grounding:** SAM 3 text prompts (or Grounding-DINO + SAM 2.1) turn each name into masks on every reference. Cross-check masks across views with the projected silhouettes.
3. **3D lifting:** project the masks onto the base mesh using the existing depth-aware region projection (Phase 3C). Vote across views to get per-face part labels.
4. **Method assignment:** apply the table in §9.1 using the category, size and thin-ness (existing thickness analysis).
5. **User confirmation:** show the plan in the Components panel (existing UI). In the default mode the user accepts or edits it; automation is opt-in.

### 9.3 Fused fingers: explicit solution

The cause is that a finger is about 1–2 voxels wide at whole-body 256–380³, and the latent vecset prior smooths them together. Re-running at 512³ on a hand crop helps somewhat [E] but won't guarantee five separable, riggable fingers.

**Template hand pipeline**
1. A parametric hand template set: human 5-finger; creature 3- or 4-digit with claws; gloved; mitten. Each has quad topology, UVs, finger joints marked as `rig_bone_hint` sockets, and a known wrist boundary loop.
2. Get 2D hand keypoints from the references (MediaPipe Hands, Apache [E verify]). For creatures, fall back to user-placed or VLM-assisted digit count plus manual adjustment.
3. Fit the template: wrist socket from the generated arm, finger lengths and spread from keypoints, then a shrink-to-silhouette fit against the generated hand volume.
4. Cut the generated hand at the wrist. Merge with the existing Mode 2 seam integration. Because the template boundary loop is known, conditioning is trivial.
5. Texture through the same pipeline. Skin tone comes from the projected forearm and hand region, and fingernails from the template mask.

**Faces and eyes**
- **Humans:** a licensed base head (CC0 / in-house) wrapped onto the generated head, so you get clean topology, eye sockets, lids and mouth loops. Fit it with face landmarks (MediaPipe Face Landmarker). Then add a shrinkwrap with a feature-weighted falloff so the silhouette follows the generated head.
- **Separate eyeball meshes** (sphere + cornea) go into the sockets, with the iris colour sampled from the front reference. This alone fixes the "slit eyes" problem on both Scout and Drake.
- **Creatures:** keep the regional generated head (it's good), detect eye positions from the reference (SAM mask "eye") and boolean in a socket plus an eyeball template. Teeth come from a template strip when the mouth is open.
- **Optional, later:** SAM 3D Body + MHR (commercial-friendly) as a full-body proportion and pose prior for humanoids. It also produces a hand pose to drive template articulation.

---

## 10. Recommended Texturing Architecture

**Principle: projection is the source of truth where a reference sees the surface well; generation fills the rest; materials are inferred semantically and learned, never from hand-written colour boxes.**

```mermaid
flowchart LR
    A["References"] --> B["Per-view delight: Marigold-IID-Lighting + StableDelight (fallback: heuristic)"]
    B --> C["Camera estimate + dense non-rigid warp to render (DIS flow now, RoMa later)"]
    C --> D["Projection with confidence (angle, depth, edge distance, flow certainty)"]
    D --> E{"confidence high?"}
    E -- yes --> F["Photo albedo"]
    E -- no --> G["Generative completion: Hunyuan-Paint 2.0 or MV-Adapter SDXL, conditioned on Forge3D normal/position renders"]
    G --> H["Colour-match to photo texels in overlap (Poisson / histogram)"]
    F --> I["Merge + LaMa seam fill + gutter dilation"]
    H --> I
    I --> J["Materials: SAM/VLM semantic zones + Marigold-IID-Appearance roughness/metal + preset library"]
    J --> K["ORM pack: AO only where albedo is unlit-generated; stylized flag"]
```

**Key changes relative to 5A.2.1**
1. **Master view.** Treat the front (or user-chosen) reference as authoritative. Weight other views by measured consistency with the master, not equally.
2. **Non-rigid registration.** Run flow on edge, normal and luminance images between the rendered proxy and the reference, constrained inside the silhouette. Reject texels where flow certainty is low. This needs no download (OpenCV DIS). RoMa can come later.
3. **Lighting policy:**
   - Delight before projection.
   - In ORM, set **AO = 1.0 for photo-sourced texels**, or blend to a weak value, because the photo already contains occlusion.
   - Keep the baked tangent normal for detail.
   - Expose AO strength in the Godot material (`ao_light_affect`) for tuning.
4. **Stylized vs realistic mode.** If the reference is stylized (VLM classification plus a low-texture-entropy heuristic):
   - Force non-metal for painted surfaces.
   - Raise roughness.
   - Optionally export an unlit or "toon-friendly" variant.
   - This fixes the black-chrome chest bands.
5. **Generative completion conditioned on Forge3D's own renders.** Forge3D's renderer (Blender or `uv_raster`) supplies normal / position maps, and Forge3D's projector bakes the result. This avoids nvdiffrast and cvcuda and keeps the licensing clean.
6. **Texel allocation.** A separate 2K texture set for head + hands on characters (two materials in Godot is fine). Body at 2K, hero at 4K.
7. **Acceptance from novel views.** 3/4 left and right, 30° above, 20° below, back 3/4, plus macro face / hands. The source cameras are excluded from the scoring.

---

## 11. Game-Ready Optimization Strategy

| Step | Method | Notes |
| --- | --- | --- |
| Base topology (humanoids) | **Template wrap**: base body / head topology fitted to the generated mesh | Gives animation edge loops, UVs and rig-readiness at once. Highest leverage for characters |
| Base topology (creatures, props) | **QuadriFlow** (Blender Remesh, bpy-only) with feature-weighted density, then manual or auto seams | Better UVs than decimate + xatlas; quads for deformation |
| Hard-surface | Procedural rebuild or decimate with sharp-edge preservation | Chest-type assets: 2–4k tris |
| UVs | Seam-guided unwrap (Blender) or xatlas with tuned chart options on clean topology; per-part texel density | Target ≥70 % packing; face / hands 2–4× density |
| Budgets (Godot, PC) | Hero character 30–60k tris; creature 40–80k; NPC 10–20k; prop 1–8k | LOD0 |
| LODs | Godot 4 **auto-generates LODs on import** (meshoptimizer). Add explicit LOD export (meshoptimizer, MIT) only when needed | Avoids building an LOD system now |
| Textures | 2K default, 4K hero; PNG source and Godot VRAM compression (BPTC / ASTC) on import | Keep 4K masters, export 2K |
| Rigging | Phase 1: **Rigify** meta-rig fitted from template joints (deterministic, available). Phase 2: **UniRig** (MIT) for non-humanoids | Verify with a deformation stress test (pose set, check self-intersection and candy-wrapping) |
| Export | glTF 2.0 with ORM, skeleton, sockets as empties (existing) | Add a Godot import preset (`.import` defaults) |

---

## 12. Revised Milestone Roadmap and Development Process

### 12.1 Three strategies

#### Strategy A — Maximum quality with installed technology only (no downloads)

**What it involves**
- Lighting / AO policy fix.
- Master-view projection with DIS-flow non-rigid registration.
- Stylized / matte material mode.
- QuadriFlow retopo with head / hands texel boost.
- Regional generation at 512 for hands and head with 2–4 seeds.
- Separate eyeball meshes (procedural spheres, no models).
- Procedural chest rebuild via Geometry Nodes.
- Novel-view harness.

**Assessment**

| | |
| --- | --- |
| Expected quality | Clear improvement over 5A.2.1: no raccoon eyes, fewer patches, real eyes, matte chest bands. Still limited by inconsistent side views, unseen-region smears and imperfect fingers. **"Good indie mid-distance"**, not "impressive close-up" |
| Effort | 2–3 weeks |
| Cost | $0 |
| Risk | Low |
| Limitation | Fingers remain unreliable without templates. Learned delight / PBR is absent |

#### Strategy B — Recommended local-first architecture (approved downloads, moderate installs)

**What it adds to A**
- Hunyuan3D-Paint 2.0 multiview (code already installed; +8.6 GB + 4.0 GB delight; build `custom_rasterizer` with CUDA Toolkit 12.6). *Or*, if Tencent licensing is to be minimised, the MV-Adapter SDXL diffusion stage (Apache) with Forge3D's projector.
- Marigold-IID-Lighting / Appearance and StableDelight.
- SAM 2.1 (and optionally SAM 3).
- LaMa and Real-ESRGAN.
- Template hands / eyes / heads (in-house or CC0).
- meshoptimizer.
- UniRig later.
- Each model in its own worker venv under `GpuResourceManager`.

**Assessment**

| | |
| --- | --- |
| Expected quality | Fully textured, coherent, unlit-albedo PBR assets that read as the reference from all angles. Correct eyes and hands on characters; crisp hard-surface props. **This is the realistic "genuinely impressive" target on 16 GB** [E] |
| Performance | ~8–15 min per hero asset end-to-end [E] |
| Download | ~25–40 GB |
| Effort | 6–9 weeks to a polished hero plus 2 generalization assets |
| Risk | Medium: Windows builds, model-swap orchestration, Tencent license if Paint is chosen |

#### Strategy C — Maximum achievable quality on this hardware (complex installs)

**What it adds to B**
- **TRELLIS.2-4B** at 1024-cascade (own Py3.11 venv or WSL2; community Windows wrappers) as an alternative geometry and PBR path for hard-surface, open-surface and vegetation assets.
- **Hunyuan3D-2.1 PBR Paint** with `mmgp` offload (Py3.10 venv, SD2.1 config workaround).
- **SAM 3D Body + MHR** for humanoid priors.
- Hunyuan3D-Part (P3-SAM) for 3D part segmentation.
- VGGT-Commercial / RoMa for camera and correspondence.
- Multi-seed / multi-backend candidate selection by harness score (overnight mode).

**Assessment**

| | |
| --- | --- |
| Expected quality | Highest local ceiling. Better thin and open structures, best open PBR. Marginal over B for characters (templates dominate there); significant for props, vegetation and architecture [E] |
| Download | ~60–90 GB |
| Effort | 10–14 weeks |
| Risk | **High**: no official Windows support, 24 GB-class models squeezed into 16 GB, nvdiffrast NC in the TRELLIS.2 path (requires replacing its rasterization or limiting it to non-commercial evaluation), DINOv3 gated |

**Independent recommendation: Strategy B, started with A's no-download quick wins**, using the Drake bake-off (§13) as the gate. Adopt C components individually only when the harness shows a measurable win on a specific asset class.

### 12.2 Revised milestones (replacing the pending 5A.3 / 5A.4 / 4.5C / 5B / 6 / 7 order)

| # | Milestone | Content | Exit criterion (measured on novel views) | Timebox |
| --- | --- | --- | --- | --- |
| **R0** | Decisions + freeze | Approve §14. Freeze Phase 4 refinement and 3E VLM extensions. Retire per-milestone proof scripts going forward | Decisions recorded | 1 day |
| **R1** | Golden harness + quick wins (A-subset) | One `forge3d-eval` harness (§12.3). Lighting / AO policy, master-view + DIS flow, stylized mode, eyeball spheres | Scout and Drake no raccoon eyes; harness baseline numbers published | 1 week |
| **R2** | **Drake texture bake-off (PoC)** | §13 | User blind-picks a winner; go / no-go on generative completion | 1 week |
| **R3** | Hero asset: Drake end-to-end | Winner texturer + learned delight / PBR + template eyes + creature template hands + QuadriFlow retopo + UV density + Godot preset, one-click in UI | User rates "impressive" at gameplay *and* close-up in Godot | 2–3 weeks |
| **R4** | Humanoid: Scout with templates | Template hands, base-head wrap, eyes; Rigify rig + pose stress test | Face reads as reference in 3/4; 5 separable fingers; deforms cleanly | 2 weeks |
| **R5** | Generalization | 3 **new, unseen** assets (hard-surface vehicle or architecture prop, vegetation, weapon set) with **zero per-asset code** | All three reach the R3 bar with only UI-level edits | 2 weeks |
| **R6** | Decomposition automation | SAM + VLM part proposals, procedural hard-surface library, component library (old 4.5C) | ≥80 % of proposed parts accepted without edit on R5 assets | 2 weeks |
| **R7** | Texture Studio UI (old 5A.3) | PBR viewport, zone editing, re-generate region | Artist can fix a region in under 2 minutes | 2 weeks |
| R8+ | Rigging (UniRig), C-strategy backends, packaging | — | — | — |

### 12.3 Development efficiency

**One harness, not one script per milestone.**
- `scripts/forge3d_eval.py --assets drake,scout,chest[,holdout…] --stages <changed>` renders a **fixed contact sheet**: 8 cameras, 6 of them novel, plus macro face / hands / eyes, in Blender *and* Godot.
- It computes:
  - Masked SSIM and DINOv2 cosine against the reference at source views.
  - Cross-view consistency at novel views.
  - Texel density per part.
  - Tri counts.
  - Import errors.
- Output is a small PNG grid plus a JSON diff against the last accepted run. Drop the 20 MB embedded HTML.

**Visual regression early.** Store accepted contact sheets as goldens. Flag a perceptual drop beyond a threshold before a human looks.

**Content-addressed stage cache for every stage.** Key = (input SHA, stage version, params). This already exists for 5A.1 bakes. Extend it to projection, delight, generation, retopo and UV so a change only re-runs downstream stages.

**Warm workers.**
- Keep the generation worker alive between parts.
- Batch all regional parts per model load (avoids the 22–52 s reload).
- Batch all views per delight model load.

**Reuse artifacts.**
- Never regenerate geometry to test texturing. Pin geometry SHAs per experiment.
- Keep seed libraries for regional parts.

**Test tiers.**
- Keep the 175-test suite and SHA protection. Run Tier 1 on every change.
- Run the full suite only at milestone close.
- Delete obsolete per-phase fixtures once their behaviour is covered by the harness.

**Stopping criteria.**
- Each milestone has (a) a fixed timebox, (b) a novel-view visual target stated as a use-case distance, and (c) a "two strikes" rule.
- Two consecutive iterations without visible harness improvement → stop tuning and escalate to a technology or approach change.
- No more "passed with limitations" for visibly failing results.

**Hold-out discipline.** Add 3 assets never used for tuning, and report their results separately (the Phase 3 practice, reinstated for texturing).

**Effort allocation.** Proof and documentation should be at most ~20 % of milestone time. Product quality work should be at least 60 %.

---

## 13. Recommended Immediate Proof-of-Concept: "Drake Texture Bake-Off"

**Goal:** in about 1 week, measure what learned delighting and generative completion buy over the current deterministic pipeline, on fixed geometry.

**Fixed inputs**
- Existing `Drake_C2_Master` 70k proxy, its UVs and bakes (no geometry regeneration).
- The 4 global + 4 head references.

**Variants**

| ID | Variant | New downloads |
| --- | --- | --- |
| V0 | Current 5A.2.1 output | none |
| V1 | V0 + AO policy fix + master-front weighting + DIS-flow registration + stylized / matte flag + eyeball spheres | none |
| V2 | V1 + Marigold-IID-Lighting delight per view + Marigold-IID-Appearance roughness / metal | ~3 GB |
| V3 | Full generative: Hunyuan3D-Paint 2.0 multiview (front / left / back), Forge3D bake | 8.6 + 4.0 GB, CUDA Toolkit for `custom_rasterizer` |
| V4 | **Hybrid:** V2 photo texels where confidence is high + V3 (or MV-Adapter SDXL) for low-confidence texels, colour-matched, LaMa seams | as V2 + V3 |

**Evaluation**
- Harness contact sheet: 8 cameras (6 novel), close-ups of eyes, hands, neck and horns, Blender + Godot.
- Metrics: DINOv2 similarity, masked SSIM at source views, seam / patch count.
- **Blind user ranking** of V0–V4.
- Recorded wall-time and peak VRAM / RAM per variant.

**Decision rule**
- If V4 or V3 beats V1 clearly in the blind ranking → adopt Strategy B texturing.
- If not → stay on A-texturing and focus effort on geometry and templates.

**Optional parallel PoC (0.5 day, no downloads):** Scout right hand regenerated from a hand crop at 512³ with 3 seeds, compared with a quick template-hand mock-up. This settles the template-vs-regional question for fingers.

---

## 14. Decisions Requiring Your Approval

| # | Decision | Options | My recommendation |
| --- | --- | --- | --- |
| D1 | Overall strategy | A / B / C | **B**, starting with A quick wins (R1) |
| D2 | Tencent Hunyuan license exposure (already present via 2mv): no EU / UK / KR use, 1M MAU clause | (a) Accept and deepen (Paint 2.0 / 2.1); (b) Accept 2mv only, keep texturing permissive (MV-Adapter / Marigold); (c) Plan migration off Hunyuan entirely (TripoSG / TRELLIS.2) | Depends on your target market. If EU/UK sales matter: **(b) now, evaluate (c)**. Otherwise **(a)** for speed |
| D3 | Authorise R2 bake-off downloads (~16 GB) and **CUDA Toolkit 12.6** install (for `custom_rasterizer`) | yes / no / V0–V2 only | **Yes** |
| D4 | Relax "Python 3.13 everywhere" to "3.13 desktop; per-worker pinned Python (3.10/3.11) allowed in isolated venvs" | yes / no | **Yes**; most candidate models require it |
| D5 | Freeze Phase 4 refinement engine and Phase 3E VLM inspection extensions (maintain, don't extend) | yes / no | **Yes** |
| D6 | Replace per-milestone proof reports with one golden harness + PNG contact sheets; novel-view acceptance; "two-strikes" stopping rule | yes / no | **Yes** |
| D7 | Adopt template-based hands / eyes / heads (in-house or verified CC0 base meshes) for characters | yes / no | **Yes** |
| D8 | Treat references as "front = master" and allow synthesising consistent side and back views when user views are inconsistent | yes / no | **Yes** |
| D9 | Shelve 5A.3 Texture Studio UI until after R3 | yes / no | **Yes**; UI on top of the current texturer would polish the wrong algorithm |
| D10 | Strategy C components (TRELLIS.2, Hunyuan-2.1 PBR, SAM 3D Body) | evaluate later per asset class / now | **Later**, gated by harness results after R5 |
| D11 | Add 3 hold-out assets (vehicle / architecture prop, vegetation, weapon set) with your references | yes / no | **Yes**; you would need to provide or approve the references |

---

*This audit made no production code changes, downloaded no models, installed no dependencies, and modified no assets or existing planning documents.*
