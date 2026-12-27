# Forge3D Phase 5 Architecture — High-to-Low Baking, UV Generation, Reference-Based Texturing, PBR Materials & Initial Game-Ready Asset Preparation

> **Post-Audit Reconciliation Notice (2026-12-27 — R0)**: Pending milestones originally listed below have been re-sequenced per the approved revised roadmap in [`ROADMAP.md`](ROADMAP.md) and [`FORGE3D_TECHNICAL_AUDIT.md`](FORGE3D_TECHNICAL_AUDIT.md):
> - **5A.1–5A.2.1** → Completed & preserved as historical baseline (`c115733`, `9e386e1`, `61df7b8`).
> - **5A.3** (Interactive Texture Studio UI) → **Deferred to R7** (Decision D9).
> - **5A.4** (AI Delighting / MV-Adapter) → **R2 Comparison Plan** ([`R2_AI_TEXTURING_PREP.md`](R2_AI_TEXTURING_PREP.md), installs pending approval).
> - **4.5C** (Component Libraries / Decomposition) → **R6**.
> - **5B–9** → **R3–R8+**.
> - **D12 (Local Runtime Autonomy)** → Forge3D must own runtime generation, inspection, diagnosis, correction, regeneration, batch queueing, and export fully locally/offline with zero Antigravity, cloud API, or token dependency; future R5/R8+ end-to-end validation must process unseen assets through the actual Forge3D app with zero external-agent or developer intervention. Frozen Phase 3E VLM inspection remains preserved until reevaluated.
>
> **Status**: **Milestones 5A.1–5A.2.1 Complete & Verified — R1 Completed — R2 Prep Only (Installs Pending User Approval)**  
> **Baseline Commit**: `80a5831` (plan `de9701d`; Milestone 5A.1 `c115733`; Milestone 5A.2 verified 2026-12-27)  
> **Date**: 2026-12-27  
> **Target Hardware**: Windows 11 Home 10.0.26300 · NVIDIA RTX 4070 Ti SUPER (16,376 MiB VRAM, CC 8.9, Driver 595.79, CUDA Driver 13.2) · AMD Ryzen 9 7900X (12c/24t) · 32 GB DDR5 RAM (`31.1 GB` usable) · Blender 5.2.3 LTS (Cycles **OPTIX & CUDA** verified)  
> **Scope Guard**: Planning and feasibility review **only**. Zero production code modified, zero packages or software installed, zero model weights downloaded, zero original assets modified, zero pushes to remote.

---

## Executive Summary

Phase 5A transforms Forge3D's untextured, multi-million-triangle assembled masters into **optimized, UV-unwrapped, normal-baked, reference-faithful, PBR-textured assets** ready for interactive studio inspection and Godot 4.x import — **without** cloud APIs, paid subscriptions, fragile Windows CUDA extensions, or destroying the modular Phase 4.5 component architecture.

**Recommended Strategy (Deterministic-First + Optional Approval-Gated AI):**

1. **Primary Phase 5A Engine (Zero Extra Model Downloads)**:
   - **Pre-5A Archival**: Promote the three verified assembled masters out of temporary conversation scratch folders into permanent `H:\Forge3D\Projects\` storage with SHA-256 manifests and restore `%APPDATA%\Forge3D\settings.json` `default_projects_dir`.
   - **Proxy Optimization**: Immutable high-poly bake masters (`2.37M`, `669k`, `621k` tris) → curvature- and feature-aware decimated baking proxies (`~70k` Drake, `~45k–50k` Scout, `~10k–14k` split Treasure Chest).
   - **UV Generation**: Primary **MIT `xatlas`** (`cp313` `win_amd64` wheel, `<20 MB`) with zero-dependency **Blender 5.2 `smart_project` + `pack_islands`** fallback. Never unwrap multi-million-triangle masters.
   - **High-to-Low Baking**: **Blender 5.2 Cycles GPU (`OPTIX`/`CUDA`)** with CPU fallback baking OpenGL `Y+` tangent-space Normals, Ambient Occlusion, Curvature/Cavity, optional Height, Material ID masks, and cached UV-space World Position/Normal buffers at `1K / 2K / 4K`.
   - **Reference-Based Texturing & Delighting**: Multi-view depth-buffered, angle-weighted projection using dedicated component reference precedence (`Drake Head`, `Scout Head` override full-body refs), Lab exposure normalization, reference disagreement detection, and Tier-A deterministic delighting (AO-coupled shadow lift + specular clamp).
   - **Unseen Surface Fill & Universal PBR**: Layered, provenance-tracked fill stack (symmetry-aware safe mirroring, zone-constrained OpenCV inpainting, procedural PBR interiors such as Treasure Chest wood) + 13 universal material category presets and non-destructive per-zone PBR overrides (`Base Color`, `Normal`, `Roughness`, `Metallic`, `AO`, `ORM`, `Emission`, `Alpha`, optional `Height`).
   - **Texture Studio & Godot 4.x Export**: OpenGL 3.3 Core `sampler2D` Cook-Torrance GGX PBR viewport, channel/coverage/provenance inspection, material-zone editing, Live Blender `Forge3D_Textured` sync, and packed-ORM GLB export validated both structurally and via the **existing** portable **Godot 4.7.2** executable already located on Desktop.
2. **Optional Approval-Gated AI Enhancers (Milestone 5A.4 Only)**:
   - **`StableDelight`** (`Stable-X/yoso-delight-v0-4-base`, Apache 2.0, `~3.3 GB`) for stronger baked-lighting/specular removal on illustrated references.
   - **Pure-Diffusers `MV-Adapter`** (`mvadapter_ig2mv_sdxl.safetensors`, Apache 2.0 + SDXL 1.0 Open RAIL++-M, `~10.8 GB` total) **without `nvdiffrast` or `CV-CUDA`** to synthesize unseen undersides/back-side views driven by Blender 5.2 world-space normal/position maps and projected with Forge3D's own deterministic projector.
3. **Long-Term Universal Scope**: Every schema, preset, proxy rule, UV contract, bake setting, material zone, and export helper serves **humans/characters, creatures, armor/equipment, weapons, props, buildings/modular architecture, furniture, vehicles, trees/vegetation, and custom objects** uniformly — zero character-hardcoded assumptions in core systems.

---

## 0. Preserved Masters, Reference Inventory & Storage Readiness Audit

All checks below were executed strictly **read-only** against existing files on disk (`has_uv=False` verified on all three assembled masters).

### 0.1 Verified Assembled High-Resolution Masters

| Asset | Source Milestone | Verified Path | Size / SHA-256 Prefix | Geometry & Nodes | Bounds `[W, H, D]` (glTF Y-up) | Companion Preserved Files |
| --- | --- | --- | --- | --- | --- | --- |
| **Drake Creature C2** *(Primary Showcase)* | 4.5B.2 (`80a5831`) | `C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45b2_proof\scratch_projects\Drake_C2_45B2\Drake_C2_45B2\assemblies\asm_4c9feac5cf8d_assembled_master.glb` | `42,740,748 B` (`40.76 MiB`) · `75a5146186a0c72c…` | **`1,187,232v / 2,374,432t`** · 1 merged node (`geometry_0_TrimmedBase.001`) · `has_uv=False` | `[1.5878, 2.1497, 1.7881]` | `asm_4c9feac5cf8d.json`, `drake_body_trimmed.glb` (`23.86 MB`), raw C2 head `20261226_204957_Drake Head_c1_s108_r380_3e336c.glb` (`20.92 MB`, `581,033v`), `ccand_e9ae64be0001_prepared.glb` (`18.70 MB`) |
| **Scout Human + Head** | 4.5B.2 (`80a5831`) | `C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45b2_proof\scratch_projects\Scout_Human_45B2\Scout_Human_45B2\assemblies\asm_ee2733675f4e_assembled_master.glb` | `12,039,404 B` (`11.48 MiB`) · `8e0d2caeb1b4585a…` | **`334,401v / 668,818t`** · 1 merged node (`geometry_0_TrimmedBase.001`) · `has_uv=False` | `[0.9866, 2.0127, 0.4501]` | `asm_ee2733675f4e.json`, `scout_body_trimmed.glb` (`2.70 MB`), `ccand_08921e4fb653_prepared.glb` (`9.32 MB`) |
| **Treasure Chest Modular** *(Variant Lock + Lid)* | 4.5B (`85061a7`) | `C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45b_proof\work_meshes\chest\treasure_chest_modular.glb` | `10,478,228 B` · `655815c9f47d699d…` | **`312,817v / 620,740t`** · 3 rigid nodes: lower box (`144,117v/286,252t`), lid (`107,648v/213,294t`), variant lock (`61,052v/121,194t`) · `has_uv=False` | `[1.9879, 1.3102, 1.7297]` | `asm_616e05460af4.json` (`Socket_lock`, `Socket_lid_hinge`), `chest_lower_box.glb` (`ea53b22091cf0e95…`), `chest_orig_lock.glb` (`6,870v/13,280t`), `Front Lock_active.glb` (`61,052v/121,194t`), `chest_swap1_orig.glb` (`9,180,472 B`, `360bfbd1b8fbd88c…`, `258,635v/512,826t`) |

*Note*: The earlier Phase 4.5B.1 Drake C2 master (`43,672,908 B`, `9ee857f8e4a1e33…`, `1,213,124v/2,426,220t`) is also still present read-only for historical comparison.

### 0.2 Verified Original & Dedicated Reference Image Inventory

| Reference Set | Permanent Directory | Count / Format | Resolution | Visual Contents & Notable Lighting Observations |
| --- | --- | --- | --- | --- |
| **Drake Body** | `H:\Forge3D\Projects\Drake Creature Test\references\originals\` | 4 PNG (`RGBA`) | `724×724` | `Front` (`3b7596ef`), `Back` (`9818940a`), `Left` (`7925d5a9`), `Right` (`874ab363`). Dark blue-slate scales, cream-tan underbelly/throat, ivory horns/claws, orange eyes, copper/bronze pauldron (**strong painted specular highlight**), dark brown leather harness/belt (**cast shadows underneath**), gold buckles. |
| **Drake Head** *(Dedicated)* | `H:\Forge3D\References\Drake Head\` | 4 PNG (`RGBA`) | `627×627` | `Drake_Front`, `Drake_Back`, `Drake_Left`, `Drake_Right`. High detail scales, ridged cream horn plates, amber eyes, cheek spikes; brow/jaw crease shadows present. |
| **Scout Body** | `H:\Forge3D\Projects\Scout Human Test\references\originals\` | 4 PNG (`RGBA`) | `1024×1024` | `Front` (`cdd54bf2`), `Back` (`68fc787e`), `Left` (`0e363155`), `Right` (`4b5d5e37`). Fair-tan skin, dark brown hair/beard, teal-slate scarf, brown leather jerkin/straps/belt/pouch/boots, brass buckles, tan fabric sleeves, dark trousers, dark bracers. |
| **Scout Head** *(Dedicated)* | `H:\Forge3D\Projects\Scout Head Test\references\originals\` | 4 PNG (`RGBA`) | `670×670` | `Front` (`069c468c`), `Back` (`a4b4b137`), `Left` (`deb84fe5`), `Right` (`8cb33b34`). Dedicated facial & hair detail overriding low-res full-body head crop. |
| **Treasure Chest** | `H:\Forge3D\Projects\Treasure Chest Test\references\originals\` | 4 PNG (`RGBA`) | `1024×1024` | `Front` (`4779ce63`), `Back` (`440ca5fa`), `Left` (`beda7b9d`), `Right` (`f64fdc0c`). Warm wood planks, dark slate-blue metal bands, gold rivets/trim, diamond keyhole clasp, brass side ring handles, teal side latch. **Closed exterior only — zero interior references.** |

> [!WARNING]
> **Critical Storage & Settings Risk Discovered**: All three assembled masters currently reside **only** inside the temporary previous-conversation artifact folder (`C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\...`), NOT inside permanent `H:\Forge3D\Projects\`. In addition, `%APPDATA%\Forge3D\settings.json` currently has `default_projects_dir` pointing to `...\milestone45a_proof\scratch_projects`!  
> **Required Pre-5A Action (Milestone 5A.1 Step 0)**: Copy (never move/delete) the three assembled masters, assembly JSONs, component pieces, and SHA-256 manifests into permanent `H:\Forge3D\Projects\` master folders (e.g., `Drake_C2_Phase5_Master`, `Scout_Human_Phase5_Master`, `Treasure_Chest_Phase5_Master`), verify byte-for-byte SHA-256 parity, and restore `default_projects_dir` to `H:\Forge3D\Projects`. Leave all original Phase 2/4 projects untouched.

### 0.3 Remaining Geometry Notes *(Documented — Not Re-Opened)*

Both organic Mode 2 masters passed **all 13/13** automated geometry checks in Milestone 4.5B.2 (`0` SI, `0` inverted, `0` open, `0` NM, `0.0%` slivers, `0.000000` protected/outside displacement):

- **Scout Human + Head**: The previous `109v` protruding chin shelf is fully resolved. A **subtle visible neck seam** remains at close inspection.
- **Drake Creature C2**: A **noticeable geometric transition** (slight cliff/indentation) remains between the narrower replacement neck and wider torso.

Per project direction, **do not open another geometry correction milestone now**. Track both as future organic-transition refinement candidates and re-evaluate their perceptual severity **after** Phase 5A normal baking and PBR texturing are applied.

### 0.4 Existing Godot Installation Discovered *(No Install Required)*

Two portable Godot executables were located on disk (not on `PATH`):
- `C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe` — verified **`4.7.2.stable.official.ed1daf0bf`** *(recommended headless import validator)*
- `C:\Users\Dylan\Desktop\Godot_v4.6.2-stable_win64.exe` — verified **`4.6.2.stable.official.71f334935`**

Phase 5A will add an optional configurable `AppSettings.godot_executable` path (never installing Godot automatically) so export validation can distinguish structural glTF 2.0 checks from actual headless Godot 4.7.2 import verification.

---

## 1. Texturing Technology Evaluation & Critique of Previous Plan

### 1.1 Independent Critique of `PHASE4_5_ARCHITECTURE.md`

Re-examining the earlier Phase 5A texturing notes in [PHASE4_5_ARCHITECTURE.md](file:///d:/Forge3D/PHASE4_5_ARCHITECTURE.md) surfaced five important gaps and corrections:

1. **`MV-Adapter` Hidden Dependencies & Mixed Licensing**:
   - The previous plan described `MV-Adapter` as Apache 2.0 with *"no custom MSVC rasterizer"*.
   - **Verified Reality**: Only the adapter weights (`huanngzh/mv-adapter`, `mvadapter_ig2mv_sdxl.safetensors`, `3.6 GB`) are **Apache 2.0**. The mandatory **SDXL 1.0 base** (`stabilityai/stable-diffusion-xl-base-1.0`, `~6.9 GB`) plus recommended `madebyollin/sdxl-vae-fp16-fix` (`~0.33 GB`, total **`~10.8 GB` download**) uses **CreativeML Open RAIL++-M** (commercial allowed with use-based restrictions, no revenue cap). Furthermore, upstream `MV-Adapter`'s `texture_pipeline` depends on **`nvdiffrast`** (**NVIDIA Source Code License — non-commercial research only**, requires MSVC/CUDA compilation) plus Linux-focused `CV-CUDA`, `LaMa`, and `RealESRGAN`.
   - **Fix**: **Never install `nvdiffrast` or `CV-CUDA`.** If `MV-Adapter` is enabled optionally in Milestone 5A.4, run **only** its pure-PyTorch `diffusers` `ig2mv_sdxl` multi-view image generator conditioned on Blender 5.2 world-space normal/position renders, then project those views through Forge3D's own deterministic depth-buffered projector!
2. **`Hunyuan3D-Paint` (`2.0` vs `2.1`) Feasibility**:
   - Verified `Hunyuan3D-Paint-2.1` requires **`~21 GB` VRAM native** (`~29 GB` end-to-end) and compiles `custom_rasterizer` & `DifferentiableRenderer` CUDA extensions on Windows (fragile on Python 3.13 + PyTorch `2.14.1+cu126`, with `nvcc`/`cmake`/`ninja` not on `PATH`). Both `2.0` and `2.1` use the **Tencent Hunyuan Community License**, which **explicitly excludes the EU, UK, and South Korea** — covering model weights and generated outputs.
3. **Baked Lighting in Illustrated References Was Unaddressed**:
   - Direct inspection of `Drake_Front.png` and `Drake Head/Drake_Front.png` confirms strong painted specular glares on the copper pauldron and deep cast shadows beneath brow ridges and leather harness straps. Blind RGB projection turns those highlights/shadows into permanent albedo dirt. Phase 5A **must** include two-tier delighting before PBR material export.
4. **`Step1X-3D` & `TRELLIS.2` Are Out of Hardware Envelope**:
   - Verified `Step1X-3D` (Apache 2.0) requires **`27–32 GB VRAM` + `64 GB` RAM**; `TRELLIS.2` (MIT) targets **`24 GB+ VRAM`** and relies on fragile native Windows `spconv`/`nvdiffrast` extensions.
5. **Blender 5.2 Cycles GPU Baking Is Ready Out of the Box**:
   - Directly verified on this host: `CYCLES` `OPTIX` and `CUDA` are both active on the RTX 4070 Ti SUPER (`use_selected_to_active`, `use_cage`, `cage_extrusion`, `max_ray_distance`, `margin_type='ADJACENT_FACES'`, `NORMAL`, `AO`, `EMIT`, `ROUGHNESS`).

### 1.2 Comprehensive Technology Comparison Table

*(Legend: **(V)** = verified from official repo/card/local probe; **(E)** = engineering estimate.)*

| Approach | Visual Quality & Ref Fidelity | MV Consistency & Hidden Surfaces | Res | VRAM / RAM | Win11 / Py3.13 / Install | Download Size | Est. Time / Asset | Code / Weights / Output License | Commercial & Maint. | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Multi-View Ref Projection + Blender 5.2 Cycles Bake** *(Primary)* | High fidelity to exact user art; lighting removal limited by delighting tier **(E)** | Very high on visible views; **blind** to occluded cavities (needs §6 fill) **(V)** | `1K–4K` | `~1–4.5 GB` VRAM · `~6–10 GB` RAM **(E)** | Native Blender 5.2 + `.venv` OpenCV/NumPy; trivial **(V)** | **`0 GB`** **(V)** | `15–90s` bake + `3–10s` project **(E)** | Forge3D / N/A (user refs) / User-owned **(V)** | Full commercial; lowest maint. | **ADOPT PRIMARY (5A.1–5A.2)** |
| **Blender Procedural PBR Materials** | Clean wood, stone, metal, leather, interior fills; no painted character likeness **(V)** | Perfect 3D seamless consistency incl. hidden interiors **(V)** | `1K–4K` / procedural | `0.5–2 GB` VRAM · `~2–4 GB` RAM **(E)** | Native Blender 5.2; zero deps **(V)** | **`0 GB`** **(V)** | `2–15s` bake **(E)** | Blender GPL tool / N/A / User-owned **(V)** | Full commercial; zero maint. | **ADOPT (Interiors & Zones)** |
| **`MV-Adapter` (`ig2mv_sdxl`, pure-Diffusers, NO `nvdiffrast`)** | High style quality; medium-high ref match (some drift on tiny details) **(E)** | Strong geometry-guided 6-view synthesis for unseen backs/sides **(V)** | `768×768` per view **(V)** | `~13–14 GB` VRAM (SDXL fp16-fix VAE + slicing); `<10 GB` SD2.1 **(V)** · `~12–18 GB` RAM **(E)** | Pure PyTorch/Diffusers in `.venv-ai`; moderate (skip upstream `texture_pipeline`!) **(E)** | `~10.8 GB` (`3.6` adapter + `6.9` SDXL + `0.33` VAE) **(V)** | `30–90s` **(E)** | Code & adapter: **Apache 2.0**; SDXL base: **Open RAIL++-M**; outputs user-owned under RAIL++-M **(V)** | Commercial OK (no rev cap, use restrictions); medium maint. | **OPTIONAL 1st AI FILL (5A.4)** |
| **`StableDelight` (`yoso-delight-v0-4-base`)** | Strong specular/glare removal preserving crisp texture detail **(V)** | Per-image 2D delighting (pair w/ Lab norm for consistency) **(V)** | Native→tiled | `~8–12 GB` VRAM **(E)** · `~8–12 GB` RAM **(E)** | Pure Diffusers in `.venv-ai`; low–med **(E)** | **`~3.3 GB`** **(V)** | `2–8s` / 4 views **(E)** | **Apache 2.0** (code, weights, outputs) **(V)** | Full commercial; low maint. | **OPTIONAL DELIGHTER (5A.4)** |
| **`Marigold IID Lighting v1.1`** | Good intrinsic albedo + diffuse shading decomposition **(V)** | Per-image; slight color shift across views without normalization **(E)** | `~768px` base | `~8–12 GB` VRAM **(V)** | Pure Diffusers; low–med **(V)** | **`~2.0 GB`** **(V)** | `5–15s` / 4 views **(E)** | **Open RAIL++-M** (weights/outputs under RAIL++-M) **(V)** | Commercial OK (use restrictions); low maint. | **ALT DELIGHTER (5A.4)** |
| **`StableMaterials` (`gvecchio`)** | Excellent tileable 2D PBR sets (BaseColor/Rough/Metal/Height/Normal) **(V)** | 2D seamless tileable only (not 3D mesh-aware) **(V)** | `512–1024+` | `~8–12 GB` VRAM **(E)** | Pure Diffusers (`bfloat16`); low–med **(V)** | `~3–6 GB` **(E)** | `3–10s` (4-step LCM) **(E)** | **OpenRAIL-M** family (verify HF weight card before install) **(V)** | Commercial OK under OpenRAIL; med maint. | **CANDIDATE (Phase 5B)** |
| **`Hunyuan3D-Paint 2.0 / 2.1`** | Very high PBR synthesis (albedo/rough/metal) **(V)** | Good MV consistency; strong hidden fill **(V)** | `1K–2K` | **2.0**: `~16 GB` total; **2.1**: **`~21 GB` tex / `~29 GB` full** **(V)** | **Poor** on Win/Py3.13: needs MSVC CUDA `custom_rasterizer` + `DifferentiableRenderer` **(V)** | `~7.5+ GB` **(E)** | `60–240s` w/ offload **(E)** | **Tencent Hunyuan Community** *(EU/UK/KR excluded, incl. outputs)* **(V)** | Regional restriction; very high maint. | **DEFER (5B Optional)** |
| **`Step1X-3D`** | High geometry+SDXL UV texture quality **(V)** | Good UV-aligned synthesis **(V)** | `1K–2K` | **`27–32 GB` VRAM + `64 GB` RAM** **(V)** | Impractical on 16 GB/32 GB host **(V)** | Large (`>15 GB`) **(E)** | N/A | **Apache 2.0** **(V)** | Commercial OK; exceeds host RAM/VRAM | **REJECT (Host Limit)** |
| **`TRELLIS.2`** | Strong native PBR attributes (`BaseColor`/`Rough`/`Metal`/`Alpha`) **(V)** | Excellent 3D consistency **(V)** | Native 3D VAE | **`24 GB+` VRAM** **(V)** | **Poor** on native Win11 (`spconv`/`nvdiffrast`) **(V)** | Large **(E)** | N/A | Code: **MIT**; check `nvdiffrast` non-commercial **(V)** | Broken native Win11; high maint. | **REJECT (Native Win11)** |
| **`SyncMVD / Paint3D / TexGen`** | Good text-guided painting; weaker exact photo-ref fidelity **(V)** | Strong seam reduction via UV/sync diffusion **(V)** | `1K–2K` | `~12–16 GB` VRAM **(V)** | Academic PyTorch; often depends on `nvdiffrast`/`kaolin` **(E)** | `~5–10 GB` **(E)** | `60–180s` **(E)** | Academic **MIT/Apache** code; base SD weights **OpenRAIL** **(V)** | Mixed deps; high maint. | **Watchlist Only** |
| **`Material Anything`** | End-to-end 3D PBR diffusion **(V)** | Good 3D consistency **(V)** | `1K` | `~16–24 GB` VRAM **(E)** | Complex research stack **(E)** | Large **(E)** | `90–300s` **(E)** | Check exact HF card (research/academic terms) **(V)** | Unclear commercial; high maint. | **Watchlist (5B)** |
| **`Chord`** *(Ubisoft)* | Good SVBRDF generation/decomp **(V)** | 2D tileable **(V)** | `1K` | `~8–16 GB` VRAM **(E)** | ComfyUI/PyTorch **(V)** | Small–Med **(E)** | Fast **(E)** | **Ubisoft ML Research-Only** **(V)** | **Non-commercial** | **REJECT (License)** |

### 1.3 Primary Recommendation & Fallback Chain

- **Primary (5A.1–5A.3, `0 GB` model downloads)**: Blender 5.2 Cycles GPU (`OPTIX`/`CUDA`) High-to-Low Baking + Forge3D Multi-View Reference Projection + Tier-A Deterministic Delighting + Provenance-Tracked Unseen Fill + 13 Universal PBR Material Presets & Zone Overrides.
- **Fallbacks (Automatic / Graceful)**:
  - `xatlas` unavailable → Blender 5.2 `smart_project` + `pack_islands`.
  - Cycles GPU bake OOM/error → Cycles CPU bake (`Ryzen 9 7900X` 12c/24t).
  - Unseen cavities / hard lighting → Procedural PBR interiors & Tier-A delighting (never black holes).
  - Optional AI boost (5A.4, explicit user approval via Model Manager): **`StableDelight`** (`Apache 2.0`) + **pure-Diffusers `MV-Adapter` `ig2mv_sdxl`** (strictly zero `nvdiffrast`). Zero cloud APIs or recurring subscriptions anywhere.

---

## 2. High-Poly Master & Optimized Proxy Architecture

### 2.1 Non-Destructive Immutable Master Principle

High-resolution assembled masters are **never** unwrapped, decimated in place, or overwritten. Every derivative lives under `textures/<target_id>/proxies/<proxy_version>/` with a recorded `high_poly_source_sha256` pointing back to its immutable master. Re-generating a proxy with a different triangle budget creates a new versioned derivative while keeping previous bakes and textures intact for comparison.

### 2.2 Simplification Strategy & Feature Protection

Phase 5A uses **Blender 5.2 `DECIMATE` (`COLLAPSE`)** on working copies as its fast, deterministic, attribute-aware proxy generator:
- **Delimiters**: Respect `delimit={'SHARP', 'SEAM', 'MATERIAL'}` to preserve crisp bevels, hard armor edges, wood plank grooves, and material zone boundaries.
- **Protected Vertex-Group Density Weighting**: Assign higher collapse resistance (`factor=0.15–0.35`, i.e., `2×–3×` higher retained density) to:
  - Dedicated head/face/eye/mouth zones (`Scout Head`, `Drake Head`), horn tips, claws, fingers.
  - Component boundary loops & socket rims (prevents gaps at Mode 1 chest lock/lid interfaces).
  - High-curvature silhouettes (Blender curvature/pointiness weight map).
- **Independent Rigid Component Optimization (Mode 1)**: Never join separate rigid objects before decimation. Decimate lower chest box, lid, and front lock **individually** so pivots (`Socket_lid_hinge`), lock clearances (`Socket_lock`), and variant swaps remain mathematically exact.

> [!NOTE]
> **Critical Distinction — Baking Proxy vs. Retopology**: A Phase 5A **decimated baking proxy** is an irregular triangle mesh optimized for **static silhouette fidelity, crisp normal baking, UV preview, and early game export**. It is **not** production-quality animation-ready quad retopology (clean edge loops around eyes, mouth, elbows, knees, and shoulders). Full animation-ready quad retopology remains **Phase 7**.

### 2.3 Evaluation of Initial Experimental Triangle Budgets

| Asset | Master Tris | Requested Range | Recommended 5A Baking Proxy | Reduction | Assessment & Phase 7 Game LOD0 Note |
| --- | ---: | --- | --- | ---: | --- |
| **Drake Creature C2** | `2,374,432` | `60k–80k` | **`~70,000` tris** *(test `60k` vs `75k`)* | `34×` | **Appropriate for showcase baking proxy.** Holds horns, spikes, claws, pauldron plates, and buckles cleanly under `4K` normals. For real-time Godot gameplay, Phase 7 LOD0 should target `35k–55k` (LOD1 `18k–25k`, LOD2 `8k–12k`). |
| **Scout Human + Head** | `668,818` | `40k–60k` | **`~45,000–50,000` tris** *(`2.5×` head weight)* | `13–15×` | **Generous and safe for close-up portrait baking.** Bias triangles toward face/hair/fingers (`~15k–18k` head, `~30k–32k` torso/boots). Phase 7 animation LOD0 target: `20k–35k` quads→tris. |
| **Treasure Chest** *(Modular)* | `620,740` | `5k–15k` | **`10,000–14,000` tris total** | `44–62×` | **Appropriate — avoid the `5k` floor.** Split budgets: lower box `5k–6k`, lid `3.5k–4.5k`, variant lock `1.5k–2.5k`. At `5k` total, individual rounded rivets, trim moldings, and keyhole bevels visibly facet. |

### 2.4 Future LOD Compatibility (Schema Hooks Only)

`ProxySpec` and `TextureSetRecord` reserve an optional `lod_levels: list[LodEntry]` (`lod_index`, `triangle_target`, `mesh_rel_path`, `screen_size_hint`) so Phase 7/9 can generate `LOD0/LOD1/LOD2/LOD3` sharing the exact same UV/material set without restructuring project metadata. Full automated LOD generation is **not** implemented in Phase 5A.

---

## 3. UV Generation

**Hard Rule**: **Never** UV-unwrap multi-million-triangle master meshes directly (`1.54M–2.37M` tris hang `smart_project`, create microscopic islands, and destroy texel density). Unwrap **only** the optimized proxy (`10k–75k` tris).

### 3.1 Tool Comparison

| Method | License / Host | Speed (`~70k` tris) | Packing Efficiency | Strengths / Limits | Role |
| --- | --- | --- | --- | --- | --- |
| **`xatlas`** *(Python wheel)* | **MIT** · verified `cp313` `win_amd64` wheel `<20 MB` **(V)** | `~1–4s` **(E)** | **`~70–82%`** **(E)** | Tight chart packing, low stretch, clean normal-aware chart cuts, deterministic padding | **Primary (5A.1)** |
| **Blender 5.2 `smart_project` + `pack_islands`** | Built-in *(GPL tool)* **(V)** | `~4–15s` **(E)** | **`~55–68%`** **(E)** | Zero external deps; more fragmented islands on organic silhouettes | **Automatic Fallback** |
| **Seam-Guided `bpy.ops.uv.unwrap`** | Built-in **(V)** | Fast on clean quads | High | Requires clean artistic seams; shines on Phase 7 retopologized assets | **Future (Phase 7)** |
| **Commercial Auto-UV (`Ministry of Flat`, etc.)** | Proprietary external binary | Fast | High | External license/distribution friction | **Rejected for Core** |

### 3.2 UV Quality Contracts & Edge Cases

- **Seam Placement & Distortion**: Compute angle-weighted chart normals (`xatlas` default or `smart_project(angle_limit=66°, island_margin=...)`); report stretch ratio (`area_distortion_p95`, `angle_distortion_p95`) and reject degenerate zero-area UV islands.
- **Padding (Scaled to Output Resolution)**: Mandatory gutter to eliminate mipmap bleeding: **`4 px` @ `1K`**, **`8 px` @ `2K`**, **`16 px` @ `4K`** (`margin = pad_px / resolution`).
- **Texel Density & Feature Prioritization**: Normalize island scale for uniform world-space texel density (`cm/texel`), with configurable **`1.5×–2.0×` priority scale boost** for focal component/vertex groups (e.g., `Scout` face/head, `Drake` head/chest pauldron, `Chest` front lock). Report min/median/max texel density.
- **Overlapping UV Detection**: Fast vectorized 2D UV triangle-bbox + narrow-phase check (pure NumPy) confirms **`0` unintended overlaps** before baking.
- **Mirrored Geometry**: Default is **unique non-overlapping UVs** (essential for asymmetric assets like Drake's single shoulder pauldron, Scout's right-hip pouch, and Treasure Chest's side latch). Opt-in mirrored UV packing (`+1.0` U offset for symmetric bake pairs) is reserved for explicitly symmetric user-approved assets.
- **Independent Component UVs & Multi-Material Slots**: Every Mode 1 `ComponentNode` owns its own `uv_space_id` (`0..1` tile) so swapping the Chest lock preserves box/lid UVs untouched. Multi-material objects support either per-material UV tiles (future atlasing flag) or shared single-atlas packed layout with material-slot ID separation.
- **UV Identity Persistence**: Cache `proxy_uv_sha256`; re-projecting references, tweaking PBR presets, or editing material zones **never** re-unwraps or shifts UV coordinates unless the user explicitly requests a new UV/proxy version.

---

## 4. High-to-Low Baking Pipeline

Baking runs inside Blender 5.2 **Cycles (`OPTIX`/`CUDA` on RTX 4070 Ti SUPER, automatic CPU fallback)** strictly off the Qt main thread.

### 4.1 Baked Map Suite

| Map | Blender Cycles Bake Method | Bit Depth / Color Space | Purpose |
| --- | --- | --- | --- |
| **Tangent-Space Normal** | `NORMAL`, `normal_space='TANGENT'`, OpenGL **`+X / +Y / +Z`** (MikkTSpace tangents) | 16-bit internal → 8/16-bit PNG, **Non-Color** | Transfers high-poly scales, wrinkles, rivets, bevels, and sculpt relief onto proxy. **Native Godot 4.x orientation — zero Y-flip needed.** |
| **Ambient Occlusion (AO)** | `AO` (configurable distance scaled to asset diagonal) | 8/16-bit grayscale, **Non-Color** | Contact darkening, crevice grounding, ORM `R` channel, and Tier-A delighting input. |
| **Curvature & Cavity** | `EMIT` bake via `ShaderNodeNewGeometry` (`Pointiness`) + short-radius `AO` (`dist ≈ 0.02 * diag`) | 8/16-bit grayscale, **Non-Color** | Drives edge wear, ridge highlights, crevice grime, and material-zone segmentation cues. |
| **Material ID Mask** | `EMIT` flat palette IDs per component/material zone | 8-bit PNG (no AA bleeding), **Non-Color** | Crisp mask boundaries for PBR presets & user editing. |
| **Height / Displacement** *(Optional)* | `EMIT` signed ray-offset depth (`cage` / `ray_hit`) | 16-bit PNG, **Non-Color** | Optional parallax/sculpt reference; omitted from lean game exports by default. |
| **UV World-Position & World-Normal** *(Internal Cache)* | `EMIT` (`Geometry.Position` / `Geometry.Normal`) in 32-bit float OpenEXR | 32-bit float **Linear** | Enables pure-NumPy/OpenCV multi-view projection & re-projection in `<5s` **without** re-running Blender! |

### 4.2 Cage, Ray Distance, Contamination & Seam Controls

- **Smooth Cage Generation**: Construct a displaced smooth-normal duplicate cage (`cage_extrusion` auto-estimated from high-to-low Hausdorff p98 distance, clamped to `max_ray_distance = 0.015–0.04 * diag`) so hard corner rays never split or miss beveled edges.
- **Dilation Margin**: Always bake with **`margin_type='ADJACENT_FACES'`** matching UV padding (`4/8/16 px`) to eliminate black seam halos at UV cuts and mipmap levels.
- **Inter-Component Contamination Guard**: For Mode 1 assemblies (Treasure Chest), bake **each component pair isolated in its own visibility set** (`box_hi → box_lo`, `lid_hi → lid_lo`, `lock_hi → lock_lo`). The lock never shoots rays onto the chest front wall, and the lid interior never absorbs box wall shadows!
- **Projection-Miss Detection**: Initialize bake buffers with an out-of-range sentinel (or alpha channel); detect missed pixels (`miss_ratio > 0.5%`), auto-retry once with widened bounded `cage_extrusion`, and report any remaining misses in the **Coverage Overlay** (`#FF00FF` diagnostic tint only, never baked into final output).

### 4.3 Resolution Hardware Budget & Detail Retention Reality

| Resolution | RGBA Float32 Working Buffer | PNG Disk Set (5 Maps) | GPU VRAM Texture (BC7/RGBA8 est.) | Est. Cycles OPTIX Bake (`70k ← 2.37M`) | Recommended Use |
| --- | ---: | ---: | ---: | ---: | --- |
| **`1024×1024` (1K)** | `16 MiB` / map | `~3–6 MB` | `~4–6 MiB` / mat | `~8–15s` **(E)** | Small props, Chest lock, draft previews, LOD1/2 |
| **`2048×2048` (2K)** | `64 MiB` / map | `~10–22 MB` | `~16–22 MiB` / mat | `~15–35s` **(E)** | Default hero props (Chest box/lid), Scout body |
| **`4096×4096` (4K)** | `256 MiB` / map | `~35–75 MB` | `~64–88 MiB` / mat | `~40–95s` **(E)** | Showcase masters (Drake C2 hero), close-up renders |

**Detail Retention Reality**: Moving Drake from `2.37M → 70k` tris (`34×` reduction) retains **`~90–95%` of visual surface relief** via `4K` tangent normals on interior surfaces, **except** where silhouette contours actually change (tiny cheek spikes, individual horn ridges along grazing edges, extreme micro-teeth). Feature-weighted decimation keeps silhouette-breaking geometry denser where the eye notices it most.

---

## 5. Multi-View Reference Texturing & Delighting

### 5.1 Registration, Precedence & Depth-Buffered Visibility

```mermaid
flowchart LR
    R["References (Global + Dedicated Component)"] --> DL["Delight (Tier A / Opt. Tier B)"]
    DL --> WB["Lab Exposure & White-Balance Normalize"]
    M["Proxy UV Pos/Normal EXR + High-Poly Depth"] --> VIS["Depth Visibility & Silhouette Erosion"]
    WB --> PRJ["Angle-Weighted Projection + Dedicated Precedence"]
    VIS --> PRJ
    PRJ --> DIS["Disagreement Map (Delta-E) + Coverage/Provenance"]
```

1. **Camera Registration**: Reuse the exact orthographic camera matrices from `inspection_render.py` (`front=-Y`, `back=+Y`, `left=+X` anatomical, `right=-X` anatomical, plus optional 3/4 and detail views) refined by Phase 3B+ `isotropic_multistart_iou` (uniform scale + translation, zero warping). Support **manual alignment nudges** (`offset_xy`, `scale`, `yaw/pitch`) for illustrated references with slight perspective drift.
2. **Dedicated Component Precedence**: Inside the component mask (e.g., `Drake Head`, `Scout Head`), dedicated high-res component views strictly **override** whole-body projections, blending smoothly across a configurable collar feather band (`2–4%` height) to avoid hard tonal steps.
3. **Depth Visibility & Occlusion Rejection**: Render high-res depth buffer per view (`16/32-bit` linear). For every UV texel `(p, n)`, project `p` into view `v`: reject if outside silhouette, alpha `< 0.90` (with `2–4 px` silhouette edge erosion preventing white-background halos), occluded (`z_texel > z_buffer + eps`), or back-facing (`dot(n, view_dir) <= 0.15`).
4. **Surface-Angle Confidence Weighting & Blending**: Weight surviving samples by:
   $$w_v = \text{precedence}_v \cdot \text{erosion\_weight}_v \cdot \max(0,\, \mathbf{n} \cdot \mathbf{v}_{\text{dir}})^{p} \quad (p \approx 2.5)$$
   Blend with normalized weighted average (or multi-band Laplacian seam blending across overlap boundaries) for crisp detail without ghosting.
5. **Color Normalization & Disagreement Detection**: Match overlapping regions across views in **CIE Lab** space (`median` gain/offset per L/a/b channel relative to the primary `front` or dedicated view). Flag texels where two visible views disagree beyond **`ΔE > 18`** (e.g., asymmetric chest latch or inconsistent concept-art detail) inside a **Disagreement Overlay** so the artist can pick the winning view.
6. **Coverage & Provenance Maps**: Emit both a grayscale confidence/coverage map (`0 = unseen`, `1 = high-angle dedicated view`) and an integer **Provenance Map** (`uint8` label per texel).

### 5.2 Separating Baked Lighting from Albedo (Two-Tier Delighting)

Illustrated concept art routinely paints cast shadows, rim lights, and glossy metal highlights straight into RGB pixels.

- **Tier A — Deterministic Delighting (`0 GB`, Default in 5A.2)**:
  1. Couple baked Cycles **AO** to gently lift dark crevice shadows in reference regions (`gain` capped to avoid flattening intentional dark pigments like Drake's dark blue scales vs leather).
  2. Detect and attenuate small saturated/high-luminance specular glare spikes (`L > p96` on low-roughness/metallic candidate zones such as Drake's copper pauldron).
  3. Cross-view consistency median clipping reduces directional rim-light bias.
- **Tier B — Optional Local AI Delighting (5A.4, Explicit Approval)**:
  - Run **`StableDelight`** (`Stable-X/yoso-delight-v0-4-base`, Apache 2.0, `~3.3 GB`) or **`Marigold IID Lighting v1.1`** (`~2.0 GB`, Open RAIL++-M) on reference images inside `.venv-ai` **before** projection, blended with a user-adjustable **Delight Strength (`0–100%`)** slider so original painted character isn't washed out.

**Honest Physical Limitation**: Inverting true physical BRDF albedo, roughness, and metallic from a *single* illustrated reference is fundamentally **under-determined** (e.g., a bright cream horn and a pale-painted matte plaster horn look identical in a still image; dark blue scales vs dark blue anodized metal share identical RGB). Deterministic presets (§7) + user zone overrides provide grounded, editable physical control instead of pretending AI guesses are ground truth.

---

## 6. Unseen & Occluded Surfaces

Common blind spots across universal asset classes:
- **Creatures / Humans**: Under Drake's jaw, inner thighs/arms, armpits, soles of feet, behind shoulder armor & harness straps.
- **Props / Furniture / Architecture**: **Treasure Chest interior & lid underside**, undersides of tables/chairs, inner building walls/ceilings, roof eaves.
- **Vegetation**: Undersides of branches, inner canopy faces.

### 6.1 Layered Fill Priority Stack (Zero Black/Transparent Holes Policy)

Every texel with `coverage == 0` is resolved deterministically in priority order and tagged explicitly in the **Provenance Map**:

| Priority | Method | Provenance Label | Best Used For | Guardrail |
| :---: | --- | --- | --- | --- |
| 1 | **Dedicated Component Reference** | `observed_dedicated_ref` | Head, face, eyes, horns, hardware | Precedence override w/ collar feather |
| 2 | **Global Multi-View Reference** | `observed_global_ref` | Main body, limbs, armor, exterior chest | Depth-tested, angle-weighted |
| 3 | **Supplemental User Reference** | `observed_user_supplement` | Bottom of feet, open chest interior, top view | User drops optional slot anytime |
| 4 | **Asymmetry-Safe Symmetry Mirror** | `inferred_symmetry` | Inner limbs, opposite side of symmetric horns/boots | **Disabled** on asymmetric regions (Drake pauldron, Scout pouch, Chest latch) |
| 5 | **Optional AI Synthesis (`MV-Adapter` 5A.4)** | `ai_synthesized` | Complex occluded undersides / back-side anatomy | Strictly optional, approval-gated, zero `nvdiffrast` |
| 6 | **Zone-Constrained OpenCV Inpaint / Pull-Push** | `inferred_zone_propagation` | Small straps, under-jaw creases, armpits, micro-seams | Bounded strictly **inside same Material Zone** (scales never bleed onto leather!) |
| 7 | **Procedural PBR Zone Fill** | `procedural_material` | **Chest interior dark wood**, furniture undersides, building interiors | Clean tileable noise/grain + AO darkening |
| 8 | **Artist Manual Paint / Live Blender Sync** | `user_painted` | Final hero touch-ups | Preserved non-destructively across re-bakes |

Any unresolved texel after step 7 falls back to its material zone's neutral base color + AO (never black `#000000` or alpha `0`). The Texture Studio displays exact % breakdown (e.g., `Observed: 71% · Inferred: 19% · Procedural: 10% · AI: 0%`).

---

## 7. Universal PBR Material System

### 7.1 Channel & Color-Space Contract

| Channel | Format / Packing | Color Space | glTF 2.0 / Godot 4.x Mapping |
| --- | --- | --- | --- |
| **Base Color (Albedo)** | RGB(A) PNG | **sRGB** | `pbrMetallicRoughness.baseColorTexture` |
| **Normal** | RGB PNG (OpenGL `Y+`) | **Non-Color** | `normalTexture` |
| **Roughness** | Grayscale PNG | **Non-Color** | `ORM.G` (`metallicRoughnessTexture`) |
| **Metallic** | Grayscale PNG | **Non-Color** | `ORM.B` (`metallicRoughnessTexture`) |
| **Ambient Occlusion** | Grayscale PNG | **Non-Color** | `ORM.R` (`occlusionTexture`) |
| **Emission** *(Optional)* | RGB PNG | **sRGB** | `emissiveTexture` + `emissiveFactor` |
| **Opacity / Alpha Cutout** *(Optional)* | Alpha channel | **Non-Color** | `alphaMode: MASK` / `BLEND` (foliage, glass) |
| **Height** *(Optional)* | 16-bit PNG | **Non-Color** | Stored in texture set; optional Godot parallax |
| **Material Zone Mask** | Indexed PNG / JSON | **Non-Color** | Internal editable Forge3D layer |

### 7.2 Universal Material Category Presets (13 Presets — Zero Character Hardcoding)

| Material Preset | Roughness Range | Metallic | Specular / Coat Note | Micro-Detail Breakup | Example Assets |
| --- | :---: | :---: | --- | --- | --- |
| `human_skin` | `0.42–0.62` | `0.00` | Soft oily T-zone (`0.38`) | Subtle pore variation | Scout face/hands |
| `reptilian_scales` | `0.38–0.58` | `0.00` | Satin ridges, matte crevices | Curvature-driven scale sheen | Drake body/head |
| `horn_bone` | `0.45–0.70` | `0.00` | Slightly glossier worn tips | Axial streak variation | Drake horns/claws |
| `hair_fur` | `0.48–0.68` | `0.00` | Anisotropic/soft sheen | Strand directional noise | Scout hair/beard |
| `leather` | `0.45–0.68` | `0.00` | Satin worn creases | Grain + edge darkening | Drake harness, Scout jerkin/boots |
| `cloth_fabric` | `0.78–0.95` | `0.00` | High matte diffuse | Fine weave bump | Scout scarf/sleeves/trousers |
| `wood` | `0.58–0.82` | `0.00` | Slight lacquer option | Procedural plank grain | Treasure Chest, furniture |
| `stone_concrete` | `0.78–0.96` | `0.00` | Matte mineral scatter | Pitted cellular grain | Architecture, statues |
| `painted_metal` | `0.32–0.55` | `0.15–0.35` | Dielectric paint over metal | Edge chip metal reveal | Chest dark slate bands, vehicles |
| `polished_metal` | `0.10–0.28` | `0.95–1.00` | Crisp reflection | Micro-brushed anisotropy | Gold buckles, blades, trim |
| `weathered_metal` | `0.32–0.62` | `0.85–1.00` | Tarnished crevice roughness | Patina/oxidation breakup | Drake copper pauldron, iron |
| `glass_eye_wet` | `0.03–0.14` | `0.00` | Clearcoat / high IOR (`1.5`) | Crisp pinpoint catchlight | Drake orange eyes, bottles |
| `leaves_vegetation` | `0.55–0.80` | `0.00` | Alpha cutout (`MASK`) option | Vein/edge yellowing | Trees, bushes, foliage |

### 7.3 Hybrid Segmentation & Interactive Editing

- **Deterministic-First Auto-Segmentation**: Combine **CIE Lab color clustering** (k-means over observed reference texels), **baked curvature/cavity**, **component IDs**, and **height/spatial cues** (e.g., bright warm high-chroma island on chest/shoulder → metal candidate; matte mid-green/brown → cloth/leather/wood). Every zone stores a `MaterialZoneSpec` (`zone_id`, `label`, `preset_id`, `color_tint`, `roughness_scale`, `metallic_override`, `emission_color`, `emission_strength`, `mask_path`, `user_locked`).
- **Interactive Artist Overrides (No AI Lock-In)**: Users click any region on the 3D mesh (or in the Zone list) to re-assign preset, adjust Base Color tint/hue/saturation, drag Roughness/Metallic sliders, or paint/expand the zone mask. Changes re-composite the ORM/Albedo textures in **`<1s`** without re-baking!

---

## 8. Modular Component Compatibility

Phase 5A preserves **100%** of the Phase 4.5 `AssemblyGraph`, `ComponentNode`, `AttachmentSocket`, and SQLite `texture_sets` table:

- **Mode 1 — Rigid / Detachable Sockets (`Treasure Chest`, armor, weapons, doors, windows, wheels)**:
  - Each component keeps its own `uv_space_id`, `proxy_mesh_rel_path`, `high_poly_source_sha256`, `material_slot_ids`, and `texture_set_ids`.
  - **Swapping a component** (e.g., Chest variant lock ↔ original lock) **never** re-unwraps, re-bakes, or regenerates textures for the Chest box or lid.
  - Socket empties (`Socket_lock`, `Socket_lid_hinge`), parent-child hierarchy, and articulation pivots (`0° / 35° / 70°`) are preserved identically through proxy creation, baking, and GLB export.
- **Mode 2 — Seam-Integrated Organic Merges (`Drake C2`, `Scout Human`)**:
  - Maintain three explicit UV-space metadata masks: `host_region_mask`, `component_region_mask`, and `seam_collar_mask` (`2–6%` band across the integrated neck).
  - Run **Lab palette harmonization + feathered multi-band blend** strictly inside `seam_collar_mask` so dedicated head references (`Drake Head`, `Scout Head`) transition seamlessly into body scales/skin tone.
  - Replacing a merged head in the future invalidates **only** `component_region_mask` + `seam_collar_mask` (or triggers a fast scoped re-bake on the collar) while leaving the rest of the assembly's material overrides and provenance intact.

---

## 9. Interactive Texture Studio & OpenGL 3.3 Core PBR Viewport

Integrated cleanly into the existing Forge3D shell (`RightPanel` **`Texture`** tab + **`Texture Studio`** nav item), preserving all existing `Generate`, `Blender`, `Inspect`, `Refine`, `Parts`, `Agent` tabs and `F11` distraction-free expanded viewport.

### 9.1 Proposed UI Layout (Artist-Friendly, Progressive Disclosure)

- **Workflow Bar (Top of `Texture` tab)**: Asset/Component selector · Resolution (`1K` / `2K` / `4K`) · Triangle Budget slider · Primary Action (`Prepare & Bake` / `Project Refs` / `Export GLB…`) · Live Progress + `Cancel`.
- **View Mode Strip (Viewport Toolbar Extension)**: `PBR` · `Albedo` · `Normal` · `Rough` · `Metal` · `AO` · `Curv` · `UV Grid` · `Coverage` · `Provenance` · `Zones` + **High-Poly vs. Proxy** `Wipe`/`Split` compare reusing existing `GL_SCISSOR_TEST` compare logic.
- **Collapsible Sections**:
  - *References & Alignment*: View thumbnails, dedicated-override badges, delight strength slider, manual XY/scale/yaw nudge, Reference Projection Preview toggle.
  - *Material Zones*: Zone list with swatch, preset dropdown, Color Tint, Roughness, Metallic, Emission, Reset/Lock; click-to-select directly in 3D viewport.
  - *UV & Coverage Inspector*: Pop-out 2D UV layout overlay with texel density stats, overlap count, and provenance % breakdown (`Observed / Inferred / Procedural / AI`).
  - *Versions & Blender Sync*: Non-destructive version history, Before/After compare, `Restore Original`, and Live Blender **`Forge3D_Textured`** collection sync (preserving `Forge3D_Generated`, `Forge3D_Refined`, `Forge3D_Assembly`, and user objects).

### 9.2 OpenGL 3.3 Core Shader Upgrade (`gl_viewport.py` & `mesh_loader.py`)

- **Strict Preservation**: Zero fixed-function/immediate-mode calls, `glLineWidth(1.0)` only, `O(F)` pure-NumPy loading (zero SciPy fallback), background `_MeshLoadThread` parsing, VAO/VBO/Texture upload strictly inside `paintGL()`.
- **Minimal Extensions**: Add optional `a_uv` (`location=2`), `a_tangent` (`location=3`, MikkTSpace/fallback), `u_albedo_tex`, `u_normal_tex`, `u_orm_tex`, `u_emissive_tex`, and a lightweight **Cook-Torrance GGX** fragment shader with existing 5 studio lighting presets + procedural HDR-style IBL hemisphere/env reflection approximation. Untextured meshes continue rendering identically through existing uniform fallbacks.

---

## 10. Godot 4.x & Game Development Export

### 10.1 Textured glTF 2.0 / GLB Export Contract

| Requirement | Forge3D Implementation |
| --- | --- |
| **Format & Packaging** | `.glb` (embedded PNG textures — default single-file import) **or** `.gltf + textures/` (external PNGs for team editing & incremental diffs). Safe non-overwriting filenames via `resolve_safe_export_path()`. |
| **Normal Maps & Tangents** | Blender native OpenGL **`Y+` tangent-space normals** (`export_normals=True`, `export_tangents=True` for MikkTSpace match with Godot `StandardMaterial3D`). **No green-channel flip.** |
| **Packed ORM** | **`R = AO`, `G = Roughness`, `B = Metallic`** (`Non-Color`), wired via Blender Principled BSDF + `glTF Material Output` node (`Occlusion`) so `occlusionTexture` and `metallicRoughnessTexture` share a single compact texture (Godot auto-recognizes ORM on import). |
| **Scale & Orientation** | Metric units, applied `(1, 1, 1)` scale, `export_yup=True` (canonical Blender Z-up → glTF/Godot Y-up, subject facing `-Z` or documented forward convention). |
| **Hierarchy & Sockets** | Preserves Mode 1 parent-child `Node3D` hierarchy, independent material slots, and `Socket_*` empties carrying `extras` (`compatibility_tags`, `attachment_mode`, `rig_bone_hint`). |
| **Memory & Perf Report** | Sidecar export summary JSON listing total/per-node triangles, draw calls (material count), UV island count, disk MB, and estimated **uncompressed + VRAM BC7/VRAM texture MiB**. |

### 10.2 Two-Level Export Validation (Never Conflate!)

1. **Structural glTF 2.0 Audit** *(Always Runs)*: Extends `src/forge3d/components/exporter.py` to verify binary/JSON schema, embedded/external texture URI resolution, non-zero UV/tangent attributes, `ORM` channel wiring, finite Y-up transforms, `Socket_*` empties, and Blender 5.2 round-trip re-import.
2. **Real Headless Godot 4.7.2 Engine Verification** *(Optional — Uses Existing Desktop Binary)*: Invoke `C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe --headless --path <temp_godot_proj> --import --quit` (configurable via `AppSettings.godot_executable`) with a tiny GDScript verifier checking `ResourceLoader.load()`, node tree, `StandardMaterial3D` albedo/normal/ORM bindings, zero import errors, and reporting `godot_engine_import_tested=True`. Never installs Godot automatically.

**Forward Game-Dev Hooks (Not Implemented in 5A)**: Reserved metadata fields for Phase 7/9 convex/trimesh collision hulls (`-col` / `-colonly`), `LOD0–LOD3` (`_lod1` hints), skeleton/skinning (`rig_bone_hint` → `BoneAttachment3D`), and animation clips.

---

## 11. Proposed Pipeline, Data Flow & User Workflow

```mermaid
flowchart TD
    M["Immutable High-Poly Master (SHA-256 Verified)"] --> P["5A.1 Proxy Generator (Blender DECIMATE + Feature Weights)"]
    P --> U["5A.1 UV Unwrap (xatlas MIT / Blender Smart UV Fallback)"]
    U --> B["5A.1 Cycles OPTIX/CUDA Bake (Normal, AO, Curv, MatID, Pos/Nrm EXR)"]
    M --> B
    R["Global + Dedicated Component Refs"] --> DL["5A.2 Delighting (Tier A / Opt. 5A.4 StableDelight)"]
    B --> PR["5A.2 Depth-Buffered Multi-View Projection + Lab Norm"]
    DL --> PR
    PR --> FL["5A.2 Unseen Fill (Symmetry / OpenCV / Proc. / Opt. MV-Adapter)"]
    FL --> Z["5A.2 Hybrid Material Zones + 13 PBR Presets + ORM Pack"]
    Z --> TS["5A.3 Texture Studio (GL 3.3 Core PBR + Live Blender Sync)"]
    Z --> EX["5A.2/5A.3 Godot 4.x GLB Export + Headless 4.7.2 Verify"]
```

### 11.1 Planned Module Architecture

- **New Package `src/forge3d/texturing/`**:
  - `schemas.py` — `ProxySpec`, `UvReport`, `BakeConfig`, `ProjectionReport`, `MaterialZoneSpec`, `PbrPreset`, `TextureSetManifest`, `ExportMemoryReport`.
  - `presets.py` — 13 universal PBR material presets (§7.2).
  - `mesh_prep.py` — Proxy orchestration, feature-weight specs, independent Mode 1 batching.
  - `uv_unwrap.py` — `xatlas` primary wrapper + Blender fallback + NumPy overlap/distortion/texel-density auditor.
  - `baking.py` — High-to-low Cycles bake orchestration, cage math, miss detection, sentinel checks, GPU→CPU fallback.
  - `projection.py` — Fast NumPy/OpenCV multi-view depth projection, dedicated precedence, Lab normalization, Tier-A delighting, disagreement & provenance maps.
  - `unseen_fill.py` — Asymmetry-safe symmetry mirror, zone-constrained OpenCV inpaint/pull-push, procedural fill hooks, provenance accounting.
  - `materials.py` — Deterministic Lab+curvature segmentation, zone compositing, ORM packing, Principled BSDF metadata.
  - `godot_export.py` — Textured GLB/glTF export, memory reporting, optional headless Godot 4.7.2 verifier.
  - `pipeline.py` — Resumable, cancellable stage runner with immutable SHA-256 caching and SQLite `texture_sets` persistence.
- **New Blender 5.2 Module (Zero Third-Party Deps)**:
  - `blender_addon/forge3d_bridge/texture_ops.py` — `generate_decimated_proxy`, `unwrap_proxy_smart_uv`, `bake_high_to_low_maps`, `bake_procedural_zone_fill`, `apply_pbr_materials_to_object`, `export_textured_glb`. Registered in `ToolRegistry` & `tool_executor.py`.
- **Minimal Extensions to Existing Files**:
  - `src/forge3d/config/settings.py` — Add `godot_executable: str = ""`, `default_texture_resolution: int = 2048`, `prefer_cycles_gpu: bool = True`.
  - `src/forge3d/viewport/mesh_loader.py` & `gl_viewport.py` — Optional UVs, tangents, `sampler2D` PBR maps, Cook-Torrance GGX shader & channel view modes.
  - `src/forge3d/ui/widgets/right_panel.py` & `main_window.py` — Add `Texture` tab (`texture_panel.py`) and `Texture Studio` nav item.
  - `src/forge3d/components/exporter.py` — Extend GLB structural verifier for textures/ORM/tangents.
  - `src/forge3d/hardware/gpu_manager.py` — Reuse existing `"texture"` slot with zero architecture changes.

### 11.2 Step-by-Step Artist Workflow

1. Open an assembled project (e.g., `Drake_C2_Phase5_Master`, `Scout_Human_Phase5_Master`, or `Treasure_Chest_Phase5_Master`).
2. Switch to **Texture Studio** → choose target (`Whole Asset` or individual rigid component), triangle budget, and `1K / 2K / 4K`.
3. Click **Prepare & Bake** → background worker builds proxy, unwraps UVs, bakes Cycles maps, reports UV efficiency/texel density/projection misses.
4. Click **Project References & Generate PBR** → auto-applies dedicated component precedence, delighting, unseen fill, and editable material zones.
5. Inspect in the live PBR viewport across `PBR / Albedo / Normal / Rough / Metal / AO / Coverage / Provenance / Zones`, compare `High-Poly Clay vs. Baked Proxy` with the draggable wipe, tweak zone roughness/metallic/tint interactively, or sync to **Live Blender `Forge3D_Textured`**.
6. Click **Export Godot GLB…** → emits packed-ORM GLB + memory report + structural (and optional headless Godot 4.7.2) validation badge.

---

## 12. Hardware Feasibility, Performance & 4-Tier Testing

### 12.1 Sequential Execution Budget (RTX 4070 Ti SUPER 16 GB / 32 GB RAM)

`GpuResourceManager` enforces sequential residency with `2,048 MiB` reserve (`14.5 GB` soft ceiling). Any loaded `Hunyuan3D-2mv` (`~5.8 GB`) or `Qwen3-VL-8B` (`~14.3 GB`) worker is automatically unloaded before Cycles GPU baking or optional `MV-Adapter` runs.

| Stage | Slot | Est. Peak VRAM | Est. Peak System RAM | Fallback / Guard |
| --- | --- | ---: | ---: | --- |
| Proxy Decimate (`2.37M → 70k`) | CPU / `blender_render` | `<0.5 GiB` | `~3–6 GiB` | Background worker, immutable source untouched |
| `xatlas` UV Unwrap (`70k`) | CPU only | `0 GiB` | `<1.5 GiB` | Auto-fallback to Blender `smart_project` |
| Cycles `OPTIX` Bake (`2K–4K`, 6 passes) | `blender_render` | `~2.5–5.5 GiB` **(E)** | `~6–11 GiB` **(E)** | Auto-fallback to Cycles **CPU** on GPU OOM |
| Ref Projection + Delight + Fill + ORM | CPU (NumPy/OpenCV) | `0 GiB` | `~2–5 GiB` **(E)** | `float32` mmap/chunking for `4K` maps |
| GL 3.3 Core PBR Viewport (`4K` set) | `viewport` | `~0.4–1.0 GiB` **(E)** | `~1–2 GiB` | Mipmapped textures, async load |
| Optional `StableDelight` (5A.4) | `texture` | `~8–12 GiB` **(E)** | `~8–12 GiB` | Unloads peer AI models first |
| Optional `MV-Adapter` SDXL (5A.4) | `texture` | `~13–14 GiB` **(V)** | `~12–18 GiB` **(E)** | `sdxl-vae-fp16-fix` + `enable_vae_slicing` + fallback to SD2.1 `<10 GB` |

### 12.2 Caching, Recovery & 4-Tier Testing Scope

- **Content-Addressed Stage Caches**: Keyed by `(master_sha256, proxy_config_hash)` → `(proxy_uv_sha256, bake_config_hash)` → `(refs_hash, delight_hash, fill_hash)` → `(zones_json_hash)`. Tweaking roughness/metallic never re-bakes Cycles; swapping a Chest lock never touches box/lid caches.
- **Cancellation & Checkpoints**: Every background stage honors `cancel_event`, writes atomic temp files + `os.replace()`, and persists completed stages into SQLite `texture_sets` so interrupted runs resume cleanly.
- **Tiered Testing Plan (Avoids Re-Running Phase 4 Geometry Benchmarks)**:
  - **Tier 1 (`<30s`)**: Schema/preset tests, `xatlas` UV overlap & padding checks, projection math, Lab normalization, ORM channel packing, provenance accounting, glTF JSON verifier.
  - **Tier 2 (`1–5 min`)**: Real Blender 5.2 headless proxy decimate, Cycles `OPTIX`/CPU bake on synthetic high/low cube+bevel, projection-miss sentinel recovery, modular Chest lock-swap cache isolation test.
  - **Tier 3 (`5–15 min`)**: Visual proof generation on **Drake C2**, **Scout Human**, **Treasure Chest** (plus real-GPU OpenGL 3.3 Core viewport & optional headless Godot 4.7.2 import).
  - **Tier 4 (Milestone Closure)**: Full `pytest -v` + `tests/test_gl_desktop_validation.py` + `originals_sha256_intact=True` + zero orphaned processes.

---

## 13. Visual Proof Targets & Acceptance Criteria

### 13.1 Asset-Specific Visual Targets

| Asset | Target Appearance & PBR Material Distinction | Structural / Technical Verification |
| --- | --- | --- |
| **A. Drake Creature C2** *(Primary Hero)* | Dark blue-slate reptilian scales (satin `R≈0.42–0.56`), cream-tan underbelly/throat (matte-satin), ivory horns & claws (`R≈0.45–0.65`), glossy orange-amber eyes (`R≈0.05–0.12`, high catchlight), weathered copper/bronze shoulder pauldron (`M≈0.90, R≈0.35–0.55`), dark brown leather harness (`M=0, R≈0.48–0.65`), bright gold buckles (`M≈1.0, R≈0.15–0.28`). | `2.37M → ~70k` proxy, `4K` Normal/AO/ORM, `0` UV overlaps, `0` black holes, pauldron/harness asymmetry intact, evaluate neck step perceptually after texturing. |
| **B. Scout Human + Head** | Natural fair-tan skin (`R≈0.45–0.58`), dark brown hair & beard (`R≈0.50–0.65`), crisp facial features from dedicated `Scout Head` refs, matte teal-slate scarf & tan sleeves/dark trousers (`R≈0.80–0.94`), satin brown leather jerkin/straps/pouch/boots, brass buckles (`M≈0.95`). Smooth tonal continuity across neck seam. | `669k → ~45k–50k` proxy (`2.5×` head weight), `2K/4K` maps, dedicated head precedence feathered cleanly, evaluate subtle neck seam post-texture. |
| **C. Treasure Chest** *(Modular)* | Warm wood plank grain (`R≈0.60–0.80`), dark slate-blue painted metal bands (`M≈0.25, R≈0.40–0.52`), bright gold rivets/trim (`M≈1.0, R≈0.18–0.28`), independent diamond keyhole lock, **textured procedural wood interior & lid underside**, teal side latch preserved. | `621k → ~10k–14k` split rigid proxy, articulated lid `0°/35°/70°` intact, lock swap leaves box/lid texture hashes byte-identical, `Socket_lock` & `Socket_lid_hinge` verified in exported GLB. |

### 13.2 Mandatory Visual Proof Report Contents (5A.2 / 5A.3)

Standalone base64-embedded HTML proof comparing side-by-side under **frozen cameras**:
1. Original reference artwork (global + dedicated component refs).
2. High-poly clay master.
3. Optimized untextured proxy (with wireframe close-up & triangle counts).
4. Optimized proxy with baked Tangent Normal map only.
5. Delighted Base Color (Albedo) only.
6. Final PBR multi-view renders (`front`, `back`, `left`, `right`, `3/4` front/back, `top`, `bottom`) + macro close-ups (Drake head/eye/pauldron/neck, Scout face/neck, Chest lock/interior/open lid `70°`).
7. UV layout previews (with texel-density heatmap & overlap count).
8. Individual baked & packed maps (Normal, AO, Curvature, Roughness, Metallic, ORM, Coverage, Provenance, Material Zones).
9. Export memory stats + structural glTF check + Godot 4.7.2 headless import log.

---

## 14. Dependencies, Risks, Milestone Sequence & Approval Decisions

### 14.1 Dependency Recommendations

| Package / Asset | Env | License | Action | Rationale |
| --- | --- | --- | --- | --- |
| **`xatlas`** *(PyPI wheel)* | `.venv` | **MIT** | **Recommend Approve (5A.1)** | Verified `cp313` `win_amd64` wheel (`<20 MB`), superior UV packing (`70–82%`), fast C++ speed |
| Blender 5.2 Cycles (`OPTIX`/`CUDA`), `numpy`, `opencv-python`, `Pillow`, `trimesh`, `pydantic` | Existing | Already installed | **Reuse As-Is** | Zero new installs needed for 5A.1–5A.3 |
| Portable **Godot 4.7.2** | Desktop | MIT | **Reuse Existing** | Already located at `C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe` |
| `StableDelight` (`~3.3 GB`) | `.venv-ai` | **Apache 2.0** | **Optional (5A.4 only)** | Behind Model Manager confirmation |
| `MV-Adapter` `ig2mv_sdxl` + SDXL 1.0 + `sdxl-vae-fp16-fix` (`~10.8 GB`) | `.venv-ai` | **Apache 2.0** + **Open RAIL++-M** | **Optional (5A.4 only)** | Pure-Diffusers ONLY; zero `nvdiffrast` |
| **`nvdiffrast` / `CV-CUDA`** | — | **Non-Commercial / Linux** | **REJECT** | License + Windows MSVC build issues |
| **`PyMeshLab` in `.venv`** | — | **GPLv3** | **REJECT** | Strong copyleft contamination in desktop app |
| **`Chord`** *(Ubisoft)* | — | **Research-Only** | **REJECT** | Non-commercial license |
| **`Hunyuan3D-Paint 2.1`** | — | **Tencent Community (EU/UK/KR excl.)** | **DEFER (5B)** | `21 GB` VRAM + Windows CUDA build fragility |

### 14.2 Key Risks & Mitigations

| # | Risk | Impact | Mitigation |
| --- | --- | :---: | --- |
| 1 | **Temporary storage loss** of 4.5B/4.5B.2 masters | Critical | Pre-5A archival copy to `H:\Forge3D\Projects\` with SHA-256 verification before any baking. |
| 2 | **Baked highlights/shadows** from illustrated refs | High | Tier-A AO-coupled delighting + metallic glare clamp; optional 5A.4 `StableDelight`; user strength slider. |
| 3 | **Under-determined PBR from single artwork** | Medium | 13 grounded material presets + hybrid Lab/curvature segmentation + interactive per-zone overrides. |
| 4 | **Detail loss / silhouette faceting after `34×` decimation** | Medium | Feature-weighted decimation (`SHARP`/`SEAM`/`MATERIAL` delimiters) + `4K` normals + side-by-side high-vs-proxy wipe. |
| 5 | **Projection misses & inter-component bake bleed** | Medium | Smooth cage extrusion, bounded `max_ray_distance`, per-component isolated baking, sentinel retry + coverage overlay. |
| 6 | **Reference perspective mismatch / view seams** | Medium | `isotropic_multistart_iou`, manual alignment nudge, angle-weighted blending, Lab normalization, ΔE disagreement map. |
| 7 | **Zero interior references (Chest)** | Low–Med | Procedural wood PBR interior + supplemental user ref slot + explicit `procedural_material` provenance tag. |
| 8 | **Remaining Scout/Drake neck transitions visible under PBR** | Low–Med | Track as documented future organic-transition refinement; evaluate visually after 5A.2 before re-opening geometry. |
| 9 | **Cycles GPU VRAM spike or driver hang** | Low | `GpuResourceManager` sequential unload + automatic Cycles CPU fallback (`Ryzen 9 7900X`). |
| 10 | **Mixed licensing (`MV-Adapter` + SDXL / `Hunyuan3D`)** | Medium | Keep core 5A.1–5A.3 100% permissive/zero-weight; disclose code vs weights vs output licenses in Model Manager. |

### 14.3 Proposed Implementation Milestone Sequence

Designed to reach the **first fully textured, optimized Drake Creature C2 as early as Milestone 5A.2** without sacrificing reusable architecture:

| Milestone | Scope & Deliverables | Tangible Outcome |
| --- | --- | --- |
| **5A.1** — *Master Archival, Proxy, UV & Cycles Baking* | Promote 3 masters to `H:\Forge3D\Projects\` + restore `default_projects_dir`; `xatlas` (MIT) + Smart UV fallback; `mesh_prep.py`, `uv_unwrap.py`, `baking.py`, `texture_ops.py`; `ToolRegistry` handlers; Tier 1/2 tests. | Optimized proxies, UV layouts, and `2K/4K` Normal/AO/Curvature/MatID/Pos/Nrm maps baked for Drake, Scout & Chest. |
| **5A.2** — *Multi-View Ref Projection, Delighting, Unseen Fill, Zone PBR & Godot Export* | `projection.py`, `unseen_fill.py`, `presets.py`, `materials.py`, `godot_export.py`, `pipeline.py`; headless **Godot 4.7.2** import verification; standalone HTML proof report. | **First fully textured PBR Drake C2, Scout Human & Modular Treasure Chest** (incl. interior wood, lid pivot & lock-swap cache proof)! |
| **5A.3** — *Interactive Texture Studio & GL 3.3 Core PBR Viewport* | `mesh_loader.py`/`gl_viewport.py` GGX `sampler2D` PBR shader + channel modes; `Texture` tab (`texture_panel.py`), 2D UV/coverage preview, 3D click-to-edit material zones, undo/version history, Live Blender `Forge3D_Textured` sync; real-GPU desktop test. | Complete interactive artist-friendly Texture Studio inside Forge3D. |
| **5A.4** *(Optional, Approval-Gated)* — *AI Delighting & Pure-Diffusers Unseen Fill* | Model Manager manifests for `StableDelight` (`Apache 2.0`, `3.3 GB`) and/or pure-Diffusers `MV-Adapter` (`10.8 GB`, **zero `nvdiffrast`**) behind `GpuResourceManager` `"texture"` slot. | Optional AI boost for extreme lighting removal & unseen undersides. |
| **4.5C** *(Future)* | Shared `H:\Forge3D\ComponentLibrary\`, Geometry Nodes parametric assets, optional assisted segmentation. | Reusable modular asset ecosystem. |
| **5B** *(Future)* | Complete AI PBR synthesis (`StableMaterials`, optional future `Hunyuan3D-Paint` if hardware/license fits), cross-asset palette harmonization, 4K material library. | Full studio PBR material authoring. |

### 14.4 Decisions Requiring User Approval

| # | Decision | Recommended Option | Alternative |
| --- | --- | --- | --- |
| **D1** | **Pre-5A Master Archival & Settings Repair** | Copy the 3 assembled masters + graphs into permanent `H:\Forge3D\Projects\` with SHA-256 manifests and restore `default_projects_dir` to `H:\Forge3D\Projects`. | Keep referencing scratch folders in prior conversation artifact dir *(not recommended — volatile)*. |
| **D2** | **Primary Phase 5A Texturing Architecture** | **Deterministic-first** (Cycles High-to-Low Bake + Multi-View Ref Projection + Tier-A Delighting + Layered Unseen Fill + 13 Zone PBR Presets, `0 GB` downloads). | Skip deterministic projection and go straight to AI models. |
| **D3** | **UV Unwrapping Dependency (`xatlas`)** | Approve installing **`xatlas`** (MIT, verified `cp313` `win_amd64` wheel, `<20 MB`) in `.venv`, with Blender 5.2 Smart UV as automatic fallback. | Zero new pip installs — Blender 5.2 Smart UV only (`55–68%` packing efficiency). |
| **D4** | **Proxy Triangle Budgets** | **Drake `~70k`**, **Scout `~45k–50k` (`2.5×` head weight)**, **Treasure Chest `10k–14k` split per rigid part**. | Adjust experimental targets before 5A.1 runs. |
| **D5** | **Milestone Sequence & Godot Verification** | Approve **`5A.1 → 5A.2 [First Textured Drake/Scout/Chest] → 5A.3 [Texture Studio] → opt. 5A.4`** + configure existing Desktop **`Godot 4.7.2`** for headless import verification (no install). | Build Texture Studio UI before running the first Drake bake/projection proof. |
| **D6** | **Optional AI Enhancers (`5A.4`)** | Defer all model downloads until after reviewing 5A.2 visual quality; if desired later, approve `StableDelight` (`3.3 GB`, Apache 2.0) and/or pure-Diffusers `MV-Adapter` (`10.8 GB`, **zero `nvdiffrast`**). | Pre-approve downloading `StableDelight` now / test alternative AI models later. |

| **14.3 / 5A.1 Status** | **COMPLETE & VERIFIED (2026-12-26)** |
| --- | --- |
| **Permanent Masters (`H:\Forge3D\Projects\`)** | `Drake_C2_Master` (`75a5146186a0c72c…`, 25 files), `Scout_Human_Master` (`8e0d2caeb1b4585a…`, 26 files), `Treasure_Chest_Modular_Master` (`655815c9f47d699d…`, 24 files). Zero `.gemini`/temp path leaks; `%APPDATA%\Forge3D\settings.json` backed up (`settings.pre_5a1.json.bak`) & restored to `H:\Forge3D\Projects` + `Godot_v4.7.2-stable_win64_console.exe`; `tests/conftest.py` isolates `FORGE3D_CONFIG_DIR`. |
| **Empirical Blender 5.2 Findings** | (1) `DecimateModifier.delimit` (`SHARP`/`SEAM`/`MATERIAL`/`UV`) has **no effect in `COLLAPSE` mode** (only `DISSOLVE`); feature weighting uses calibrated continuous `Forge3D_DecimateProtect` (`invert_vertex_group=True`, `vg_factor=0.22–0.25`). (2) Cycles **`CUDA` outperforms `OPTIX`** (`0.22s` vs cold JIT stall `>115s` & `65.9%` flat-box coverage). (3) `trimesh` drops `TEXCOORD_0` when a GLB primitive has no material (`export_materials="EXPORT"` fixes Smart UV round-trip). (4) Blender initializes cleared bake buffers with `alpha=1.0` — ray coverage MUST inspect RGB luminance only. |
| **Actual `xatlas 0.0.11` (MIT) Measurements** | Lower packing efficiency than generic `70–82%` estimates due to dense organic charts + resolution-scaled padding: **Drake 4K `46.5%`** (`626` islands, `ov=0.0007%`, `degen=0`, `13.5s`), **Scout 2K `50.5%`** (`489` islands, `ov=0.0048%`), **Chest 2K `53.0%` mean** (box `53.9%`, lid `56.4%`, lock `48.8%`). |
| **Drake C2 Budget Recommendation (`35k`/`70k`/`120k`)** | **`drake_70k` (`70,000t`, `33.9×`, `sil_iou=0.99721`, `p95=0.0294% diag`, `1.26 MB`)** — indistinguishable from `120k` (`sil_iou=0.99761`, `2.16 MB`) under `4K` normals while visibly sharper than `35k` (`sil_iou=0.99627`, `p95=0.0441%`). True RGB ray coverage: **`99.993%`** (`563` missed px / `7.80M` island px, `CUDA`, `111.7s`, `2,650 MiB` VRAM). |
| **Scout & Treasure Chest + Godot 4.7.2** | **Scout `48,000t`** (`13.9×`, `sil_iou=0.99621`, `p95=0.0228%`, `99.993%` cov, `49.5s`). **Chest `11,998t`** (`51.7×`, 3 rigid objs: `5,533`/`4,123`/`2,342t`, `sil_iou=0.99741`, isolated 2K cov `99.901%–99.969%`, `0°/35°/70°` hinge pivot & lock swap verified). **Godot `4.7.2.stable.official.ed1daf0bf`**: both Drake & modular Chest **`structural_glb_ok=True` & `godot_engine_import_ok=True` (`0` errors, UVs/normals/tangents/normal_mats verified)**. |
| **Next Step** | Review **Milestone 5A.2.1** results (`milestone5a2_1_report.html`) before approving **Milestone 5A.3** (Texture Studio UI & GL 3.3 Core PBR viewport). **Do NOT start 5A.3 until approved.** |

### 14.5 Milestone 5A.2.1 Closure — Texture Fidelity, Projection Accuracy & Material Integrity (2026-12-27)

- **Root Causes Diagnosed & Fixed (Zero Asset-Specific Hardcoding)**:
  1. **Uniform Cage Self-Intersection (`25–38 mm`)**: Pure-NumPy analytical UV rasterizer (`src/forge3d/texturing/uv_raster.py`, `p99=0.70–0.89 mm`) + BVH-clamped adaptive safe cage (`adaptive_cage=True`) + `sanitize_baked_normal_and_ao()` eliminated **100%** of inverted normals (`B<0.45`: Scout `36,925 → 0`, Drake `145,285 → 0`, Chest `29,527 → 0`) while retaining `98.84%–99.99%` coverage.
  2. **Clip-Boundary Registration Squash**: Added universal analytical `clip_side` detection & cut-plane-masked registration in `projection.py` (`PlaneDomain`-clipped meshes vs unclipped standalone bust refs). Scout `head:front` IoU rose to **`0.9588`** (`back=0.9518`, `left=0.9530`, `right=0.9397`), completely eliminating the double-eye illusion.
  3. **`xatlas` UV-Split Island Filtering Bug**: Fixed `_keep_largest_island_bm()` in `texture_ops.py` to weld connectivity via a non-mutating spatial coordinate hash instead of naive `bmesh` edge traversal.
  4. **Multi-View Disagreement Averaging**: Upgraded `projection_mode="dominant_view"` to smooth Hermite-weighted softmax partitioning with lab-ΔE attenuation.
  5. **Treasure Chest Floating & Ghost Lock**: Non-destructive `align_rigid_attachment_to_socket()` (`src/forge3d/texturing/assembly_align.py`, `Δ=[-0.2045, 0.0, -0.1354] m`) + host `occluder_mask` exclusion (`Root=6.60%`, `Lid=1.78%` excluded behind lock; fixed `object_filter=None` skip bug).
  6. **Material Classification & Calibrated Color Parity**: Bilateral Lab pre-smoothing + specular-invariant metal luma downweighting + speckle cleanup; calibrated Blender EEVEE (AgX) ↔ Godot 4.7.2 Vulkan Forward+ (ACES) neutral studios with 4 reference spheres (`BL=46.4` vs `GD=47.9`, `3.2%` backdrop match).
- **Honest Visual Acceptance Classifications** *(standalone embedded HTML: `milestone5a2_1_proof/milestone5a2_1_report.html`, `16.71 MB`)*:
  - **Scout Human (`48k`, `2K`, `9.28 MB`)**: **`VISUALLY PASSED WITH LIMITATIONS`** (double-eye duplication gone; dark shadow inside deep sculpted eye sockets, minor brow-tail/hairline transition patch, pre-existing subtle horizontal neck seam).
  - **Drake Creature C2 (`70k`, `4K`, `30.00 MB`)**: **`VISUALLY PASSED WITH LIMITATIONS`** (clean ivory horns, crisp scales/armor/leather/buckle/claws; recessed/dimmer orange eyes, minor curved-edge zone quirks, pre-existing neck-to-torso indentation).
  - **Treasure Chest Modular (`12k`, `2K`, `18.77 MB`)**: **`VISUALLY PASSED WITH LIMITATIONS`** (centered flush lock, zero ghost lock, clean swap & articulation; subtle diamond procedural-fill boundary on inside front wall when opened, slightly brighter ACES wood highlights in Godot).
- **AI-Assisted Texturing Feasibility (Research Only — Zero Downloads)**: `StableDelight` (`Apache 2.0`, `~3.3 GB`, pure Diffusers) recommended as optional 5A.4 delighter; pure-Diffusers `MV-Adapter` (`Apache 2.0` + SDXL `OpenRAIL++-M`, `~10.8 GB`, **skip `nvdiffrast`**) recommended for optional unseen-view synthesis; `Hunyuan3D-Paint / 2.1` deferred due to Tencent Community License EU/UK/KR exclusions, `1M MAU` cap, and Windows rasterizer friction.
- **Verification**: `175 passed, 1 skipped` full offscreen pytest (`187.04s`) + `3 passed` real-GPU GL (`7.15s`), Godot 4.7.2 `import_ok=True` (`0` errors) on all 3 assets, all immutable masters/`phase5a1_v01`/`phase5a2_v01`/`GodotShowcase_Phase5A2`/`settings.json` intact, `0` orphaned processes.
