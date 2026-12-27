# Forge3D — R2 AI-Assisted Texturing Technical Preparation & Comparison Plan

> **Status**: **Research & Technical Preparation ONLY** (Zero models downloaded, zero packages installed, zero CUDA Toolkits installed, zero existing environments modified)  
> **Date**: 2026-12-27  
> **Approval Gate**: Actual downloads, installations, and R2 integration require **explicit user authorization** following visual review of R1 results.  
> **Evidence Tags**: **`[V]`** = Verified directly against official repo / Hugging Face card / local probe · **`[E]`** = Engineering estimate · **`[CW]`** = Community-reported workaround.

---

## 1. Verified Host Environment & Existing Runtime Readiness

Verified directly on this machine (2026-12-27):

| Component | Verified Value | Tag |
| --- | --- | :---: |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (`16,376 MiB` VRAM, driver `595.79`, CC 8.9) | `[V]` |
| CPU / RAM | AMD Ryzen 9 7900X (12c/24t) / 32 GB DDR5 (`31.1 GB` usable) | `[V]` |
| Free Storage | `C:` `162.4 GB` · `D:` `831.7 GB` · **`H:` `1,833.6 GB`** | `[V]` |
| Desktop `.venv` | Python `3.13.3`, OpenCV `5.1.0` (`DISOpticalFlow_create=True`), `xatlas 0.0.11`, zero PyTorch | `[V]` |
| AI Worker `.venv-ai` | Python `3.13.3`, PyTorch `2.14.1+cu126`, **`diffusers 0.43.0`** (`MarigoldIntrinsicsPipeline=True`), `hy3dgen 2.0.2` | `[V]` |
| Blender / Godot | Blender `5.2.3 LTS` / Godot `4.7.2.stable.official.ed1daf0bf` | `[V]` |
| C++ / CUDA Build | Visual Studio 2022 MSVC `14.44` present; **`nvcc` / `cmake` / `ninja` NOT on PATH** | `[V]` |
| Python Launcher | Python `3.13` and `3.15` installed (no `3.10`/`3.11` yet — allowed in isolated venvs per **D4**) | `[V]` |

> **Key Local Finding `[V]`**: `.venv-ai` **already ships `diffusers 0.43.0` with `MarigoldIntrinsicsPipeline`**. Zero PyTorch upgrade or C++ compilation is required to test Marigold-IID Lighting/Appearance in an isolated worker (we still recommend keeping `.venv-ai` untouched and creating a dedicated `.venv-tex` only if pinning differs, per **D4**).

---

## 2. Comprehensive Evaluation of Candidate AI Texturing Technologies

| Attribute | Marigold-IID Lighting v1.1 (`prs-eth/marigold-iid-lighting-v1-1`) | Marigold-IID Appearance v1.1 (`prs-eth/marigold-iid-appearance-v1-1`) | StableDelight (`Stable-X/yoso-delight-v0-4-base`) | MV-Adapter `ig2mv_sdxl` (Pure-Diffusers Diffusion Stage ONLY) | Hunyuan3D-Paint 2.0 (+ Delight v2.0) (`tencent/Hunyuan3D-2`) |
| --- | --- | --- | --- | --- | --- |
| **Intended Functionality** | Decomposes 2D ref view into `Albedo`, `Diffuse Shading`, and `Non-diffuse Residual` (`I = A × S + R`) `[V]` | Decomposes 2D ref view into `Albedo`, `Roughness`, and `Metallicity` `[V]` | Single-step diffusion specular glare & reflection removal `[V]` | Geometry-conditioned 6-view consistent RGB synthesis (fed by Forge3D normal/pos renders) `[V]` | Mesh-conditioned multi-view RGB texture painting (+ optional 512² delighter) `[V]` |
| **Expected Improvement over R1** | **High** — removes baked shadows & key lighting that cause double-darkening `[E]` | **High** — replaces color-clustering material heuristics with learned roughness/metal cues `[E]` | **Medium–High** — crisp specular glare removal (copper armor, metals); does NOT remove diffuse cast shadows `[E]` | **High** — synthesizes mutually consistent unseen backs/sides/crevices without `nvdiffrast` `[E]` | **High** — strong native 3D texture completion on complex organic/stylized assets `[E]` |
| **Exact Model Weights** | `prs-eth/marigold-iid-lighting-v1-1` (UNet/VAE/TextEnc `.safetensors`, ~0.9B params) `[V]` | `prs-eth/marigold-iid-appearance-v1-1` (UNet/VAE/TextEnc `.safetensors`, ~0.9B params) `[V]` | `Stable-X/yoso-delight-v0-4-base` (UNet/VAE custom diffusers snapshot) `[V]` | `huanngzh/mv-adapter` (`mvadapter_ig2mv_sdxl.safetensors`) `[V]` | `tencent/Hunyuan3D-2`: `hunyuan3d-paint-v2-0` (1.3B) + opt. `hunyuan3d-delight-v2-0` (1.3B) `[V]` |
| **Additional Dependencies** | Pure `diffusers` (`MarigoldIntrinsicsPipeline`) `[V]` | Pure `diffusers` (`MarigoldIntrinsicsPipeline`) `[V]` | Custom `YosoDelightPipeline` wrapper (`diffusers`, `xformers` opt.) `[V]` | `stabilityai/stable-diffusion-xl-base-1.0` + `madebyollin/sdxl-vae-fp16-fix` `[V]` | **`custom_rasterizer` CUDA extension** + `DifferentiableRenderer` (`nvcc` compile!) `[V]` |
| **Download Size** | ~`2.0–2.5 GB` fp16 `[E]` | ~`2.0–2.5 GB` fp16 `[E]` | ~`3.1–3.3 GB` `[V]` | ~`10.8 GB` (`3.6` adapter + `6.9` SDXL + `0.33` VAE) `[V]` | ~`8.6 GB` paint (+ `4.0 GB` delight) `[V]` |
| **Installed Storage** | ~`2.5 GB` (shares `.venv-ai` or ~`5 GB` new venv) `[E]` | ~`2.5 GB` `[E]` | ~`3.3 GB` `[E]` | ~`11 GB` `[E]` | ~`12.6 GB` + ~`3–5 GB` CUDA Toolkit 12.6 `[E]` |
| **Native / Optimized VRAM** | ~`6–8 GB` fp32 → **`4–6 GB` fp16/bf16** `[V/E]` | ~`6–8 GB` fp32 → **`4–6 GB` fp16/bf16** `[V/E]` | **`~6–10 GB` fp16** `[E]` | `>16 GB` stock → **`~9–12 GB` w/ CPU offload + VAE tiling/fp16-fix** `[V/E]` | ~`14–16 GB` paint (`16 GB` total README) `[V]` |
| **Expected System RAM** | ~`6 GB` `[E]` | ~`6 GB` `[E]` | ~`6–8 GB` `[E]` | ~`14–18 GB` w/ offload `[E]` | ~`16–20 GB` `[E]` |
| **Windows / Python / PyTorch** | Native Win11; Py 3.10–3.13; PyTorch `2.x` + `diffusers 0.43.0` (`[V]` already present!) | Native Win11; Py 3.10–3.13; PyTorch `2.x` + `diffusers 0.43.0` `[V]` | Native Win11; Py 3.10–3.13; pure Python/diffusers `[CW/E]` | Native Win11 **for diffusion stage only** (upstream `texture_pipeline` needs Linux `cvcuda` & `nvdiffrast` — **skip!**) `[V]` | Painful native build: requires **CUDA Toolkit 12.6 (`nvcc`)** + MSVC 2022 `x64 Native Tools` `[V]` |
| **Compiler / 3rd-Party Rasterizer** | **None** `[V]` | **None** `[V]` | **None** `[V]` | **None** (uses Forge3D's own projector + `uv_raster.py`) `[V]` | Requires `custom_rasterizer` compile (`nvcc` missing!) `[V]` |
| **License (Code / Weights / Output)** | **CreativeML Open RAIL++-M** `[V]` | **CreativeML Open RAIL++-M** `[V]` | **Apache-2.0** `[V]` | Adapter: **Apache-2.0**; SDXL base: **Open RAIL++-M** `[V]` | **Tencent Hunyuan Community License** `[V]` |
| **Commercial / Output / Regional Limits** | Commercial OK w/ standard RAIL++ use-based restrictions; **no EU/UK/KR ban** `[V]` | Same Open RAIL++-M `[V]` | Permissive commercial OK; no regional ban `[V]` | Commercial OK under Apache-2.0 / RAIL++ restrictions; no regional ban `[V]` | **EXCLUDES EU, UK & South Korea** (incl. outputs!); >1M MAU needs license; outputs can't train non-Hunyuan AI `[V]` |
| **Maintenance Risk** | Low (first-party `diffusers`) | Low (first-party `diffusers`) | Low–Medium (small wrapper repo) | Medium (diffusion stage clean; skip upstream rasterizer) | **High** (custom CUDA build breaks across PyTorch/CUDA bumps) |
| **Install Complexity** | **Trivial** (weights only) | **Trivial** (weights only) | Low | Low–Medium | **High** (CUDA Toolkit + C++ compile) |
| **Local 16 GB Confidence** | **Very High** | **Very High** | **High** | **Medium–High** | **Medium–High** (after CUDA build) |

### Additional Alternatives Evaluated & Status

| Candidate | Functionality | License & Host Notes | R2 Decision |
| --- | --- | --- | --- |
| **LaMa (`big-lama`)** | UV seam / tiny-hole neural inpainting (~0.2 GB, ~1 GB VRAM) | **Apache-2.0** `[V]` | Optional tiny add-on later (R3) |
| **Real-ESRGAN** | 2×/4× ref view upscaling (~64 MB, ~1–2 GB VRAM) | **BSD-3** `[V]` | Optional tiny add-on later (R3) |
| **Hunyuan3D-2.1 Paint (PBR)** | 4K Albedo + Rough/Metal (`21 GB` stock `[V]`; `mmgp` offload `[CW]`) | **Tencent Community** (EU/UK/KR ban); Py 3.10 pins + HF SD2.1 config 401 `[CW]` | **Defer** (high friction + deepens Tencent license) |
| **TRELLIS.2-4B** | Native O-Voxel PBR geometry+texture (`24 GB` @1024³ `[V]`, `16 GB` @512³) | Weights **MIT**, **but `nvdiffrast` is NC** & DINOv3 gated `[V]` | **Defer to Strategy C / R8+** (Decision D10) |
| **Step1X-3D** | Geometry + SDXL texture (`27–32 GB` VRAM + `64 GB` RAM `[V]`) | **Apache-2.0** `[V]` | **Exclude** (exceeds 16 GB VRAM / 32 GB RAM) |
| **Material Anything** | Mesh-to-PBR diffusion (`16–24 GB` VRAM `[E]`) | Research / Academic (verify HF card before use) | **Watchlist only** |
| **FLUX.1-dev Fill / SUPIR / RGB↔X / Chord** | Inpainting / delight / PBR | **Non-commercial** `[V]` | **Exclude** |

---

## 3. Smallest Practical R2 Installation Recommendation

Aligned with **Decision D1 (Strategy B)** and **Decision D2 (prefer permissive licenses, do NOT deepen Tencent license exposure without review)**:

### Recommended Tier **R2-A — Permissive Core** *(Recommended First Approval — Zero Compilers, Zero CUDA Toolkit, Zero Tencent Deepening)*
1. **`prs-eth/marigold-iid-lighting-v1-1`** (~`2.0–2.5 GB`, Open RAIL++-M) — true intrinsic albedo/shading/residual delighting.
2. **`prs-eth/marigold-iid-appearance-v1-1`** (~`2.0–2.5 GB`, Open RAIL++-M) — learned roughness & metallic estimation.
3. **`huanngzh/mv-adapter` (`mvadapter_ig2mv_sdxl.safetensors`)** + **`stabilityai/stable-diffusion-xl-base-1.0`** + **`madebyollin/sdxl-vae-fp16-fix`** (~`10.8 GB`, Apache-2.0 + Open RAIL++-M) — **pure-Diffusers multi-view synthesis ONLY** (projected through Forge3D's own `uv_raster.py` + `projection.py`; **zero `nvdiffrast`**, **zero `cvcuda`**).
- **Total Download**: **~`15–16 GB`** (fits effortlessly on **`H:` with `1,833.6 GB` free**).
- **Total New System Installs**: **ZERO** (no CUDA Toolkit, no MSVC compile, no system Python change; uses existing isolated `.venv-ai` or a fresh `.venv-tex` pinned to Python 3.11 per **D4**).

### Optional Tier **R2-B — Only If Specular Glare Survives Marigold-IID**
- **`Stable-X/yoso-delight-v0-4-base`** (~`3.3 GB`, Apache-2.0). Wait until R2-A results are inspected before downloading (avoids redundant delighters).

### Optional Tier **R2-C — Only If User Accepts Deepening Tencent License & Installing CUDA Toolkit 12.6**
- **`hunyuan3d-paint-v2-0`** (+`8.6 GB`, Tencent Community License excluding EU/UK/KR) + CUDA Toolkit 12.6 (`~3–5 GB`). Only pursue if **R2-A** MV-Adapter hybrid texturing loses clearly in the Drake V0–V4 blind comparison.

---

## 4. Isolated Worker Architecture Readiness (Existing Code Verified)

Forge3D already has the exact security and residency infrastructure needed for R2 — **zero architecture rebuild required**:

- **Abstract Adapter & Schemas**: Implemented in [`src/forge3d/texturing/ai_worker_interface.py`](src/forge3d/texturing/ai_worker_interface.py) (`IsolatedTextureWorkerSpec`, `DelightRequest/Response`, `MaterialEstimateRequest/Response`, `MultiviewSynthRequest/Response`, `TextureAiBackendAdapter`).
- **GPU Residency**: Reuses `GpuResourceManager` (`src/forge3d/hardware/gpu_manager.py`), whose `"texture"` slot automatically unloads `"generation"` (`Hunyuan3D-2mv`) or `"vision"` (`Qwen3-VL-8B`) workers before allocating VRAM (`2,048 MiB` reserve) and handles CUDA OOM without silently switching models.
- **IPC & Strict Offline Security**: Mirrors `src/forge3d/generation/worker_server.py` (`127.0.0.1` ephemeral port `port=0`, 256-bit `hmac.compare_digest` token, `FORGE3D_STRICT_OFFLINE=1` socket guard, `HF_HUB_OFFLINE=1`, `FORGE3D_PARENT_PID` watchdog).
- **Per-Worker Python Pinning (Decision D4)**: Desktop `.venv` stays on Python `3.13`; future `.venv-tex` (or `.venv-mvadapter`) can pin Python `3.11` / `torch` independently without touching `.venv` or `.venv-ai`.

---

## 5. R2 Drake Texture Comparison Plan (V0–V4)

**Fixed Inputs (NEVER regenerate geometry during texture comparison)**:
- Geometry: `H:\Forge3D\Projects\Drake_C2_Master\textures\phase5a1_v01\uv_4k\drake_70k_uv.glb` (`70,000` tris)
- Cached clean bakes: `textures\phase5a2_1_v01\bakes_clean_4k\`
- References: 4 global Drake + 4 dedicated Drake Head PNGs
- Evaluation harness: `scripts/forge3d_eval.py --assets drake --tag r2_v0X` (identical cameras, novel 3/4, rear, elevated, low-angle, gameplay distance, close-ups, Blender + Godot 4.7.2 AgX + 4 calibration spheres)
- **Eye geometry rule**: Evaluate procedural eyeball insertion separately (isolated A/B toggle) so texture rankings are never confounded by geometry changes.

| Variant | Pipeline Description | Downloads Needed | Primary Metric / Question |
| --- | --- | :---: | --- |
| **V0** | Preserved `phase5a2_1_v01` baseline | None | Historical reference baseline |
| **V1** | Corrected **R1** stylized pipeline (primary-view + AO policy + auto-zones + calibrated parity) | None | Best zero-download baseline |
| **V2** | V1 + **Marigold-IID Lighting** per-view albedo + **Marigold-IID Appearance** roughness/metal | ~`4–5 GB` | Does learned delighting/PBR beat R1 heuristics? |
| **V3** | Pure **AI-generated** texture views (`MV-Adapter ig2mv_sdxl`, or opt. `Hunyuan3D-Paint 2.0`), baked via Forge3D `uv_raster.py` | ~`10.8 GB` | How good is pure generative 3D consistency & unseen fill? |
| **V4** | **Hybrid**: V2 high-confidence photo texels + V3 generative fill for low-confidence/unseen texels, Lab color-matched & feathered | Same as V2 + V3 | Best reference fidelity **plus** coherent unseen backs/sides? |

**Scoring & Go/No-Go Rule**:
- Evaluate: visual quality (blind ranking by user across novel views + close-ups), reference fidelity (masked SSIM + front/3Q identity), novel-view consistency, material accuracy (copper/scales/ivory/leather/buckles), unseen surface completion, wall time, peak VRAM, peak RAM, and commercial suitability.
- **Stop after 2 strikes** if a variant introduces unrecoverable artifacts or fails to beat V1 clearly in blind user ranking.

---

## 6. Recommended R2 Implementation Sequence (Post-Approval)

1. **User approves** R2-A (~`15–16 GB` to `H:\Forge3D\Models\`) and confirms target worker venv (`.venv-tex` Python 3.11 or reuse `.venv-ai` if zero conflicts).
2. Add verified SHA-256 manifests for approved models in `src/forge3d/models/catalog.py` (with license/territory disclosures).
3. Implement `src/forge3d/texturing/texture_worker_server.py` (copying `worker_server.py` loopback+HMAC+offline template) + concrete `MarigoldIidAdapter` and `MvAdapterSdxlAdapter` subclassing `TextureAiBackendAdapter`.
4. Run `scripts/forge3d_eval.py --assets drake` sequentially for **V2 → V3 → V4** against cached **V0** & **V1**; capture compact PNG comparison sheet + JSON metrics.
5. User blind-ranks **V0–V4** → select winning texturing engine for **R3 (End-to-End Hero Drake)**.
