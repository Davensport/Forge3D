# Forge3D Dependencies & Compatibility Matrix

## 1. Verified Host Environment (Measured 2026-12-25)

| Component | Detected Value |
| --- | --- |
| OS | Microsoft Windows 11 Home 10.0.26300 (64-bit) |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (16,376 MiB VRAM, Compute Cap 8.9) |
| NVIDIA Driver | 595.79 (CUDA Driver Version 13.2) |
| CPU | AMD Ryzen 9 7900X (12 cores / 24 threads) |
| System RAM | 31.1 GB usable (32 GB DDR5) |
| Storage Free | `C:` 162.4 GB, `D:` 831.7 GB, `H:` 1,833.6 GB *(re-verified 2026-12-27)* |
| Blender | Blender 5.2.3 LTS (`C:\Program Files\Blender Foundation\Blender 5.2\blender.exe`) |
| Blender Python | 3.13.13 |
| Desktop Python | 3.13.3 (`C:\Users\Dylan\AppData\Local\Programs\Python\Python313\python.exe`) |
| Other Python | 3.15.2 (default on `PATH` — intentionally **not** used for `.venv`) |
| Git | 2.56.1.windows.1 (via GitHub Desktop) |
| C++ Build Tools | Visual Studio Community 2022 (`17.14.19`), MSVC `14.44.35207` |
| WSL2 | `wsl.exe` present; no distro / WSL subsystem installed yet |
| `nvcc`/`cmake`/`ninja` | Not on `PATH` |

## 2. Phase 1 Desktop Environment (`d:\Forge3D\.venv`)

| Package | Version Constraint | Latest Verified Wheel (Py 3.13) | Purpose |
| --- | --- | --- | --- |
| `PySide6` | `>=6.7,<7.0` | `6.12.1` | Native Windows desktop UI & OpenGL widget |
| `PyOpenGL` | `>=3.1.7` | `4.0.0` | OpenGL bindings for interactive 3D viewport |
| `numpy` | `>=2.0` | `2.5.5` | Matrix math, mesh arrays, image buffers |
| `trimesh` | `>=4.4` | `5.2.6` | GLB/OBJ/STL loading & mesh inspection |
| `opencv-python` | `>=4.10` | `5.1.0.95` | Reference image crop/rotate/GrabCut/alignment |
| `Pillow` | `>=10.4` | `13.0.0` | Reference image I/O, alpha, thumbnails |
| `pydantic` | `>=2.7,<3.0` | `2.14.4` | Structured schema & IPC parameter validation |
| `psutil` | `>=6.0` | `7.2.2` | CPU/RAM telemetry & PID-scoped process control |
| `xatlas` | `>=0.0.11` | `0.0.11` *(MIT, `cp313` `win_amd64`, `207 kB`)* | Fast automatic UV chart parameterization & packing (Phase 5A.1) |
| `pytest` *(dev)* | `>=8.0` | `9.2.0` | Automated unit & Blender integration tests |
| `pytest-qt` *(dev)* | `>=4.4` | `4.5.0` | Offscreen PySide6 widget smoke testing |

## 3. Blender 5.2.3 LTS API Compatibility Notes

Verified directly against the installed `blender.exe`:

- `bpy.ops.export_scene.gltf`: Present (GLB/glTF export).
- `bpy.ops.wm.obj_import` / `bpy.ops.wm.obj_export`: Present.
- `bpy.app.timers`: Present (used for non-blocking main-thread IPC dispatch in Live GUI mode).
- `bpy.ops.object.shade_smooth_by_angle`: Present.
- `Material.use_nodes = True`: Triggers `DeprecationWarning` (scheduled for removal in Blender 6.0). Forge3D guards with `if not getattr(mat, "node_tree", None): mat.use_nodes = True`.
- `Principled BSDF` sockets verified: `'Base Color'`, `'Metallic'`, `'Roughness'`, `'IOR'`, `'Alpha'`, `'Transmission Weight'`, `'Coat Weight'`, `'Specular IOR Level'`, `'Emission Color'`, `'Emission Strength'`.

## 4. Phase 2 Isolated AI Worker Environment (`d:\Forge3D\.venv-ai`)

Verified installed on this host (Python 3.13.3, **4.83 GiB** disk usage; desktop `.venv` remains **0.89 GiB** untouched):

| Package | Installed Version | Purpose |
| --- | --- | --- |
| `torch` / `torchvision` | `2.14.1+cu126` / `0.29.1+cu126` | CUDA 12.6 GPU inference (verified `CUDA=True` on RTX 4070 Ti SUPER) |
| `hy3dgen` | `2.0.2` (`--no-deps` from `Tencent-Hunyuan/Hunyuan3D-2`) | `Hunyuan3DDiTFlowMatchingPipeline`, `ShapeVAE`, `DinoImageEncoderMV`, `MCSurfaceExtractor` |
| `diffusers` / `transformers` / `accelerate` | `0.43.0` / `5.27.1` / `1.16.0` | Flow-matching scheduler, DINOv2 encoder, CPU offload hooks |
| `safetensors` / `huggingface_hub` | `0.8.0` / `2.8.0` | Safe weight loading (`from_single_file`, `HF_HUB_OFFLINE=1`) |
| `scikit-image` / `scipy` | `0.26.0` / `1.18.1` | Marching-cubes surface extraction (`mc_algo='mc'`) |
| `einops` / `omegaconf` / `PyYAML` / `tqdm` | `0.8.2` / `2.4.0` / `6.0.5` / `4.70.2` | Model config & tensor ops |
| `trimesh` / `pymeshlab` / `opencv-python` / `Pillow` | `5.2.6` / `2025.7.post1` / `5.1.0.95` / `13.0.0` | Mesh export & reference loading |

> **Model weights are NOT yet downloaded.** See [MODEL_SETUP.md](MODEL_SETUP.md) for exact `tencent/Hunyuan3D-2mv` file manifests (`4.59 GiB`), SHA-256 checksums, and license details.

## 4b. Milestone R2-A Isolated Texture AI Worker Environment (`d:\Forge3D\.venv-tex`)

Verified installed on this host (Python `3.13.3`, PyTorch `2.14.1+cu126`; `.venv` and `.venv-ai` untouched; **zero `nvdiffrast`, zero `cvcuda`, zero CUDA Toolkit**):

| Package / Model | Version / Size | License | Purpose |
| --- | --- | --- | --- |
| `torch` / `torchvision` | `2.14.1+cu126` / `0.29.1+cu126` | BSD-3 | CUDA 12.6 GPU inference |
| `diffusers` / `transformers` / `accelerate` | `0.43.0` / `5.27.1` / `1.16.0` | Apache 2.0 | `MarigoldIntrinsicsPipeline`, SDXL backbone, safetensors loading |
| `mvadapter` (pure-Python `--no-deps`) | `0.1.0` | MIT | `MVAdapterI2MVSDXLPipeline`, `DecoupledMVRowColSelfAttnProcessor2_0`, `ShiftSNRScheduler` |
| `marigold-iid-lighting-v1-1` (`H:\Forge3D\Models\`) | `2.404 GiB` fp16 | CreativeML Open RAIL++-M | Intrinsic Albedo, Shading, Residual decomposition |
| `marigold-iid-appearance-v1-1` (`H:\Forge3D\Models\`) | `2.404 GiB` fp16 *(0.790 GiB deduped)* | CreativeML Open RAIL++-M | Intrinsic Albedo, Roughness, Metallicity estimation |
| `mv-adapter-ig2mv-sdxl` (`H:\Forge3D\Models\`) | `3.355 GiB` | Apache 2.0 | Geometry-conditioned 6-view SDXL adapter |
| `sdxl-base-1-0` (`H:\Forge3D\Models\`) | `6.309 GiB` minimal fp16 | CreativeML Open RAIL++-M | SDXL base backbone (skips onnx/flax/openvino/fp32/stock vae) |
| `sdxl-vae-fp16-fix` (`H:\Forge3D\Models\`) | `0.312 GiB` | MIT | Numerically stable FP16 SDXL VAE |

## 5. Additional Researched Local AI Candidates (Catalog Only)

| Candidate | Repository | Views | Est. VRAM | License | Windows Notes |
| --- | --- | --- | --- | --- | --- |
| **Hunyuan3D-2mv (Shape)** *(Primary)* | `Tencent-Hunyuan/Hunyuan3D-2` | 1–4 views | ~6–10 GB | Tencent Hunyuan 3D Community License *(note regional terms)* | Ready in `.venv-ai`; awaiting weight download approval |
| **Hunyuan3D-2mv Turbo** *(Optional)* | `Tencent-Hunyuan/Hunyuan3D-2` | 1–4 views | ~6–10 GB | Tencent Hunyuan 3D Community License | Guidance-distilled fast variant; optional |
| **Hunyuan3D-Paint (Texture)** | `Tencent-Hunyuan/Hunyuan3D-2` | Multi-view | ~12–16 GB | Tencent Hunyuan 3D Community License | Deferred to Phase 5; custom rasterizer needs MSVC + CUDA |
| **TRELLIS (v1)** | `microsoft/TRELLIS` | Single | ~16 GB | MIT *(note `nvdiffrast` terms)* | Future adapter; WSL2 preferred |
| **TripoSG** | `VAST-AI-Research/TripoSG` | Single | ~8–16 GB | MIT | Future commercial-friendly adapter |
| **Step1X-3D** | `stepfun-ai/Step1X-3D` | Single | ~16 GB | Apache 2.0 | Future commercial-friendly adapter |
| **ComfyUI Local Backend** | `comfyanonymous/ComfyUI` | Configurable | Backend-dependent | GPL-3.0 | Option B alternative (not selected for Phase 2) |

## 6. Phase 3 Local Vision-Language Model Research (Verified 2026-12-26)

| Candidate | Official Source | Format / Quant | Exact Download | Est. VRAM (16K ctx) | License | Windows Status |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Qwen3-VL 8B Instruct (GGUF Q8_0)** *(Primary Recommended)* | `Qwen/Qwen3-VL-8B-Instruct-GGUF` | Q8_0 LLM + F16 `mmproj` | **9.19 GiB** (`9,868,549,280` B) | ~10.8–12.0 GiB | Apache 2.0 | Supported via prebuilt `llama.cpp` CUDA 12.4 (`b13718`, MIT) |
| **Qwen3-VL 8B Instruct (GGUF Q4_K_M)** *(Lighter 8B)* | `Qwen/Qwen3-VL-8B-Instruct-GGUF` | Q4_K_M LLM + F16 `mmproj` | **5.76 GiB** (`6,186,814,624` B) | ~7.0–8.5 GiB | Apache 2.0 | Supported via `llama.cpp` CUDA 12.4 |
| **Qwen3-VL 4B Instruct (GGUF Q8_0)** *(Compact)* | `Qwen/Qwen3-VL-4B-Instruct-GGUF` | Q8_0 LLM + F16 `mmproj` | **4.77 GiB** (`5,116,586,400` B) | ~6.0–7.0 GiB | Apache 2.0 | Supported via `llama.cpp` CUDA 12.4 |
| **Qwen3-VL 4B Instruct (BF16)** *(Alt Backend)* | `Qwen/Qwen3-VL-4B-Instruct` | BF16 safetensors | **8.28 GiB** | ~9.5–11.0 GiB | Apache 2.0 | Supported via optional `.venv-vision` |
| **Qwen3-VL 8B Instruct (FP8)** *(Rejected on Win)* | `Qwen/Qwen3-VL-8B-Instruct-FP8` | FineGrainedFP8 | 9.88 GiB | ~10.6 GiB | Apache 2.0 | **Rejected**: requires `triton` + online Hub kernel download (breaks strict offline Windows isolation) |
| `llama.cpp Runtime (CUDA 12.4 Win x64)` | `ggml-org/llama.cpp` (`b13718`) | Prebuilt zips (`llama` + `cudart`) | **747.5 MiB** (`783,847,008` B) | — | MIT *(+CUDA EULA)* | Verified compatible with RTX 4070 Ti SUPER (CC 8.9, CUDA Driver 13.2) |

## 7. Proposed R2 AI Texturing Stack *(NOT Installed — Pending Explicit User Approval)*

See [`R2_AI_TEXTURING_PREP.md`](R2_AI_TEXTURING_PREP.md) for full verified technical analysis, VRAM/RAM budgets, compiler requirements, and licensing.

| Tier | Candidate | Purpose | Est. Download | License | Status |
| --- | --- | --- | ---: | --- | --- |
| **R2-A** *(Recommended)* | `prs-eth/marigold-iid-lighting-v1-1` | Intrinsic albedo / shading / residual delighting | ~`2.0–2.5 GB` | Open RAIL++-M | Not installed |
| **R2-A** *(Recommended)* | `prs-eth/marigold-iid-appearance-v1-1` | Learned albedo / roughness / metallic estimation | ~`2.0–2.5 GB` | Open RAIL++-M | Not installed |
| **R2-A** *(Recommended)* | `huanngzh/mv-adapter` (`ig2mv_sdxl`, pure-Diffusers, **no `nvdiffrast`**) + SDXL base + fp16-fix VAE | Geometry-conditioned multi-view synthesis | ~`10.8 GB` | Apache-2.0 + Open RAIL++-M | Not installed |
| **R2-B** *(Optional)* | `Stable-X/yoso-delight-v0-4-base` | Specular glare removal fallback | ~`3.3 GB` | Apache-2.0 | Not installed |
| **R2-C** *(Optional)* | `tencent/Hunyuan3D-2` (`hunyuan3d-paint-v2-0` + CUDA Toolkit 12.6) | Mesh-conditioned texture painting | ~`8.6 GB` (+ toolkit) | Tencent Community *(EU/UK/KR excl.)* | Not installed |
