# Forge3D Model Setup & Local AI Backend Guide

## 1. Selected Architecture (Option A: Direct `hy3dgen` Worker)

Forge3D Phase 2 uses **direct local `hy3dgen` inference** (`Tencent-Hunyuan/Hunyuan3D-2`, `v2.0.2`) running inside an isolated Python 3.13 virtual environment at `D:\Forge3D\.venv-ai`, communicating with the desktop app (`D:\Forge3D\.venv`) over authenticated `127.0.0.1` length-prefixed JSON TCP IPC.

### Why Option A Instead of Option B (ComfyUI)?

| Factor | Option A (`.venv-ai` + `hy3dgen`) | Option B (ComfyUI Server) |
| --- | --- | --- |
| Existing install | Not needed; self-contained | ComfyUI not installed on host |
| Dependencies | All binary wheels verified on Py 3.13 Win11 (`torch 2.14.1+cu126`); zero C++ compilation for shape | Separate server + custom node updates |
| Model footprint | One `4.59 GiB` `model.fp16.safetensors` + `config.yaml` | Split UNET/CLIP/VAE checkpoints |
| Progress & cancel | Per-step diffusion callback (`callback_steps=1`) + immediate cancel | WebSocket queue polling |
| Peak VRAM telemetry | Exact `torch.cuda.max_memory_allocated()` | Indirect `nvidia-smi` polling |
| Offline & cache control | Loads directly from `H:\Forge3D\Models` with `HF_HUB_OFFLINE=1` | Must manage ComfyUI model paths |
| Web-demo bloat | Excluded (`hy3dgen` installed with `--no-deps`, no Gradio/FastAPI) | Includes HTTP web frontend |

## 2. Isolated Environment Setup (Already Completed on Host)

To rebuild `.venv-ai` cleanly on another Windows machine with Python 3.13 and an NVIDIA GPU:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_ai_venv.ps1
```

This script:
1. Creates `D:\Forge3D\.venv-ai` using Python 3.13 (leaves `D:\Forge3D\.venv` and system Python untouched).
2. Installs `torch 2.14.1+cu126` and `torchvision 0.29.1+cu126` from PyTorch's CUDA 12.6 index.
3. Installs shape-generation dependencies from `requirements-ai.txt`.
4. Installs `hy3dgen` (`v2.0.2`) from the official `Tencent-Hunyuan/Hunyuan3D-2` archive with `--no-deps`.
5. Verifies CUDA availability on the GPU. **No model weights are downloaded automatically.**

Actual disk footprint on this host:
- `D:\Forge3D\.venv` (desktop UI): **0.89 GiB**
- `D:\Forge3D\.venv-ai` (AI worker): **4.83 GiB**

## 3. Model Weights Storage (`H:\Forge3D\Models`)

Default storage path is `H:\Forge3D\Models` (configurable in **Settings → Local AI Models Dir**). No duplicate `~/.cache/huggingface` copies are created because the worker runs with `HF_HUB_OFFLINE=1` and loads checkpoints directly via `from_single_file`.

### Primary Recommended Model: `tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv`)

| File | Size | SHA-256 |
| --- | --- | --- |
| `hunyuan3d-dit-v2-mv/config.yaml` | `1,608` bytes | Size-checked |
| `hunyuan3d-dit-v2-mv/model.fp16.safetensors` | `4,928,151,562` bytes (**4.59 GiB / 4.93 GB**) | `d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c` |
| `LICENSE` *(optional)* | `17,828` bytes | Size-checked |
| `NOTICE` *(optional)* | `32,064` bytes | Size-checked |

**Destination**: `H:\Forge3D\Models\tencent\Hunyuan3D-2mv\`  
**License**: Tencent Hunyuan 3D Community License (check regional terms in `LICENSE` prior to commercial use).

### Installing via Model Manager
1. Open Forge3D → **Model Manager** (left navigation rail).
2. Select **Tencent Hunyuan3D 2mv (Shape)**.
3. Click **Install / Download…**.
4. Review the confirmation dialog (exact files, sizes, destination, live free space, and license link).
5. Click **Confirm & Download**. You can click **Cancel Download** at any time; partial `.part` files are preserved for **Resume Download**.
6. Once finished, Forge3D automatically verifies file sizes, safetensors framing, and published SHA-256 checksum, writing `install_manifest.json`.

## 4. Multiview Orientation Convention

Verified mathematically against `MVImageProcessorV2` and all 14 official `assets/example_mv_images` sets in `Tencent-Hunyuan/Hunyuan3D-2`:

- `front`: Subject facing camera (Blender camera at `-Y` looking `+Y`).
- `left`: **Subject's anatomical Left** (Blender camera at `+X` looking `-X`; subject's front/nose points viewer-left).
- `back`: Subject facing away (Blender camera at `+Y` looking `-Y`).
- `right`: **Subject's anatomical Right** (Blender camera at `-X` looking `+X`; subject's front/nose points viewer-right).

No horizontal mirroring is applied during preprocessing.

## 5. VRAM Management & Troubleshooting (16 GB RTX 4070 Ti SUPER)

- **Only one model is loaded at a time** in the AI worker. Switching models unloads the previous pipeline and clears CUDA cache first.
- **CUDA Out of Memory**:
  - Enable **Low-VRAM CPU offload** in the **Generate** tab (or default it in **Settings**).
  - Lower **Octree Res** (e.g., `192` for Draft instead of `380`).
  - Close other GPU-heavy apps or click **Unload Model** in **Model Manager**.
  - Forge3D **never** silently switches to a different model after an OOM error.
- **Worker crash or hang**:
  - Click **Emergency Stop** in the top bar (terminates only Forge3D-owned Blender and AI worker PIDs).
  - The next `Load Model` or `Generate` action automatically spawns a fresh worker process.
- **Corrupted download**:
  - Click **Verify Installation** in **Model Manager**. If verification fails, remove the corrupted file or click **Remove Model** and re-download.
- **Offline mode**:
  - Once weights are verified in `H:\Forge3D\Models`, no internet connection is required for loading or generation.
  - The AI worker runs with `FORGE3D_STRICT_OFFLINE=1` (loopback-only socket guard blocking non-local outbound TCP/UDP), plus `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_DATASETS_OFFLINE=1`.
- **`transformers 5.x` compatibility**:
  - `worker_server.py` automatically detects and remaps legacy `transformers 4.x` `Dinov2Model` attention and SwiGLU keys inside `model.fp16.safetensors` using the official lossless `transformers.conversion_mapping` rules (zero weight modification on disk, zero network access).
- **Verified Installation & Footprints (2026-12-26)**:
  - `H:\Forge3D\Models\tencent\Hunyuan3D-2mv\`: **4.59 GiB** (`4,928,204,045` bytes including `install_manifest.json`), `installed_verified`, SHA-256 `d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c` (`1,645` tensors).
  - First cold load from disk: **52.44s** (`4,918.5 MiB` VRAM resident); OS page-cached reloads: **~22.0–22.8s**.
  - Typical peak VRAM on RTX 4070 Ti SUPER: **5.3–5.8 GiB** (`Balanced` `256³` / `High` `380³`).
