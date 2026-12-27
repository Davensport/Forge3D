"""Isolated AI texturing IPC worker executed inside D:\\Forge3D\\.venv-tex.

Security & residency invariants (matching src/forge3d/generation/worker_server.py):
  - Binds strictly to 127.0.0.1 on an OS-assigned ephemeral port (port=0)
  - Constant-time HMAC 256-bit session token auth (FORGE3D_TEX_TOKEN)
  - Strict loopback-only socket guard when FORGE3D_STRICT_OFFLINE=1
  - HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, HF_DATASETS_OFFLINE=1
  - FORGE3D_PARENT_PID watchdog preventing orphaned VRAM leaks
  - At most ONE heavy diffusion pipeline resident in VRAM at a time
  - Zero nvdiffrast, zero cvcuda, zero cloud/network inference

Supported backends:
  - marigold_iid_lighting   (prs-eth/marigold-iid-lighting-v1-1 -> Albedo, Shading, Residual)
  - marigold_iid_appearance (prs-eth/marigold-iid-appearance-v1-1 -> Albedo, Roughness, Metallic)
  - mvadapter_ig2mv_sdxl    (huanngzh/mv-adapter + SDXL Base + VAE fp16-fix -> 6-view consistent RGB)
"""

from __future__ import annotations

import gc
import hmac
import json
import os
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MAX_FRAME_BYTES = 16 * 1024 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", ""}
_OFFLINE_GUARD_INSTALLED = False


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("Texture AI worker IPC socket closed.")
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"Frame too large: {len(raw)} bytes.")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_frame(sock: socket.socket) -> dict[str, Any]:
    hdr = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    if length <= 0 or length > MAX_FRAME_BYTES:
        raise ValueError(f"Invalid frame length: {length}")
    raw = _recv_exact(sock, length)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object frame.")
    return data


def _verify_token(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _install_strict_offline_guard() -> None:
    """Block all non-loopback outbound TCP/UDP connects inside the texture AI worker."""
    global _OFFLINE_GUARD_INSTALLED
    if _OFFLINE_GUARD_INSTALLED:
        return
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _is_loopback(address: Any) -> bool:
        if isinstance(address, tuple) and len(address) >= 1:
            host = str(address[0]).strip().lower()
            return host in _LOOPBACK_HOSTS
        return True

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address):
            raise OSError(f"Forge3D strict offline mode blocked external network access to {address!r}.")
        return orig_connect(self, address)

    def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address):
            raise OSError(f"Forge3D strict offline mode blocked external network access to {address!r}.")
        return orig_connect_ex(self, address)

    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
    _OFFLINE_GUARD_INSTALLED = True


def _rgba_to_neutral_rgb(image_path: str, bg_value: int = 128) -> Image.Image:
    """Composite RGBA cutout onto neutral mid-gray background so transparency never biases shading."""
    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (bg_value, bg_value, bg_value, 255))
            bg.alpha_composite(rgba)
            return bg.convert("RGB")
        return im.convert("RGB").copy()


def _preprocess_mvadapter_ref(image_path: str, height: int, width: int) -> Image.Image:
    """Exact official MV-Adapter preprocess_image(): alpha crop, fit 90% of frame, center on gray 0.5."""
    with Image.open(image_path) as im:
        rgba = np.array(im.convert("RGBA"))
    alpha = rgba[..., 3] > 16
    if not alpha.any():
        return _rgba_to_neutral_rgb(image_path, bg_value=128).resize((width, height), Image.Resampling.LANCZOS)
    H, W = alpha.shape
    ys, xs = np.where(alpha)
    y0, y1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 1, H)
    x0, x1 = max(int(xs.min()) - 1, 0), min(int(xs.max()) + 1, W)
    crop = rgba[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch > cw:
        nw = max(1, int(cw * (height * 0.9) / ch))
        nh = int(height * 0.9)
    else:
        nh = max(1, int(ch * (width * 0.9) / cw))
        nw = int(width * 0.9)
    resized = np.array(Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS))
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    sy = (height - nh) // 2
    sx = (width - nw) // 2
    canvas[sy : sy + nh, sx : sx + nw] = resized
    f = canvas.astype(np.float32) / 255.0
    rgb = f[:, :, :3] * f[:, :, 3:4] + (1.0 - f[:, :, 3:4]) * 0.5
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))


def _save_rgb_u8(arr_hwc: np.ndarray, out_path: str) -> str:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr_hwc * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(str(p))
    return str(p)


def _save_gray_u8(arr_hw: np.ndarray, out_path: str) -> str:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr_hw * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(str(p))
    return str(p)


def _extract_marigold_targets(prediction: np.ndarray, target_properties: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract exact raw linear/sRGB HWC arrays without visualize_intrinsics' inverted 'binary' colormap.

    Returns dict mapping target/subtarget name -> float32 array in [0, 1].
      - 3-channel targets (e.g. albedo, shading, residual): shape (H, W, 3)
      - stacked scalar sub-targets (e.g. roughness, metallicity): shape (H, W)
    """
    arr = np.asarray(prediction, dtype=np.float32)
    target_names = list(target_properties.get("target_names") or [])
    n_targets = len(target_names)
    if arr.ndim == 4:
        # [T, H, W, C] or [T, C, H, W]
        if arr.shape[0] == n_targets and arr.shape[-1] == 3:
            imgs = [arr[i] for i in range(n_targets)]
        elif arr.shape[0] == n_targets and arr.shape[1] == 3:
            imgs = [np.transpose(arr[i], (1, 2, 0)) for i in range(n_targets)]
        elif arr.shape[0] % n_targets == 0 and arr.shape[1] == 3:
            imgs = [np.transpose(arr[i], (1, 2, 0)) for i in range(n_targets)]
        elif arr.shape[0] % n_targets == 0 and arr.shape[-1] == 3:
            imgs = [arr[i] for i in range(n_targets)]
        else:
            raise ValueError(f"Unexpected Marigold prediction shape {arr.shape} for targets={target_names}")
    elif arr.ndim == 5:
        # [N, T, H, W, C] or [N, T, C, H, W]
        if arr.shape[-1] == 3:
            imgs = [arr[0, i] for i in range(n_targets)]
        else:
            imgs = [np.transpose(arr[0, i], (1, 2, 0)) for i in range(n_targets)]
    else:
        raise ValueError(f"Unexpected Marigold prediction ndim={arr.ndim}, shape={arr.shape}")

    out: dict[str, np.ndarray] = {}
    for tname, img in zip(target_names, imgs):
        tprop = target_properties.get(tname) or {}
        pspace = tprop.get("prediction_space", "srgb")
        if pspace == "stack":
            sub_names = list(tprop.get("sub_target_names") or [])
            for ch_i, sname in enumerate(sub_names):
                if sname is None or ch_i >= img.shape[2]:
                    continue
                # Raw linear [0..1] scalar map — NO gamma distortion & NO inverted colormap!
                out[str(sname)] = np.clip(img[:, :, ch_i], 0.0, 1.0).astype(np.float32)
        elif pspace == "linear":
            val = np.clip(img, 0.0, 1.0).astype(np.float32)
            out[f"{tname}_linear"] = val
            # Also store sRGB display version for visual inspection & sRGB pipelines
            out[tname] = np.power(np.clip(val, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)
        else:
            out[tname] = np.clip(img, 0.0, 1.0).astype(np.float32)
    return out


class TextureWorkerState:
    """Holds at most ONE loaded diffusion pipeline at a time inside 16 GB VRAM."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.running = True
        self.pipeline: Any = None
        self.backend_id: str = ""
        self.loaded_config_key: str = ""
        self.cpu_offload: bool = False
        self.busy: bool = False

    def _cuda_stats(self) -> dict[str, Any]:
        import psutil

        rss_mb = round(psutil.Process().memory_info().rss / (1024**2), 1)
        try:
            import torch

            if not torch.cuda.is_available():
                return {"cuda_available": False, "rss_mb": rss_mb}
            free_b, total_b = torch.cuda.mem_get_info()
            return {
                "cuda_available": True,
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_free_mb": round(free_b / (1024**2), 1),
                "vram_total_mb": round(total_b / (1024**2), 1),
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
                "vram_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 1),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                "rss_mb": rss_mb,
            }
        except Exception as exc:
            return {"cuda_available": False, "rss_mb": rss_mb, "error": str(exc)}

    def env_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "pid": os.getpid(),
            "backend_id": self.backend_id,
            "cpu_offload": self.cpu_offload,
            "busy": self.busy,
            "strict_offline": os.environ.get("FORGE3D_STRICT_OFFLINE") == "1",
            "python_version": sys.version.split()[0],
        }
        try:
            import diffusers
            import torch
            import transformers

            info["torch_version"] = torch.__version__
            info["diffusers_version"] = diffusers.__version__
            info["transformers_version"] = transformers.__version__
            info.update(self._cuda_stats())
        except Exception as exc:
            info["import_error"] = str(exc)
        return info

    def unload_model(self) -> dict[str, Any]:
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        self.backend_id = ""
        self.loaded_config_key = ""
        self.cpu_offload = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        return {"unloaded": True, **self._cuda_stats()}

    def load_model(self, params: dict[str, Any]) -> dict[str, Any]:
        backend_id = str(params.get("backend_id", ""))
        model_dir = str(params.get("model_dir", ""))
        sdxl_base_dir = str(params.get("sdxl_base_dir", ""))
        vae_dir = str(params.get("vae_dir", ""))
        adapter_dir = str(params.get("adapter_dir", ""))
        num_views = int(params.get("num_views", 6))
        force_offload = bool(params.get("cpu_offload", False))

        cfg_key = json.dumps(
            {
                "backend_id": backend_id,
                "model_dir": model_dir,
                "sdxl_base_dir": sdxl_base_dir,
                "vae_dir": vae_dir,
                "adapter_dir": adapter_dir,
                "num_views": num_views,
                "force_offload": force_offload,
            },
            sort_keys=True,
        )
        if self.pipeline is not None and self.loaded_config_key == cfg_key:
            return {
                "already_loaded": True,
                "backend_id": self.backend_id,
                "load_seconds": 0.0,
                **self._cuda_stats(),
            }

        self.unload_model()
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU unavailable in .venv-tex worker.")

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()

        if backend_id in ("marigold_iid_lighting", "marigold_iid_appearance"):
            from diffusers import MarigoldIntrinsicsPipeline

            if not model_dir or not Path(model_dir).exists():
                raise FileNotFoundError(f"Marigold model directory not found: {model_dir}")
            pipe = MarigoldIntrinsicsPipeline.from_pretrained(
                model_dir,
                variant="fp16",
                torch_dtype=torch.float16,
                local_files_only=True,
            )
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if force_offload and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                self.cpu_offload = True
            else:
                pipe = pipe.to("cuda")
                self.cpu_offload = False
            self.pipeline = pipe

        elif backend_id == "mvadapter_ig2mv_sdxl":
            from diffusers import AutoencoderKL
            from mvadapter.models.attention_processor import DecoupledMVRowColSelfAttnProcessor2_0
            from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
            from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler

            for label, d in (("sdxl_base_dir", sdxl_base_dir), ("vae_dir", vae_dir), ("adapter_dir", adapter_dir)):
                if not d or not Path(d).exists():
                    raise FileNotFoundError(f"MV-Adapter {label} not found: {d}")

            free_b, _ = torch.cuda.mem_get_info()
            free_mb = free_b / (1024**2)

            vae = AutoencoderKL.from_pretrained(
                vae_dir,
                torch_dtype=torch.float16,
                local_files_only=True,
            )
            pipe = MVAdapterI2MVSDXLPipeline.from_pretrained(
                sdxl_base_dir,
                vae=vae,
                variant="fp16",
                torch_dtype=torch.float16,
                local_files_only=True,
            )
            pipe.scheduler = ShiftSNRScheduler.from_scheduler(
                pipe.scheduler,
                shift_mode="interpolated",
                shift_scale=8.0,
            )
            pipe.init_custom_adapter(
                num_views=num_views,
                self_attn_processor=DecoupledMVRowColSelfAttnProcessor2_0,
            )
            pipe.load_custom_adapter(
                adapter_dir,
                weight_name="mvadapter_ig2mv_sdxl.safetensors",
                local_files_only=True,
            )
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()

            # Keep unet, cond_encoder & vae directly on CUDA in fp16 WITHOUT accelerate forward hooks!
            # (Accelerate's enable_model_cpu_offload deep-copies cross_attention_kwargs['cache_hidden_states']
            #  causing KeyError on MV-Adapter's reference hidden-state cache.)
            pipe.unet.to(device="cuda", dtype=torch.float16)
            pipe.cond_encoder.to(device="cuda", dtype=torch.float16)
            pipe.vae.to(device="cuda", dtype=torch.float16)

            use_te_offload = bool(force_offload or free_mb < 13500.0)
            if use_te_offload:
                orig_encode_prompt = pipe.encode_prompt

                def _encode_prompt_te_offload(*args: Any, **kwargs: Any) -> Any:
                    if pipe.text_encoder is not None:
                        pipe.text_encoder.to(device="cuda", dtype=torch.float16)
                    if pipe.text_encoder_2 is not None:
                        pipe.text_encoder_2.to(device="cuda", dtype=torch.float16)
                    try:
                        return orig_encode_prompt(*args, **kwargs)
                    finally:
                        if pipe.text_encoder is not None:
                            pipe.text_encoder.to("cpu")
                        if pipe.text_encoder_2 is not None:
                            pipe.text_encoder_2.to("cpu")
                        torch.cuda.empty_cache()

                pipe.encode_prompt = _encode_prompt_te_offload
                self.cpu_offload = True
            else:
                if pipe.text_encoder is not None:
                    pipe.text_encoder.to(device="cuda", dtype=torch.float16)
                if pipe.text_encoder_2 is not None:
                    pipe.text_encoder_2.to(device="cuda", dtype=torch.float16)
                self.cpu_offload = False
            self.pipeline = pipe
        else:
            raise ValueError(f"Unsupported texture AI backend_id: {backend_id}")

        torch.cuda.synchronize()
        load_sec = round(time.monotonic() - t0, 3)
        self.backend_id = backend_id
        self.loaded_config_key = cfg_key
        return {
            "already_loaded": False,
            "backend_id": backend_id,
            "cpu_offload": self.cpu_offload,
            "load_seconds": load_sec,
            **self._cuda_stats(),
        }

    def run_marigold_lighting(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.pipeline is None or self.backend_id != "marigold_iid_lighting":
            raise RuntimeError("marigold_iid_lighting pipeline is not loaded.")
        import torch

        in_path = str(params["input_image_path"])
        out_albedo = str(params["output_albedo_path"])
        out_shading = str(params.get("output_shading_path") or "")
        out_residual = str(params.get("output_residual_path") or "")
        steps = int(params.get("denoising_steps", 4))
        ensemble = int(params.get("ensemble_size", 1))
        seed = int(params.get("seed", 42))
        proc_res = int(params.get("processing_resolution", 768))

        rgb_img = _rgba_to_neutral_rgb(in_path, bg_value=128)
        gen = torch.Generator(device="cpu" if self.cpu_offload else "cuda").manual_seed(seed)
        self.busy = True
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            out = self.pipeline(
                rgb_img,
                num_inference_steps=steps,
                ensemble_size=ensemble,
                processing_resolution=proc_res,
                match_input_resolution=True,
                generator=gen,
                output_type="np",
            )
            torch.cuda.synchronize()
            infer_sec = round(time.monotonic() - t0, 3)

            tprops = getattr(self.pipeline, "target_properties", {}) or {}
            targets = _extract_marigold_targets(out.prediction, tprops)
            albedo_key = "albedo" if "albedo" in targets else next(iter(targets))
            _save_rgb_u8(targets[albedo_key], out_albedo)
            saved_shading = ""
            saved_residual = ""
            if out_shading and "shading" in targets:
                saved_shading = _save_rgb_u8(targets["shading"], out_shading)
            if out_residual and "residual" in targets:
                saved_residual = _save_rgb_u8(targets["residual"], out_residual)
            return {
                "ok": True,
                "albedo_path": out_albedo,
                "shading_path": saved_shading,
                "residual_path": saved_residual,
                "target_names": list(targets.keys()),
                "elapsed_seconds": infer_sec,
                "seed": seed,
                **self._cuda_stats(),
            }
        finally:
            self.busy = False

    def run_marigold_appearance(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.pipeline is None or self.backend_id != "marigold_iid_appearance":
            raise RuntimeError("marigold_iid_appearance pipeline is not loaded.")
        import torch

        in_path = str(params["input_image_path"])
        out_albedo = str(params["output_albedo_path"])
        out_rough = str(params["output_roughness_path"])
        out_metal = str(params["output_metallic_path"])
        steps = int(params.get("denoising_steps", 4))
        ensemble = int(params.get("ensemble_size", 1))
        seed = int(params.get("seed", 42))
        proc_res = int(params.get("processing_resolution", 768))

        rgb_img = _rgba_to_neutral_rgb(in_path, bg_value=128)
        gen = torch.Generator(device="cpu" if self.cpu_offload else "cuda").manual_seed(seed)
        self.busy = True
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            out = self.pipeline(
                rgb_img,
                num_inference_steps=steps,
                ensemble_size=ensemble,
                processing_resolution=proc_res,
                match_input_resolution=True,
                generator=gen,
                output_type="np",
            )
            torch.cuda.synchronize()
            infer_sec = round(time.monotonic() - t0, 3)

            tprops = getattr(self.pipeline, "target_properties", {}) or {}
            targets = _extract_marigold_targets(out.prediction, tprops)
            if "albedo" not in targets or "roughness" not in targets or "metallicity" not in targets:
                raise RuntimeError(f"Expected albedo/roughness/metallicity, got keys={list(targets.keys())}, props={tprops}")
            _save_rgb_u8(targets["albedo"], out_albedo)
            _save_gray_u8(targets["roughness"], out_rough)
            _save_gray_u8(targets["metallicity"], out_metal)
            return {
                "ok": True,
                "albedo_path": out_albedo,
                "roughness_path": out_rough,
                "metallic_path": out_metal,
                "target_names": list(targets.keys()),
                "roughness_mean": round(float(np.mean(targets["roughness"])), 4),
                "metallic_mean": round(float(np.mean(targets["metallicity"])), 4),
                "elapsed_seconds": infer_sec,
                "seed": seed,
                **self._cuda_stats(),
            }
        finally:
            self.busy = False

    def run_mvadapter(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.pipeline is None or self.backend_id != "mvadapter_ig2mv_sdxl":
            raise RuntimeError("mvadapter_ig2mv_sdxl pipeline is not loaded.")
        import torch

        ref_path = str(params["master_reference_path"])
        out_dir = Path(str(params["output_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        views = list(params.get("views") or ["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"])
        pos_paths: dict[str, str] = params.get("normal_condition_paths") and params.get("position_condition_paths") or {}
        nrm_paths: dict[str, str] = params.get("normal_condition_paths") or {}
        res = int(params.get("resolution", 768))
        steps = int(params.get("num_inference_steps", 30))
        guidance = float(params.get("guidance_scale", 3.0))
        ref_scale = float(params.get("reference_conditioning_scale", 1.0))
        prompt = str(params.get("prompt") or "high quality 3d game asset texture, stylized fantasy, sharp details, clean lighting")
        neg_prompt = str(params.get("negative_prompt") or "watermark, ugly, deformed, noisy, blurry, low contrast, duplicate armor, extra horns, extra eyes")
        seed = int(params.get("seed", 42))

        ctrl_list = []
        for vn in views:
            pp = pos_paths.get(vn, "")
            np_ = nrm_paths.get(vn, "")
            if not pp or not Path(pp).exists() or not np_ or not Path(np_).exists():
                raise FileNotFoundError(f"Missing MV-Adapter conditioning maps for view '{vn}': pos={pp}, nrm={np_}")
            with Image.open(pp) as pim:
                p_arr = np.asarray(pim.convert("RGB").resize((res, res), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
            with Image.open(np_) as nim:
                n_arr = np.asarray(nim.convert("RGB").resize((res, res), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
            ctrl_6 = np.concatenate([p_arr, n_arr], axis=-1)  # [H, W, 6] in [0, 1]
            ctrl_list.append(ctrl_6)

        ctrl_np = np.stack(ctrl_list, axis=0)  # [V, H, W, 6]
        ctrl_tensor = torch.from_numpy(ctrl_np).permute(0, 3, 1, 2).to(device="cuda", dtype=torch.float16)
        ref_img = _preprocess_mvadapter_ref(ref_path, res, res)
        ref_saved = out_dir / "_preprocessed_ref.png"
        ref_img.save(str(ref_saved))

        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.busy = True
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            out_images = self.pipeline(
                prompt,
                height=res,
                width=res,
                num_inference_steps=steps,
                guidance_scale=guidance,
                num_images_per_prompt=len(views),
                control_image=ctrl_tensor,
                control_conditioning_scale=1.0,
                reference_image=ref_img,
                reference_conditioning_scale=ref_scale,
                negative_prompt=neg_prompt,
                generator=gen,
            ).images
            torch.cuda.synchronize()
            infer_sec = round(time.monotonic() - t0, 3)

            view_out: dict[str, str] = {}
            grid = Image.new("RGB", (res * len(views), res), (40, 44, 52))
            for i, (vn, im) in enumerate(zip(views, out_images)):
                vp = out_dir / f"mv_{i}_{vn}.png"
                im_rgb = im.convert("RGB")
                im_rgb.save(str(vp))
                view_out[vn] = str(vp)
                grid.paste(im_rgb, (i * res, 0))
            grid_path = out_dir / "mv_grid.png"
            grid.save(str(grid_path))

            return {
                "ok": True,
                "view_image_paths": view_out,
                "grid_path": str(grid_path),
                "preprocessed_ref_path": str(ref_saved),
                "effective_resolution": res,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "reference_conditioning_scale": ref_scale,
                "seed": seed,
                "cpu_offload": self.cpu_offload,
                "elapsed_seconds": infer_sec,
                **self._cuda_stats(),
            }
        finally:
            self.busy = False


def _handle_client(conn: socket.socket, state: TextureWorkerState, expected_token: str) -> None:
    try:
        conn.settimeout(900.0)
        while state.running:
            try:
                req = _recv_frame(conn)
            except (ConnectionError, EOFError, OSError):
                break
            req_id = req.get("id", "")
            token = str(req.get("token", ""))
            if not _verify_token(token, expected_token):
                _send_frame(conn, {"type": "response", "id": req_id, "ok": False, "error": "Invalid session token."})
                break
            cmd = str(req.get("cmd", ""))
            params = req.get("params") if isinstance(req.get("params"), dict) else {}
            try:
                if cmd == "ping":
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": {"status": "ok", "pid": os.getpid(), "backend_id": state.backend_id}})
                elif cmd == "env_info":
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": state.env_info()})
                elif cmd == "test_offline_guard":
                    host = str(params.get("host", "huggingface.co"))
                    port = int(params.get("port", 443))
                    blocked = False
                    detail = ""
                    try:
                        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        probe.settimeout(2.0)
                        try:
                            probe.connect((host, port))
                            detail = f"Connection to {host}:{port} was NOT blocked."
                        finally:
                            probe.close()
                    except OSError as exc:
                        detail = str(exc)
                        blocked = "strict offline mode" in detail.lower()
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": {"blocked": blocked, "detail": detail}})
                elif cmd == "load_model":
                    with state.lock:
                        res = state.load_model(params)
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "unload_model":
                    with state.lock:
                        res = state.unload_model()
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "marigold_lighting":
                    with state.lock:
                        res = state.run_marigold_lighting(params)
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "marigold_appearance":
                    with state.lock:
                        res = state.run_marigold_appearance(params)
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "mvadapter_synth":
                    with state.lock:
                        res = state.run_mvadapter(params)
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "shutdown":
                    state.running = False
                    with state.lock:
                        state.unload_model()
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": {"shutting_down": True}})
                    break
                else:
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": False, "error": f"Unknown command: {cmd}"})
            except Exception as exc:
                err_code = "CUDA_OOM" if ("OutOfMemoryError" in type(exc).__name__ or "CUDA out of memory" in str(exc)) else "ERROR"
                if err_code == "CUDA_OOM":
                    try:
                        gc.collect()
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                tb = traceback.format_exc()
                print(f"[TextureAIWorker] Command '{cmd}' failed:\n{tb}", flush=True)
                _send_frame(
                    conn,
                    {
                        "type": "response",
                        "id": req_id,
                        "ok": False,
                        "error_code": err_code,
                        "error": f"{type(exc).__name__}: {exc}"[:8000],
                        "traceback": tb[:16000],
                    },
                )
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _parent_watchdog(parent_pid: int, state: TextureWorkerState, srv: socket.socket) -> None:
    import psutil

    while state.running:
        time.sleep(2.0)
        try:
            if not psutil.pid_exists(parent_pid):
                state.running = False
                try:
                    srv.close()
                except OSError:
                    pass
                try:
                    state.unload_model()
                except Exception:
                    pass
                os._exit(0)
        except Exception:
            pass


def main() -> int:
    if os.environ.get("FORGE3D_STRICT_OFFLINE") == "1":
        _install_strict_offline_guard()
    token = os.environ.get("FORGE3D_TEX_TOKEN") or os.environ.get("FORGE3D_IPC_TOKEN", "")
    port_file = os.environ.get("FORGE3D_TEX_PORT_FILE", "")
    if not token or not port_file:
        raise RuntimeError("FORGE3D_TEX_TOKEN and FORGE3D_TEX_PORT_FILE are required.")

    state = TextureWorkerState()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.5)
    port = int(srv.getsockname()[1])

    parent_pid_raw = os.environ.get("FORGE3D_PARENT_PID", "").strip()
    if parent_pid_raw.isdigit() and int(parent_pid_raw) > 0:
        threading.Thread(target=_parent_watchdog, args=(int(parent_pid_raw), state, srv), daemon=True).start()

    pf = Path(port_file)
    pf.parent.mkdir(parents=True, exist_ok=True)
    tmp = pf.with_suffix(".tmp")
    tmp.write_text(json.dumps({"host": "127.0.0.1", "port": port, "pid": os.getpid()}), encoding="utf-8")
    os.replace(tmp, pf)

    try:
        while state.running:
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_handle_client, args=(conn, state, token), daemon=True).start()
    finally:
        try:
            srv.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
