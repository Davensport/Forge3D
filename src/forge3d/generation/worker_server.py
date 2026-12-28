"""Isolated AI inference IPC worker executed inside D:\\Forge3D\\.venv-ai.

Communicates strictly over 127.0.0.1 ephemeral TCP with length-prefixed JSON
and constant-time HMAC session token verification. Imports PyTorch & hy3dgen
only here so the desktop PySide6 environment stays completely isolated.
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

MAX_FRAME_BYTES = 16 * 1024 * 1024


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("AI worker IPC socket closed.")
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


def _win_memory_free_mb() -> tuple[float, float, float]:
    """Return (commit_free_mb, commit_limit_mb, ram_free_mb) via ctypes GlobalMemoryStatusEx."""
    if os.name != "nt":
        return 0.0, 0.0, 0.0
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return 0.0, 0.0, 0.0
        return (
            round(ms.ullAvailPageFile / (1024**2), 1),
            round(ms.ullTotalPageFile / (1024**2), 1),
            round(ms.ullAvailPhys / (1024**2), 1),
        )
    except Exception:
        return 0.0, 0.0, 0.0


def _win_commit_free_mb() -> tuple[float, float]:
    """Return (commit_free_mb, commit_limit_mb) via stdlib ctypes GlobalMemoryStatusEx."""
    cf, cl, _rf = _win_memory_free_mb()
    return cf, cl


def _worker_memory_snapshot() -> dict[str, Any]:
    commit_free, commit_limit, ram_free = _win_memory_free_mb()
    rss_mb = 0.0
    try:
        import psutil

        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1)
    except Exception:
        pass
    return {
        "worker_rss_mb": rss_mb,
        "commit_free_mb": commit_free,
        "commit_limit_mb": commit_limit,
        "ram_free_mb": ram_free,
    }


def _check_commit_headroom(min_commit_free_mb: float = 4096.0) -> None:
    commit_free, commit_limit, ram_free = _win_memory_free_mb()
    if commit_limit <= 0:
        return
    # On Windows 11 with system-managed pagefile and generous physical RAM (>= 8 GiB free),
    # allow standard (< 448³) loads down to 2560 MiB commit headroom with a clear warning.
    eff_floor = min_commit_free_mb
    if min_commit_free_mb <= 4096.0 and ram_free >= 8192.0:
        eff_floor = 2560.0
        if commit_free < min_commit_free_mb:
            print(
                f"[worker] WARNING: Windows commit headroom is tight ({commit_free:.0f} MiB free / "
                f"{commit_limit:.0f} MiB limit), proceeding because {ram_free:.0f} MiB physical RAM "
                f"is free (floor {eff_floor:.0f} MiB).",
                file=sys.stderr,
                flush=True,
            )
    if commit_free < eff_floor:
        raise _InsufficientMemoryError(
            f"Insufficient Windows committed memory ({commit_free:.0f} MiB free of "
            f"{commit_limit:.0f} MiB limit; need >= {eff_floor:.0f} MiB; RAM free={ram_free:.0f} MiB). "
            "Reduce octree resolution, enable Low-VRAM offload, or close background apps."
        )


class _InferenceCancelled(Exception):
    pass


class _InsufficientMemoryError(Exception):
    pass


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", ""}
_OFFLINE_GUARD_INSTALLED = False


def _install_strict_offline_guard() -> None:
    """Block all non-loopback outbound TCP/UDP connects inside the AI worker process."""
    global _OFFLINE_GUARD_INSTALLED
    if _OFFLINE_GUARD_INSTALLED:
        return
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _is_loopback_address(address: Any) -> bool:
        if isinstance(address, tuple) and len(address) >= 1:
            host = str(address[0]).strip().lower()
            return host in _LOOPBACK_HOSTS
        # Non-INET (e.g. AF_UNIX) local paths are allowed
        return True

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback_address(address):
            raise OSError(f"Forge3D strict offline mode blocked external network access to {address!r}.")
        return orig_connect(self, address)

    def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback_address(address):
            raise OSError(f"Forge3D strict offline mode blocked external network access to {address!r}.")
        return orig_connect_ex(self, address)

    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
    _OFFLINE_GUARD_INSTALLED = True


def _remap_dinov2_v4_to_v5(state_dict: dict[str, Any], target_module: Any) -> dict[str, Any]:
    """Remap legacy transformers 4.x Dinov2Model SwiGLU/Attention keys to transformers 5.x layout.

    Mirrors transformers.conversion_mapping['Dinov2Model'] exactly (no network access, lossless).
    Returns state_dict unchanged when running under transformers 4.x.
    """
    expected_keys = set(target_module.state_dict().keys())
    if not any("attention.q_proj.weight" in k for k in expected_keys):
        return state_dict
    if not any("attention.attention.query.weight" in k for k in state_dict.keys()):
        return state_dict

    import torch

    remapped: dict[str, Any] = {}
    for k, v in state_dict.items():
        if "mlp.weights_in.weight" in k:
            gate, up = torch.chunk(v, 2, dim=0)
            remapped[k.replace("mlp.weights_in.weight", "mlp.gate_proj.weight")] = gate
            remapped[k.replace("mlp.weights_in.weight", "mlp.up_proj.weight")] = up
        elif "mlp.weights_in.bias" in k:
            gate, up = torch.chunk(v, 2, dim=0)
            remapped[k.replace("mlp.weights_in.bias", "mlp.gate_proj.bias")] = gate
            remapped[k.replace("mlp.weights_in.bias", "mlp.up_proj.bias")] = up
        else:
            nk = (
                k.replace("attention.attention.query", "attention.q_proj")
                .replace("attention.attention.key", "attention.k_proj")
                .replace("attention.attention.value", "attention.v_proj")
                .replace("attention.output.dense", "attention.o_proj")
                .replace("mlp.weights_out", "mlp.down_proj")
            )
            remapped[nk] = v
    return remapped


def _load_hunyuan_pipeline_compat(ckpt_path: str, config_path: str, device_str: str, dtype: Any) -> Any:
    """Load Hunyuan3DDiTFlowMatchingPipeline from local safetensors with transformers 4.x & 5.x compatibility."""
    import safetensors.torch
    import yaml
    from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config

    with open(config_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    safetensors_ckpt = safetensors.torch.load_file(ckpt_path, device="cpu")
    ckpt: dict[str, dict[str, Any]] = {}
    for key, value in safetensors_ckpt.items():
        model_name = key.split(".")[0]
        new_key = key[len(model_name) + 1 :]
        ckpt.setdefault(model_name, {})[new_key] = value
    del safetensors_ckpt

    model = instantiate_from_config(config["model"])
    model.load_state_dict(ckpt["model"])
    vae = instantiate_from_config(config["vae"])
    vae.load_state_dict(ckpt["vae"], strict=False)
    conditioner = instantiate_from_config(config["conditioner"])
    if "conditioner" in ckpt:
        cond_sd = _remap_dinov2_v4_to_v5(ckpt["conditioner"], conditioner)
        conditioner.load_state_dict(cond_sd)
    del ckpt
    image_processor = instantiate_from_config(config["image_processor"])
    scheduler = instantiate_from_config(config["scheduler"])
    return Hunyuan3DDiTFlowMatchingPipeline(
        vae=vae,
        model=model,
        scheduler=scheduler,
        conditioner=conditioner,
        image_processor=image_processor,
        device=device_str,
        dtype=dtype,
    )


def _align_mesh_to_gltf(mesh: Any) -> Any:
    """Rigid det=+1 axis alignment hook from raw Hunyuan3D-2mv coordinates to glTF (+X Left, +Y Up, +Z Front).

    Starts as identity and will be updated only if live 4-view asymmetric verification proves a rigid axis rotation.
    """
    return mesh


class AIWorkerState:
    """Holds at most ONE loaded AI pipeline at a time to protect 16 GB VRAM."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.running = True
        self.pipeline: Any = None
        self.loaded_model_id: str = ""
        self.loaded_ckpt_path: str = ""
        self.low_vram_offload: bool = False
        self.busy: bool = False

    def _cuda_stats(self) -> dict[str, Any]:
        try:
            import torch

            if not torch.cuda.is_available():
                return {"cuda_available": False}
            free_b, total_b = torch.cuda.mem_get_info()
            return {
                "cuda_available": True,
                "gpu_name": torch.cuda.get_device_name(0),
                "cuda_version": torch.version.cuda or "",
                "vram_free_mb": round(free_b / (1024**2), 1),
                "vram_total_mb": round(total_b / (1024**2), 1),
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
                "vram_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 1),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            }
        except Exception as exc:
            return {"cuda_available": False, "error": str(exc)}

    def env_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "pid": os.getpid(),
            "loaded_model_id": self.loaded_model_id,
            "loaded_ckpt_path": self.loaded_ckpt_path,
            "low_vram_offload": self.low_vram_offload,
            "busy": self.busy,
            "strict_offline": os.environ.get("FORGE3D_STRICT_OFFLINE") == "1",
            "memory_telemetry": _worker_memory_snapshot(),
        }
        try:
            import sys
            import torch

            info["python_version"] = sys.version.split()[0]
            info["torch_version"] = torch.__version__
            info.update(self._cuda_stats())
        except Exception as exc:
            info["torch_error"] = str(exc)
        try:
            import hy3dgen.shapegen  # noqa: F401

            info["hy3dgen_available"] = True
        except Exception as exc:
            info["hy3dgen_available"] = False
            info["hy3dgen_error"] = str(exc)
        return info

    def unload_model(self) -> dict[str, Any]:
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        self.loaded_model_id = ""
        self.loaded_ckpt_path = ""
        self.low_vram_offload = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        return {"unloaded": True, "memory_telemetry": _worker_memory_snapshot(), **self._cuda_stats()}

    def load_model(self, params: dict[str, Any]) -> dict[str, Any]:
        model_id = str(params.get("model_id", ""))
        ckpt_path = str(params.get("ckpt_path", ""))
        config_path = str(params.get("config_path", ""))
        low_vram = bool(params.get("low_vram_offload", False))

        if not ckpt_path or not Path(ckpt_path).exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {ckpt_path}. Install '{model_id}' via Model Manager first."
            )
        if not config_path or not Path(config_path).exists():
            raise FileNotFoundError(
                f"Model config.yaml not found: {config_path}. Verify installation in Model Manager."
            )

        # Already loaded with exact same configuration
        if (
            self.pipeline is not None
            and self.loaded_ckpt_path == str(Path(ckpt_path).resolve())
            and self.low_vram_offload == low_vram
        ):
            return {
                "already_loaded": True,
                "model_id": self.loaded_model_id,
                "load_seconds": 0.0,
                **self._cuda_stats(),
            }

        # Enforce single loaded model at a time
        self.cancel_event.clear()
        self.unload_model()

        _check_commit_headroom(4096.0)

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available inside the AI worker environment.")

        free_b, _total_b = torch.cuda.mem_get_info()
        free_mb = free_b / (1024**2)
        min_required_mb = 3800.0 if low_vram else 5200.0
        if free_mb < min_required_mb:
            raise RuntimeError(
                f"Insufficient free VRAM ({free_mb:.0f} MiB free; need at least {min_required_mb:.0f} MiB). "
                "Close GPU-heavy applications or enable Low-VRAM CPU Offload."
            )

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        device_str = "cpu" if low_vram else "cuda"
        pipe = _load_hunyuan_pipeline_compat(
            str(Path(ckpt_path).resolve()),
            str(Path(config_path).resolve()),
            device_str=device_str,
            dtype=torch.float16,
        )
        if low_vram and hasattr(pipe, "enable_model_cpu_offload"):
            if not hasattr(pipe, "components"):
                pipe.components = {
                    "conditioner": pipe.conditioner,
                    "model": pipe.model,
                    "vae": pipe.vae,
                }
            pipe.enable_model_cpu_offload(device="cuda")
            # Hunyuan3DDiTPipeline.device is a plain attribute (not an Accelerate property).
            # Keep it synced to CUDA so prepare_latents, timestep, and generator match hooked modules,
            # and ensure unconditional_embedding() / prepare_image() outputs match pipe.device!
            exec_dev = torch.device("cuda")
            pipe.device = exec_dev

            def _move_tree_to(obj: Any, dev: Any) -> Any:
                if isinstance(obj, torch.Tensor):
                    return obj.to(dev)
                if isinstance(obj, dict):
                    return {k: _move_tree_to(v, dev) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_move_tree_to(v, dev) for v in obj]
                if isinstance(obj, tuple):
                    return tuple(_move_tree_to(v, dev) for v in obj)
                return obj

            cond_mod = getattr(pipe, "conditioner", None)
            if cond_mod is not None and hasattr(cond_mod, "unconditional_embedding"):
                if not getattr(cond_mod, "_forge3d_uncond_wrapped", False):
                    orig_uncond = cond_mod.unconditional_embedding

                    def _wrapped_uncond(*args: Any, _orig=orig_uncond, _dev=exec_dev, **kwargs: Any) -> Any:
                        out = _orig(*args, **kwargs)
                        return _move_tree_to(out, _dev)

                    cond_mod.unconditional_embedding = _wrapped_uncond
                    cond_mod._forge3d_uncond_wrapped = True

            if hasattr(pipe, "prepare_image") and not getattr(pipe, "_forge3d_prep_img_wrapped", False):
                orig_prep = pipe.prepare_image

                def _wrapped_prep(*args: Any, _orig=orig_prep, _dev=exec_dev, **kwargs: Any) -> Any:
                    out = _orig(*args, **kwargs)
                    return _move_tree_to(out, _dev)

                pipe.prepare_image = _wrapped_prep
                pipe._forge3d_prep_img_wrapped = True

        torch.cuda.synchronize()
        load_sec = time.monotonic() - t0
        self.pipeline = pipe
        self.loaded_model_id = model_id
        self.loaded_ckpt_path = str(Path(ckpt_path).resolve())
        self.low_vram_offload = low_vram
        return {
            "already_loaded": False,
            "model_id": model_id,
            "load_seconds": round(load_sec, 3),
            "memory_telemetry": _worker_memory_snapshot(),
            **self._cuda_stats(),
        }

    def run_generate(self, params: dict[str, Any], emit_event) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("No AI model is currently loaded in the worker.")

        import torch
        from PIL import Image

        image_paths: dict[str, str] = params.get("image_paths") or {}
        if not image_paths:
            raise ValueError("No input image paths supplied to generate command.")

        output_glb = Path(str(params["output_glb_path"])).resolve()
        output_glb.parent.mkdir(parents=True, exist_ok=True)
        steps = int(params.get("num_inference_steps", 30))
        guidance_scale = float(params.get("guidance_scale", 5.0))
        octree_res = int(params.get("octree_resolution", 256))
        num_chunks = int(params.get("num_chunks", 10000))
        seed = int(params.get("seed", 42))
        single_mode = bool(params.get("single_mode", False))
        supports_cfg = bool(params.get("supports_guidance_scale", True))
        req_border_ratio = float(params.get("border_ratio", 0.15))
        use_flashvdm = bool(params.get("use_flashvdm_decoder", False))

        pil_images: dict[str, Image.Image] = {}
        for view_key, img_path in image_paths.items():
            p = Path(img_path)
            if not p.exists():
                raise FileNotFoundError(f"Prepared view image missing: {p}")
            with Image.open(p) as im:
                pil_images[view_key] = im.convert("RGBA").copy()

        # Pass dictionary even for 1 view on Hunyuan3D-2mv (MVImageProcessorV2 expects dict)
        input_arg: dict[str, Image.Image] = (
            {"front": pil_images["front"]} if (single_mode and "front" in pil_images) else pil_images
        )

        self.cancel_event.clear()
        self.busy = True
        min_commit = 7680.0 if octree_res >= 640 else (6144.0 if octree_res >= 448 else 4096.0)
        _check_commit_headroom(min_commit)
        # Scale chunk batch size down cleanly for high octree resolutions so SDF evaluation stays inside 16 GB VRAM
        eff_chunks = num_chunks
        if octree_res >= 640:
            eff_chunks = min(eff_chunks, 6000)
        elif octree_res >= 512:
            eff_chunks = min(eff_chunks, 8000)
        result_list: Any = None
        mesh: Any = None
        t_diff_done: list[float] = []
        img_proc = getattr(self.pipeline, "image_processor", None)
        orig_border_ratio = getattr(img_proc, "border_ratio", None) if img_proc is not None else None
        volume_decoder_used = "vanilla"
        flashvdm_error = ""
        vae = getattr(self.pipeline, "vae", None)
        try:
            # Forward tighter/looser framing directly to MVImageProcessorV2 so DINOv2-Giant sees the requested border ratio
            if img_proc is not None and hasattr(img_proc, "border_ratio"):
                img_proc.border_ratio = max(0.02, min(0.35, req_border_ratio))

            # Optional local FlashVDM volume decoder (ZERO downloads; safe fallback to VanillaVolumeDecoder)
            if use_flashvdm and vae is not None and hasattr(vae, "enable_flashvdm_decoder"):
                try:
                    vae.enable_flashvdm_decoder(
                        enabled=True,
                        adaptive_kv_selection=True,
                        topk_mode="mean",
                        mc_algo="mc",
                    )
                    volume_decoder_used = "flashvdm"
                except Exception as exc:
                    flashvdm_error = f"{type(exc).__name__}: {exc}"
                    volume_decoder_used = "vanilla"
                    try:
                        vae.enable_flashvdm_decoder(enabled=False)
                    except Exception:
                        pass

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()

            emit_event(
                {
                    "type": "event",
                    "stage": "running_inference",
                    "step": 0,
                    "total_steps": steps,
                    "indeterminate": False,
                    "message": f"Running diffusion sampling ({steps} steps, views={list(input_arg.keys())}, octree={octree_res}, border={req_border_ratio:.2f}, dec={volume_decoder_used})…",
                    **self._cuda_stats(),
                }
            )

            def _step_cb(step_idx: int, _t: Any, _outputs: Any) -> None:
                if self.cancel_event.is_set():
                    raise _InferenceCancelled("Generation cancelled at diffusion step boundary.")
                done = step_idx + 1
                if done >= steps:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_diff_done.append(time.monotonic())
                    emit_event(
                        {
                            "type": "event",
                            "stage": "extracting_geometry",
                            "step": steps,
                            "total_steps": steps,
                            "indeterminate": True,
                            "message": f"Extracting mesh surface (marching cubes, octree={octree_res}, dec={volume_decoder_used})…",
                            **self._cuda_stats(),
                        }
                    )
                else:
                    emit_event(
                        {
                            "type": "event",
                            "stage": "running_inference",
                            "step": done,
                            "total_steps": steps,
                            "indeterminate": False,
                            "message": f"Diffusion step {done}/{steps}",
                            **self._cuda_stats(),
                        }
                    )

            gen_device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=gen_device).manual_seed(seed)

            call_kwargs: dict[str, Any] = {
                "image": input_arg,
                "num_inference_steps": steps,
                "octree_resolution": octree_res,
                "num_chunks": eff_chunks,
                "mc_algo": "mc",
                "generator": generator,
                "output_type": "trimesh",
                "enable_pbar": False,
                "callback": _step_cb,
                "callback_steps": 1,  # REQUIRED: hy3dgen divides `i % callback_steps`
            }
            if supports_cfg:
                call_kwargs["guidance_scale"] = guidance_scale

            result_list = self.pipeline(**call_kwargs)
            if self.cancel_event.is_set():
                raise _InferenceCancelled("Generation cancelled before mesh export.")

            mesh = result_list[0] if isinstance(result_list, list) else result_list
            if mesh is None:
                raise RuntimeError("Hunyuan3D pipeline returned an empty mesh (None).")

            mesh = _align_mesh_to_gltf(mesh)
            mesh.export(str(output_glb))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_end = time.monotonic()
            t_mid = t_diff_done[-1] if t_diff_done else t_end
            inference_seconds = round(t_mid - t0, 3)
            mesh_extraction_seconds = round(t_end - t_mid, 3)
            duration = round(t_end - t0, 3)
            cuda_stats = self._cuda_stats()
            return {
                "output_glb_path": str(output_glb),
                "inference_seconds": inference_seconds,
                "mesh_extraction_seconds": mesh_extraction_seconds,
                "duration_seconds": duration,
                "vertex_count": int(len(mesh.vertices)),
                "triangle_count": int(len(mesh.faces)),
                "views_used": list(input_arg.keys()),
                "octree_resolution": octree_res,
                "num_chunks_requested": num_chunks,
                "num_chunks_used": eff_chunks,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale if supports_cfg else None,
                "supports_guidance_scale": supports_cfg,
                "seed": seed,
                "checkpoint_path": self.loaded_ckpt_path,
                "model_id": self.loaded_model_id,
                "border_ratio": req_border_ratio,
                "volume_decoder_used": volume_decoder_used,
                "flashvdm_error": flashvdm_error,
                "runtime_params": {
                    "model_id": self.loaded_model_id,
                    "checkpoint_path": self.loaded_ckpt_path,
                    "is_turbo": not supports_cfg,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance_scale if supports_cfg else None,
                    "octree_resolution": octree_res,
                    "num_chunks_requested": num_chunks,
                    "num_chunks_used": eff_chunks,
                    "border_ratio": req_border_ratio,
                    "volume_decoder": volume_decoder_used,
                    "seed": seed,
                    "views_used": list(input_arg.keys()),
                    "low_vram_offload": self.low_vram_offload,
                },
                "memory_telemetry": _worker_memory_snapshot(),
                **cuda_stats,
            }
        finally:
            if self.low_vram_offload and self.pipeline is not None and hasattr(self.pipeline, "maybe_free_model_hooks"):
                try:
                    self.pipeline.maybe_free_model_hooks()
                except Exception:
                    pass
            try:
                del mesh
            except Exception:
                pass
            try:
                del result_list
            except Exception:
                pass
            try:
                pil_images.clear()
                del pil_images
            except Exception:
                pass
            if img_proc is not None and orig_border_ratio is not None:
                img_proc.border_ratio = orig_border_ratio
            if volume_decoder_used == "flashvdm" and vae is not None and hasattr(vae, "enable_flashvdm_decoder"):
                try:
                    vae.enable_flashvdm_decoder(enabled=False)
                except Exception:
                    pass
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
            self.cancel_event.clear()
            self.busy = False


def _handle_client(conn: socket.socket, state: AIWorkerState, expected_token: str) -> None:
    try:
        conn.settimeout(600.0)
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
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": {"status": "ok", "pid": os.getpid(), "loaded_model_id": state.loaded_model_id}})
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
                    _send_frame(
                        conn,
                        {
                            "type": "response",
                            "id": req_id,
                            "ok": True,
                            "result": {"blocked": blocked, "detail": detail, "host": host, "port": port},
                        },
                    )
                elif cmd == "cancel":
                    state.cancel_event.set()
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": {"cancel_requested": True}})
                elif cmd == "load_model":
                    with state.lock:
                        res = state.load_model(params)
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "unload_model":
                    with state.lock:
                        res = state.unload_model()
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "generate":
                    with state.lock:
                        res = state.run_generate(params, emit_event=lambda ev: _send_frame(conn, {"id": req_id, **ev}))
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": res})
                elif cmd == "shutdown":
                    state.cancel_event.set()
                    state.running = False
                    with state.lock:
                        state.unload_model()
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": True, "result": {"shutting_down": True}})
                    break
                else:
                    _send_frame(conn, {"type": "response", "id": req_id, "ok": False, "error": f"Unknown AI worker command: {cmd}"})
            except _InferenceCancelled as exc:
                _send_frame(conn, {"type": "response", "id": req_id, "ok": False, "error_code": "CANCELLED", "error": str(exc)})
            except _InsufficientMemoryError as exc:
                _send_frame(conn, {"type": "response", "id": req_id, "ok": False, "error_code": "INSUFFICIENT_MEMORY", "error": str(exc)})
            except Exception as exc:
                err_code = "ERROR"
                if "OutOfMemoryError" in type(exc).__name__ or "CUDA out of memory" in str(exc):
                    err_code = "CUDA_OOM"
                    try:
                        gc.collect()
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                err_msg = f"{type(exc).__name__}: {exc}"
                tb_str = traceback.format_exc()
                print(f"[AIWorker] Command '{cmd}' failed:\n{tb_str}", flush=True)
                _send_frame(
                    conn,
                    {
                        "type": "response",
                        "id": req_id,
                        "ok": False,
                        "error_code": err_code,
                        "error": err_msg[:8000],
                        "traceback": tb_str[:16000],
                    },
                )
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _parent_watchdog(parent_pid: int, state: AIWorkerState, srv: socket.socket) -> None:
    """Exit cleanly and release CUDA VRAM if the owning Forge3D parent process dies unexpectedly."""
    import psutil

    while state.running:
        time.sleep(2.0)
        try:
            if not psutil.pid_exists(parent_pid):
                print(f"[AIWorker] Parent PID {parent_pid} exited; shutting down orphan worker.", flush=True)
                state.cancel_event.set()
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
    token = os.environ.get("FORGE3D_AI_TOKEN", "")
    port_file = os.environ.get("FORGE3D_AI_PORT_FILE", "")
    if not token or not port_file:
        raise RuntimeError("FORGE3D_AI_TOKEN and FORGE3D_AI_PORT_FILE environment variables are required.")

    state = AIWorkerState()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.5)
    port = int(srv.getsockname()[1])

    parent_pid_raw = os.environ.get("FORGE3D_PARENT_PID", "").strip()
    if parent_pid_raw.isdigit() and int(parent_pid_raw) > 0:
        wd = threading.Thread(target=_parent_watchdog, args=(int(parent_pid_raw), state, srv), daemon=True)
        wd.start()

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
            t = threading.Thread(target=_handle_client, args=(conn, state, token), daemon=True)
            t.start()
    finally:
        try:
            srv.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
