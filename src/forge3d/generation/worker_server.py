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


class _InferenceCancelled(Exception):
    pass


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
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        return {"unloaded": True, **self._cuda_stats()}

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
        self.unload_model()

        import torch
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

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

        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        device_str = "cpu" if low_vram else "cuda"
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
            str(Path(ckpt_path).resolve()),
            str(Path(config_path).resolve()),
            device=device_str,
            dtype=torch.float16,
            use_safetensors=True,
        )
        if low_vram and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload(device="cuda")

        load_sec = time.monotonic() - t0
        self.pipeline = pipe
        self.loaded_model_id = model_id
        self.loaded_ckpt_path = str(Path(ckpt_path).resolve())
        self.low_vram_offload = low_vram
        return {
            "already_loaded": False,
            "model_id": model_id,
            "load_seconds": round(load_sec, 3),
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
        try:
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()

            emit_event(
                {
                    "type": "event",
                    "stage": "running_inference",
                    "step": 0,
                    "total_steps": steps,
                    "indeterminate": False,
                    "message": f"Running diffusion sampling ({steps} steps, views={list(input_arg.keys())})…",
                    **self._cuda_stats(),
                }
            )

            def _step_cb(step_idx: int, _t: Any, _outputs: Any) -> None:
                if self.cancel_event.is_set():
                    raise _InferenceCancelled("Generation cancelled at diffusion step boundary.")
                done = step_idx + 1
                if done >= steps:
                    emit_event(
                        {
                            "type": "event",
                            "stage": "extracting_geometry",
                            "step": steps,
                            "total_steps": steps,
                            "indeterminate": True,
                            "message": f"Extracting mesh surface (marching cubes, octree={octree_res})…",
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
                "num_chunks": num_chunks,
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

            mesh.export(str(output_glb))
            duration = time.monotonic() - t0
            cuda_stats = self._cuda_stats()
            return {
                "output_glb_path": str(output_glb),
                "duration_seconds": round(duration, 3),
                "vertex_count": int(len(mesh.vertices)),
                "triangle_count": int(len(mesh.faces)),
                "views_used": list(input_arg.keys()),
                **cuda_stats,
            }
        finally:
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
                _send_frame(
                    conn,
                    {
                        "type": "response",
                        "id": req_id,
                        "ok": False,
                        "error_code": err_code,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    },
                )
    finally:
        try:
            conn.close()
        except OSError:
            pass


def main() -> int:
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
