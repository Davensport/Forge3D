"""Reusable, asset-agnostic adapters for the isolated .venv-tex AI texturing worker.

Coordinates strictly through GpuResourceManager('texture') with:
  - 127.0.0.1 ephemeral port IPC + 256-bit HMAC token auth
  - FORGE3D_STRICT_OFFLINE=1 + HF_HUB_OFFLINE=1 + TRANSFORMERS_OFFLINE=1
  - FORGE3D_PARENT_PID watchdog
  - Single-model sequential VRAM residency & explicit CUDA OOM recovery
  - Zero automatic silent fallback to another model on failure
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.texturing.ai_worker_interface import (
    DelightRequest,
    DelightResponse,
    IsolatedTextureWorkerSpec,
    MaterialEstimateRequest,
    MaterialEstimateResponse,
    MultiviewSynthRequest,
    MultiviewSynthResponse,
    TextureAiBackendAdapter,
)

logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 16 * 1024 * 1024
DEFAULT_TEX_PYTHON = Path(r"D:\Forge3D\.venv-tex\Scripts\python.exe")
WORKER_SCRIPT = Path(__file__).resolve().parent / "texture_worker_server.py"


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("Texture worker IPC socket closed.")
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
    return json.loads(raw.decode("utf-8"))


class TextureWorkerClient:
    """Manages one isolated .venv-tex subprocess and authenticated loopback IPC."""

    def __init__(
        self,
        python_exe: str | Path = DEFAULT_TEX_PYTHON,
        *,
        strict_offline: bool = True,
        startup_timeout: float = 45.0,
    ) -> None:
        self.python_exe = Path(python_exe)
        self.strict_offline = bool(strict_offline)
        self.startup_timeout = float(startup_timeout)
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._sock: socket.socket | None = None
        self._token: str = ""
        self._port: int = 0
        self._port_file: Path | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._sock is not None

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.is_running:
                return {"already_running": True, "pid": self._proc.pid if self._proc else 0, "port": self._port}
            if not self.python_exe.exists():
                raise FileNotFoundError(
                    f"Isolated texture worker Python not found: {self.python_exe}. Run scripts/setup_tex_venv.ps1."
                )
            self._token = secrets.token_hex(32)
            self._tmpdir = tempfile.TemporaryDirectory(prefix="forge3d_tex_ipc_")
            self._port_file = Path(self._tmpdir.name) / "worker_port.json"

            env = os.environ.copy()
            env.update(
                {
                    "FORGE3D_TEX_TOKEN": self._token,
                    "FORGE3D_IPC_TOKEN": self._token,
                    "FORGE3D_TEX_PORT_FILE": str(self._port_file),
                    "FORGE3D_PARENT_PID": str(os.getpid()),
                    "FORGE3D_STRICT_OFFLINE": "1" if self.strict_offline else "0",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1",
                    "PYTHONUNBUFFERED": "1",
                }
            )
            cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._log_path = Path(self._tmpdir.name) / "worker.log"
            self._log_fh = self._log_path.open("w", encoding="utf-8", errors="replace")
            self._proc = subprocess.Popen(
                [str(self.python_exe), str(WORKER_SCRIPT)],
                env=env,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=cflags,
            )

            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    try:
                        self._log_fh.flush()
                    except Exception:
                        pass
                    out = self._log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if self._log_path.exists() else ""
                    raise RuntimeError(f"Texture worker exited prematurely (rc={self._proc.returncode}):\n{out}")
                if self._port_file.exists():
                    try:
                        info = json.loads(self._port_file.read_text(encoding="utf-8"))
                        self._port = int(info["port"])
                        break
                    except Exception:
                        pass
                time.sleep(0.15)
            else:
                self.stop()
                raise TimeoutError(f"Texture worker did not publish port file within {self.startup_timeout}s.")

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(900.0)
            sock.connect(("127.0.0.1", self._port))
            self._sock = sock
            ping = self.call("ping")
            return {"started": True, "pid": ping.get("pid"), "port": self._port}

    def call(self, cmd: str, params: dict[str, Any] | None = None, *, timeout: float = 900.0) -> dict[str, Any]:
        with self._lock:
            if not self.is_running or self._sock is None:
                raise RuntimeError("Texture worker is not running.")
            self._sock.settimeout(timeout)
            req_id = uuid.uuid4().hex
            _send_frame(
                self._sock,
                {"id": req_id, "token": self._token, "cmd": cmd, "params": params or {}},
            )
            while True:
                resp = _recv_frame(self._sock)
                if resp.get("type") == "event":
                    continue
                if resp.get("id") != req_id:
                    continue
                if not resp.get("ok"):
                    code = str(resp.get("error_code", "ERROR"))
                    err = str(resp.get("error", "Unknown worker error"))
                    if code == "CUDA_OOM":
                        raise MemoryError(f"CUDA_OOM: {err}")
                    raise RuntimeError(f"Texture worker '{cmd}' failed ({code}): {err}")
                return resp.get("result") or {}

    def stop(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self.call("shutdown", timeout=10.0)
                except Exception:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=8.0)
                except Exception:
                    try:
                        self._proc.terminate()
                        self._proc.wait(timeout=4.0)
                    except Exception:
                        try:
                            self._proc.kill()
                        except Exception:
                            pass
                self._proc = None
            log_fh = getattr(self, "_log_fh", None)
            if log_fh is not None:
                try:
                    log_fh.close()
                except Exception:
                    pass
                self._log_fh = None
            if self._tmpdir is not None:
                try:
                    self._tmpdir.cleanup()
                except Exception:
                    pass
                self._tmpdir = None
            self._port_file = None


class MarigoldIidLightingAdapter(TextureAiBackendAdapter):
    """Concrete adapter for prs-eth/marigold-iid-lighting-v1-1 (Albedo, Shading, Residual)."""

    def __init__(
        self,
        model_dir: str | Path,
        gpu_manager: GpuResourceManager,
        *,
        worker_client: TextureWorkerClient | None = None,
        python_exe: str | Path = DEFAULT_TEX_PYTHON,
    ) -> None:
        spec = IsolatedTextureWorkerSpec(
            worker_id="marigold-iid-lighting-v1-1",
            backend_id="marigold_iid_lighting",
            python_executable=str(python_exe),
            python_version_hint="3.13",
            capabilities=["per_view_delight", "intrinsic_lighting_decomp"],
            model_dir=str(model_dir),
            estimated_vram_mb=5500.0,
            estimated_ram_mb=6000.0,
            license_id="CreativeML Open RAIL++-M",
            commercial_notes="Commercial use allowed subject to Open RAIL++-M use-based restrictions.",
            requires_cuda_extension_build=False,
        )
        super().__init__(spec, gpu_manager)
        self.client = worker_client or TextureWorkerClient(python_exe=python_exe)
        self._owns_client = worker_client is None

    def load(self) -> dict[str, Any]:
        ok, msg, _ = self.acquire_gpu_slot()
        if not ok:
            raise RuntimeError(msg)
        self.client.start()
        res = self.client.call(
            "load_model",
            {"backend_id": self.spec.backend_id, "model_dir": self.spec.model_dir},
        )
        self.mark_slot_loaded(measured_vram_mb=float(res.get("vram_allocated_mb", 0.0)))
        return res

    def unload(self) -> dict[str, Any]:
        res: dict[str, Any] = {"unloaded": True}
        try:
            if self.client.is_running:
                res = self.client.call("unload_model", timeout=30.0)
                if self._owns_client:
                    self.client.stop()
        finally:
            self.mark_slot_unloaded()
        return res

    def delight(self, request: DelightRequest, *, ensemble_size: int = 1, processing_resolution: int = 768) -> DelightResponse:
        if not self.is_loaded:
            self.load()
        try:
            res = self.client.call(
                "marigold_lighting",
                {
                    "input_image_path": request.input_image_path,
                    "output_albedo_path": request.output_albedo_path,
                    "output_shading_path": request.output_shading_path,
                    "output_residual_path": request.output_residual_path,
                    "denoising_steps": request.denoising_steps,
                    "ensemble_size": ensemble_size,
                    "processing_resolution": processing_resolution,
                    "seed": request.seed,
                },
            )
            return DelightResponse(
                ok=bool(res.get("ok")),
                albedo_path=str(res.get("albedo_path", "")),
                shading_path=str(res.get("shading_path", "")),
                residual_path=str(res.get("residual_path", "")),
                elapsed_seconds=float(res.get("elapsed_seconds", 0.0)),
                peak_vram_mb=float(res.get("peak_vram_mb", 0.0)),
            )
        except MemoryError as exc:
            msg = self.handle_cuda_oom()
            return DelightResponse(ok=False, error=f"{msg} ({exc})")


class MarigoldIidAppearanceAdapter(TextureAiBackendAdapter):
    """Concrete adapter for prs-eth/marigold-iid-appearance-v1-1 (Albedo, Roughness, Metallic)."""

    def __init__(
        self,
        model_dir: str | Path,
        gpu_manager: GpuResourceManager,
        *,
        worker_client: TextureWorkerClient | None = None,
        python_exe: str | Path = DEFAULT_TEX_PYTHON,
    ) -> None:
        spec = IsolatedTextureWorkerSpec(
            worker_id="marigold-iid-appearance-v1-1",
            backend_id="marigold_iid_appearance",
            python_executable=str(python_exe),
            python_version_hint="3.13",
            capabilities=["intrinsic_material_estimate"],
            model_dir=str(model_dir),
            estimated_vram_mb=5500.0,
            estimated_ram_mb=6000.0,
            license_id="CreativeML Open RAIL++-M",
            commercial_notes="Commercial use allowed subject to Open RAIL++-M use-based restrictions.",
            requires_cuda_extension_build=False,
        )
        super().__init__(spec, gpu_manager)
        self.client = worker_client or TextureWorkerClient(python_exe=python_exe)
        self._owns_client = worker_client is None

    def load(self) -> dict[str, Any]:
        ok, msg, _ = self.acquire_gpu_slot()
        if not ok:
            raise RuntimeError(msg)
        self.client.start()
        res = self.client.call(
            "load_model",
            {"backend_id": self.spec.backend_id, "model_dir": self.spec.model_dir},
        )
        self.mark_slot_loaded(measured_vram_mb=float(res.get("vram_allocated_mb", 0.0)))
        return res

    def unload(self) -> dict[str, Any]:
        res: dict[str, Any] = {"unloaded": True}
        try:
            if self.client.is_running:
                res = self.client.call("unload_model", timeout=30.0)
                if self._owns_client:
                    self.client.stop()
        finally:
            self.mark_slot_unloaded()
        return res

    def estimate_materials(
        self,
        request: MaterialEstimateRequest,
        *,
        ensemble_size: int = 1,
        processing_resolution: int = 768,
    ) -> MaterialEstimateResponse:
        if not self.is_loaded:
            self.load()
        try:
            res = self.client.call(
                "marigold_appearance",
                {
                    "input_image_path": request.input_image_path,
                    "output_albedo_path": request.output_albedo_path,
                    "output_roughness_path": request.output_roughness_path,
                    "output_metallic_path": request.output_metallic_path,
                    "denoising_steps": request.denoising_steps,
                    "ensemble_size": ensemble_size,
                    "processing_resolution": processing_resolution,
                    "seed": request.seed,
                },
            )
            return MaterialEstimateResponse(
                ok=bool(res.get("ok")),
                albedo_path=str(res.get("albedo_path", "")),
                roughness_path=str(res.get("roughness_path", "")),
                metallic_path=str(res.get("metallic_path", "")),
                elapsed_seconds=float(res.get("elapsed_seconds", 0.0)),
                peak_vram_mb=float(res.get("peak_vram_mb", 0.0)),
            )
        except MemoryError as exc:
            msg = self.handle_cuda_oom()
            return MaterialEstimateResponse(ok=False, error=f"{msg} ({exc})")


class MvAdapterSdxlAdapter(TextureAiBackendAdapter):
    """Concrete adapter for pure-Diffusers MV-Adapter IG2MV SDXL (zero nvdiffrast/cvcuda)."""

    def __init__(
        self,
        *,
        adapter_dir: str | Path,
        sdxl_base_dir: str | Path,
        vae_dir: str | Path,
        gpu_manager: GpuResourceManager,
        cpu_offload: bool = True,
        worker_client: TextureWorkerClient | None = None,
        python_exe: str | Path = DEFAULT_TEX_PYTHON,
    ) -> None:
        spec = IsolatedTextureWorkerSpec(
            worker_id="mv-adapter-ig2mv-sdxl",
            backend_id="mvadapter_ig2mv_sdxl",
            python_executable=str(python_exe),
            python_version_hint="3.13",
            capabilities=["multiview_image_synthesis"],
            model_dir=str(adapter_dir),
            estimated_vram_mb=10500.0 if cpu_offload else 13500.0,
            estimated_ram_mb=16000.0,
            license_id="Apache-2.0 + Open RAIL++-M + MIT",
            commercial_notes="Adapter Apache-2.0, SDXL Base Open RAIL++-M, VAE FP16 Fix MIT. No EU/UK/KR ban.",
            requires_cuda_extension_build=False,
        )
        super().__init__(spec, gpu_manager)
        self.sdxl_base_dir = str(sdxl_base_dir)
        self.vae_dir = str(vae_dir)
        self.cpu_offload = bool(cpu_offload)
        self.client = worker_client or TextureWorkerClient(python_exe=python_exe)
        self._owns_client = worker_client is None

    def load(self) -> dict[str, Any]:
        ok, msg, _ = self.acquire_gpu_slot()
        if not ok:
            raise RuntimeError(msg)
        self.client.start()
        res = self.client.call(
            "load_model",
            {
                "backend_id": self.spec.backend_id,
                "adapter_dir": self.spec.model_dir,
                "sdxl_base_dir": self.sdxl_base_dir,
                "vae_dir": self.vae_dir,
                "num_views": 6,
                "cpu_offload": self.cpu_offload,
            },
        )
        self.mark_slot_loaded(measured_vram_mb=float(res.get("vram_allocated_mb", 0.0)))
        return res

    def unload(self) -> dict[str, Any]:
        res: dict[str, Any] = {"unloaded": True}
        try:
            if self.client.is_running:
                res = self.client.call("unload_model", timeout=30.0)
                if self._owns_client:
                    self.client.stop()
        finally:
            self.mark_slot_unloaded()
        return res

    def synthesize_multiview(
        self,
        request: MultiviewSynthRequest,
        *,
        reference_conditioning_scale: float = 1.0,
    ) -> MultiviewSynthResponse:
        if not self.is_loaded:
            self.load()
        try:
            res = self.client.call(
                "mvadapter_synth",
                {
                    "master_reference_path": request.master_reference_path,
                    "output_dir": request.output_dir,
                    "normal_condition_paths": request.normal_condition_paths,
                    "position_condition_paths": request.position_condition_paths,
                    "prompt": request.prompt,
                    "negative_prompt": request.negative_prompt,
                    "views": request.views,
                    "resolution": request.resolution,
                    "guidance_scale": request.guidance_scale,
                    "num_inference_steps": request.num_inference_steps,
                    "reference_conditioning_scale": reference_conditioning_scale,
                    "seed": request.seed,
                },
                timeout=900.0,
            )
            return MultiviewSynthResponse(
                ok=bool(res.get("ok")),
                view_image_paths=dict(res.get("view_image_paths") or {}),
                provenance_label="ai_synthesized",
                elapsed_seconds=float(res.get("elapsed_seconds", 0.0)),
                peak_vram_mb=float(res.get("peak_vram_mb", 0.0)),
            )
        except MemoryError as exc:
            msg = self.handle_cuda_oom()
            return MultiviewSynthResponse(ok=False, error=f"{msg} ({exc})")
