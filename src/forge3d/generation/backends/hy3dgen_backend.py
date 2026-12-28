"""Isolated Hunyuan3D-2mv local worker backend communicating over authenticated 127.0.0.1 IPC."""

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
from pathlib import Path
from typing import Any
from uuid import uuid4

import psutil

from forge3d.generation.backends.base import (
    GenerationBackendAdapter,
    GenerationCancelledError,
    GenerationOOMError,
    ProgressEventFn,
)
from forge3d.generation.schemas import GenerationParams, PreparedReferenceBundle
from forge3d.models.catalog import LocalModelEntry

logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 16 * 1024 * 1024


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("AI worker socket closed unexpectedly.")
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"IPC frame too large ({len(raw)} bytes).")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_frame(sock: socket.socket) -> dict[str, Any]:
    hdr = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    if length <= 0 or length > MAX_FRAME_BYTES:
        raise ValueError(f"Invalid IPC frame length: {length}")
    raw = _recv_exact(sock, length)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("AI worker response must be a JSON object.")
    return data


class Hunyuan3DLocalBackend(GenerationBackendAdapter):
    """Supervises the isolated D:\\Forge3D\\.venv-ai Python process running worker_server.py."""

    backend_id = "hy3dgen_local"
    display_name = "Hunyuan3D Local Worker (.venv-ai)"

    def __init__(
        self,
        worker_python: Path,
        *,
        max_jobs_before_recycle: int = 4,
        max_idle_rss_mb: float = 3500.0,
    ) -> None:
        self.worker_python = worker_python
        self.max_jobs_before_recycle = max(1, int(max_jobs_before_recycle))
        self.max_idle_rss_mb = float(max_idle_rss_mb)
        self._jobs_completed_on_worker: int = 0
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._owned_pid: int | None = None
        self._host: str = "127.0.0.1"
        self._port: int = 0
        self._token: str = ""
        self._port_file: Path | None = None
        self._log_file: Path | None = None
        self._log_fh = None
        self._loaded_model: str = ""

    @property
    def owned_pid(self) -> int | None:
        return self._owned_pid

    def is_running(self) -> bool:
        if self._proc is None:
            return False
        if self._proc.poll() is not None:
            self._owned_pid = None
            self._loaded_model = ""
            return False
        return True

    def ensure_worker_started(self, startup_timeout: float = 40.0) -> None:
        with self._lock:
            if self.is_running() and self._port > 0:
                return
            self._cleanup_temp_locked()

            py_exe = Path(self.worker_python)
            if not py_exe.exists():
                raise FileNotFoundError(
                    f"Isolated AI worker Python not found at: {py_exe}\n"
                    "Run scripts/setup_ai_venv.ps1 to initialize D:\\Forge3D\\.venv-ai."
                )

            worker_script = Path(__file__).resolve().parents[1] / "worker_server.py"
            tmp_dir = Path(tempfile.gettempdir()) / "forge3d_ai_ipc"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            token = secrets.token_hex(32)
            port_file = tmp_dir / f"ai_worker_{secrets.token_hex(8)}.json"
            log_file = tmp_dir / f"ai_worker_{secrets.token_hex(6)}.log"
            log_fh = log_file.open("wb")

            env = os.environ.copy()
            env["FORGE3D_AI_TOKEN"] = token
            env["FORGE3D_AI_PORT_FILE"] = str(port_file)
            env["PYTHONUNBUFFERED"] = "1"
            # Prevent silent downloads into ~/.cache/huggingface & block external sockets
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["HF_DATASETS_OFFLINE"] = "1"
            env["FORGE3D_STRICT_OFFLINE"] = "1"
            env["FORGE3D_PARENT_PID"] = str(os.getpid())

            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            logger.info("Starting isolated AI worker: %s %s", py_exe, worker_script)
            proc = subprocess.Popen(
                [str(py_exe), str(worker_script)],
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
            self._proc = proc
            self._owned_pid = proc.pid
            self._token = token
            self._port_file = port_file
            self._log_file = log_file
            self._log_fh = log_fh
            self._loaded_model = ""

            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out = ""
                    if log_file.exists():
                        try:
                            out = log_file.read_text(encoding="utf-8", errors="replace")[-1200:]
                        except Exception:
                            pass
                    self._cleanup_temp_locked()
                    self._owned_pid = None
                    raise RuntimeError(f"AI worker exited prematurely (code {proc.returncode}): {out.strip()}")
                if port_file.exists():
                    try:
                        data = json.loads(port_file.read_text(encoding="utf-8"))
                        self._host = str(data["host"])
                        self._port = int(data["port"])
                        logger.info("AI worker ready on %s:%d (PID %d)", self._host, self._port, proc.pid)
                        return
                    except Exception:
                        pass
                time.sleep(0.1)

            self._emergency_stop_locked()
            raise TimeoutError(f"Timed out waiting for AI worker startup ({startup_timeout}s).")

    def _request_once(
        self,
        cmd: str,
        params: dict[str, Any] | None = None,
        event_cb: ProgressEventFn | None = None,
        timeout: float = 600.0,
        token_override: str | None = None,
    ) -> dict[str, Any]:
        req = {
            "id": uuid4().hex,
            "token": self._token if token_override is None else token_override,
            "cmd": cmd,
            "params": params or {},
        }
        try:
            with socket.create_connection((self._host, self._port), timeout=timeout) as sock:
                sock.settimeout(timeout)
                _send_frame(sock, req)
                while True:
                    msg = _recv_frame(sock)
                    if msg.get("type") == "event":
                        if event_cb:
                            event_cb(msg)
                        continue
                    if not msg.get("ok"):
                        code = str(msg.get("error_code") or "ERROR")
                        err = str(msg.get("error") or "Unknown AI worker error")
                        if code == "CANCELLED":
                            raise GenerationCancelledError(err)
                        if code in ("CUDA_OOM", "INSUFFICIENT_MEMORY"):
                            raise GenerationOOMError(err)
                        raise RuntimeError(err)
                    return msg.get("result") or {}
        except (ConnectionError, OSError) as exc:
            tail = ""
            if self._log_file and self._log_file.exists():
                try:
                    tail = self._log_file.read_text(encoding="utf-8", errors="replace")[-2000:].strip()
                except Exception:
                    pass
            if tail:
                raise RuntimeError(f"AI worker connection error ({exc}). Worker log tail:\n{tail}") from exc
            raise

    def env_info(self) -> dict[str, Any]:
        self.ensure_worker_started()
        res = self._request_once("env_info", timeout=30.0)
        self._loaded_model = str(res.get("loaded_model_id") or "")
        return res

    def test_offline_guard(self, host: str = "huggingface.co", port: int = 443) -> dict[str, Any]:
        self.ensure_worker_started()
        return self._request_once("test_offline_guard", {"host": host, "port": port}, timeout=10.0)

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        if not self.is_running() or not self._loaded_model:
            return False
        if model_id is None:
            return True
        return self._loaded_model == model_id

    def loaded_model_id(self) -> str:
        return self._loaded_model if self.is_running() else ""

    def load_model(self, entry: LocalModelEntry, models_dir: Path, low_vram_offload: bool = False) -> dict[str, Any]:
        if self.is_running() and self._jobs_completed_on_worker >= self.max_jobs_before_recycle:
            logger.info(
                "Recycling AI worker PID %s after %d completed jobs to prevent memory drift.",
                self._owned_pid, self._jobs_completed_on_worker,
            )
            self.shutdown()
            self._jobs_completed_on_worker = 0
        target_dir = entry.model_dir(models_dir)
        ckpt_path = target_dir / entry.checkpoint_rel_path if entry.checkpoint_rel_path else Path()
        config_path = target_dir / entry.config_rel_path if entry.config_rel_path else Path()
        self.ensure_worker_started()
        res = self._request_once(
            "load_model",
            {
                "model_id": entry.model_id,
                "ckpt_path": str(ckpt_path),
                "config_path": str(config_path),
                "low_vram_offload": low_vram_offload,
            },
            timeout=180.0,
        )
        self._loaded_model = entry.model_id
        return res

    def unload_model(self) -> dict[str, Any]:
        if not self.is_running():
            self._loaded_model = ""
            return {"unloaded": True}
        res = self._request_once("unload_model", timeout=30.0)
        self._loaded_model = ""
        rss_mb = float((res.get("memory_telemetry") or {}).get("worker_rss_mb") or 0.0)
        if rss_mb <= 0.0 and self._owned_pid is not None:
            try:
                rss_mb = float(psutil.Process(self._owned_pid).memory_info().rss) / (1024**2)
            except Exception:
                rss_mb = 0.0
        if rss_mb > self.max_idle_rss_mb:
            logger.info(
                "Recycling AI worker PID %s after unload (RSS %.0f MiB > %.0f MiB cap).",
                self._owned_pid, rss_mb, self.max_idle_rss_mb,
            )
            self.shutdown()
            res["worker_recycled"] = True
        return res

    def generate_candidate(
        self,
        entry: LocalModelEntry,
        references: PreparedReferenceBundle,
        params: GenerationParams,
        seed: int,
        output_glb_path: Path,
        event_cb: ProgressEventFn | None = None,
    ) -> dict[str, Any]:
        self.ensure_worker_started()
        res = self._request_once(
            "generate",
            {
                "image_paths": references.backend_image_paths,
                "output_glb_path": str(output_glb_path),
                "num_inference_steps": params.num_inference_steps,
                "guidance_scale": params.guidance_scale,
                "octree_resolution": params.octree_resolution,
                "num_chunks": params.num_chunks,
                "border_ratio": params.border_ratio,
                "use_flashvdm_decoder": params.use_flashvdm_decoder,
                "seed": seed,
                "single_mode": params.input_mode == "single",
                "supports_guidance_scale": entry.supports_guidance_scale,
            },
            event_cb=event_cb,
            timeout=1800.0,
        )
        self._jobs_completed_on_worker += 1
        return res

    def request_cancel(self) -> None:
        if not self.is_running() or self._port <= 0:
            return
        try:
            self._request_once("cancel", timeout=5.0)
        except Exception as exc:
            logger.debug("Cancel signal to AI worker failed: %s", exc)

    def shutdown(self) -> None:
        with self._lock:
            if self.is_running() and self._port > 0:
                try:
                    self._request_once("shutdown", timeout=3.0)
                except Exception:
                    pass
                try:
                    if self._proc is not None:
                        self._proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._emergency_stop_locked()
            self._proc = None
            self._owned_pid = None
            self._port = 0
            self._loaded_model = ""
            self._cleanup_temp_locked()

    def _emergency_stop_locked(self) -> int:
        pid = self._owned_pid
        killed = 0
        if pid is not None:
            try:
                parent = psutil.Process(pid)
                children = parent.children(recursive=True)
                for c in children:
                    try:
                        c.terminate()
                        killed += 1
                    except psutil.Error:
                        pass
                parent.terminate()
                killed += 1
                _, alive = psutil.wait_procs(children + [parent], timeout=3.0)
                for p in alive:
                    try:
                        p.kill()
                    except psutil.Error:
                        pass
                logger.warning("Emergency stop terminated Forge3D-owned AI worker PID %d", pid)
            except psutil.NoSuchProcess:
                pass
            except Exception as exc:
                logger.error("Error stopping AI worker PID %d: %s", pid, exc)
        self._proc = None
        self._owned_pid = None
        self._port = 0
        self._loaded_model = ""
        self._cleanup_temp_locked()
        return killed

    def emergency_stop(self) -> int:
        with self._lock:
            return self._emergency_stop_locked()

    def _cleanup_temp_locked(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        for attr in ("_port_file", "_log_file"):
            p: Path | None = getattr(self, attr)
            if p and p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
            setattr(self, attr, None)
