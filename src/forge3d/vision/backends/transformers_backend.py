"""Isolated Transformers Qwen3-VL backend adapter communicating over authenticated 127.0.0.1 IPC."""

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

import psutil

from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionOOMError,
)

logger = logging.getLogger(__name__)


def _send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("Vision worker socket closed.")
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> dict[str, Any]:
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


class TransformersVisionBackend(VisionBackendAdapter):
    """Runs Qwen3-VL BF16/4-bit NF4 inside isolated D:\\Forge3D\\.venv-vision."""

    backend_id = "transformers_vision_local"
    display_name = "Transformers Vision Worker (.venv-vision)"

    def __init__(self, worker_python: Path) -> None:
        self.worker_python = Path(worker_python)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._owned_pid: int | None = None
        self._port: int = 0
        self._token: str = ""
        self._port_file: Path | None = None
        self._loaded_model: str = ""
        self._cancel_flag = threading.Event()

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure_started(self, timeout: float = 40.0) -> None:
        if self.is_running() and self._port > 0:
            return
        if not self.worker_python.exists():
            raise FileNotFoundError(
                f"Isolated vision worker Python not found: {self.worker_python}\n"
                "Run scripts/setup_vision_venv.ps1 to initialize D:\\Forge3D\\.venv-vision."
            )
        script = Path(__file__).resolve().parents[1] / "vision_worker_server.py"
        tmp_dir = Path(tempfile.gettempdir()) / "forge3d_vision_ipc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(32)
        port_file = tmp_dir / f"vision_worker_{secrets.token_hex(8)}.json"
        env = os.environ.copy()
        env.update(
            {
                "FORGE3D_VISION_TOKEN": token,
                "FORGE3D_VISION_PORT_FILE": str(port_file),
                "FORGE3D_STRICT_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "FORGE3D_PARENT_PID": str(os.getpid()),
            }
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._proc = subprocess.Popen([str(self.worker_python), str(script)], env=env, creationflags=creation_flags)
        self._owned_pid = self._proc.pid
        self._token = token
        self._port_file = port_file
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"Vision worker exited prematurely (code {self._proc.returncode}).")
            if port_file.exists():
                data = json.loads(port_file.read_text(encoding="utf-8"))
                self._port = int(data["port"])
                return
            time.sleep(0.1)
        raise TimeoutError("Timed out starting Transformers vision worker.")

    def _call(self, cmd: str, params: dict[str, Any] | None = None, timeout: float = 240.0) -> dict[str, Any]:
        with socket.create_connection(("127.0.0.1", self._port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            _send_frame(sock, {"token": self._token, "cmd": cmd, "params": params or {}})
            resp = _recv_frame(sock)
            if not resp.get("ok"):
                if resp.get("error_code") == "CUDA_OOM":
                    raise VisionOOMError(str(resp.get("error")))
                raise RuntimeError(str(resp.get("error")))
            return resp.get("result") or {}

    def env_info(self) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "python_exists": self.worker_python.exists(),
            "python_path": str(self.worker_python),
            "running": self.is_running(),
            "loaded_model_id": self.loaded_model_id(),
        }

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        if not self.is_running() or not self._loaded_model:
            return False
        return True if model_id is None else self._loaded_model == model_id

    def loaded_model_id(self) -> str:
        return self._loaded_model if self.is_running() else ""

    def load_model(self, entry: LocalModelEntry, models_dir: Path, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            res = self._call(
                "load_model",
                {
                    "model_id": entry.model_id,
                    "model_dir": str(entry.model_dir(models_dir)),
                    "load_in_4bit": bool(kwargs.get("load_in_4bit", False)),
                },
                timeout=300.0,
            )
            self._loaded_model = entry.model_id
            return res

    def unload_model(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                self._loaded_model = ""
                return {"unloaded": True}
            res = self._call("unload_model", timeout=30.0)
            self._loaded_model = ""
            return res

    def analyze_images(
        self,
        labeled_images: list[tuple[str, Path]],
        system_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Vision inference cancelled.")
        res = self._call(
            "analyze",
            {
                "labeled_images": [[lbl, str(p)] for lbl, p in labeled_images],
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
            },
            timeout=240.0,
        )
        return str(res.get("text", ""))

    def request_cancel(self) -> None:
        self._cancel_flag.set()

    def shutdown(self) -> None:
        with self._lock:
            if self.is_running():
                try:
                    self._call("shutdown", timeout=3.0)
                except Exception:
                    self.emergency_stop()
            self._loaded_model = ""

    def emergency_stop(self) -> int:
        pid = self._owned_pid
        killed = 0
        if pid is not None:
            try:
                p = psutil.Process(pid)
                p.kill()
                killed = 1
            except psutil.NoSuchProcess:
                pass
        self._proc = None
        self._owned_pid = None
        self._port = 0
        self._loaded_model = ""
        if self._port_file and self._port_file.exists():
            try:
                self._port_file.unlink()
            except OSError:
                pass
        return killed
