"""Local llama.cpp (llama-server.exe) VLM backend bound strictly to 127.0.0.1 with API-key auth."""

from __future__ import annotations

import base64
import gc
import io
import json
import logging
import os
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import psutil
from PIL import Image

from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionOOMError,
)

logger = logging.getLogger(__name__)


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _encode_image_data_uri(
    path: Path,
    bg_rgb: tuple[int, int, int] = (128, 128, 128),
    max_dim: int = 768,
) -> str:
    """Encode an image as a PNG data URI, downscaling large inputs safely & compositing alpha onto mid-gray.

    llama.cpp otherwise composites transparent RGBA pixels onto black (0,0,0) and overflows
    its context window when multiple 2048px+ reference images are attached unscaled.
    Original files on disk are NEVER modified.
    """
    with Image.open(path) as im:
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (
            im.mode == "P" and "transparency" in im.info
        )
        if has_alpha:
            rgba = im.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
            comp = Image.alpha_composite(canvas, rgba)
            rgb = comp.convert("RGB")
            rgba.close()
            canvas.close()
            comp.close()
        else:
            rgb = im.convert("RGB")
        try:
            if max_dim > 0 and max(rgb.width, rgb.height) > max_dim:
                scale = max_dim / float(max(rgb.width, rgb.height))
                nw = max(1, int(round(rgb.width * scale)))
                nh = max(1, int(round(rgb.height * scale)))
                resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                rgb.close()
                rgb = resized
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        finally:
            rgb.close()
    return f"data:image/png;base64,{b64}"


def build_multimodal_messages(
    labeled_images: list[tuple[str, Path]],
    system_prompt: str,
    user_prompt: str,
    *,
    max_image_dim: int = 768,
) -> list[dict[str, Any]]:
    """Interleave short text labels between images; use plain string content for text-only calls."""
    if not labeled_images:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    content: list[dict[str, Any]] = []
    for idx, (label, path) in enumerate(labeled_images, start=1):
        content.append({"type": "text", "text": f"[Image {idx}: {label}]"})
        content.append({"type": "image_url", "image_url": {"url": _encode_image_data_uri(path, max_dim=max_image_dim)}})
    content.append({"type": "text", "text": user_prompt})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


class LlamaCppVisionBackend(VisionBackendAdapter):
    """Supervises a Forge3D-owned local llama-server.exe process for Qwen3-VL GGUF inference."""

    backend_id = "llamacpp_local"
    display_name = "llama.cpp Local Server (CUDA GGUF)"

    def __init__(self, server_executable: str | Path = "", context_size: int = 16384) -> None:
        self.server_executable = str(server_executable or "")
        self.context_size = int(context_size)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._owned_pid: int | None = None
        self._port: int = 0
        self._api_key: str = ""
        self._loaded_model: str = ""
        self._log_file: Path | None = None
        self._log_fh = None
        self._cancel_flag = threading.Event()
        self.last_usage: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "grammar_fallback_used": False,
        }

    def _resolve_server_exe(self, models_dir: Path | None = None) -> Path | None:
        if self.server_executable:
            p = Path(self.server_executable)
            if p.exists():
                return p
        candidates: list[Path] = []
        if models_dir is not None:
            candidates.append(models_dir / "runtime" / "llama_cpp_bin" / "llama-server.exe")
        repo_root = Path(__file__).resolve().parents[4]
        candidates.append(repo_root / "llama_cpp_bin" / "llama-server.exe")
        candidates.append(Path(r"D:\llama.cpp\llama-server.exe"))
        for c in candidates:
            if c.exists():
                return c
        return None

    def is_running(self) -> bool:
        if self._proc is None:
            return False
        if self._proc.poll() is not None:
            self._owned_pid = None
            self._loaded_model = ""
            return False
        return True

    def env_info(self) -> dict[str, Any]:
        exe = self._resolve_server_exe()
        return {
            "backend_id": self.backend_id,
            "server_found": exe is not None,
            "server_path": str(exe) if exe else "",
            "running": self.is_running(),
            "pid": self._owned_pid,
            "loaded_model_id": self.loaded_model_id(),
            "context_size": self.context_size,
        }

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        if not self.is_running() or not self._loaded_model:
            return False
        return True if model_id is None else self._loaded_model == model_id

    def loaded_model_id(self) -> str:
        return self._loaded_model if self.is_running() else ""

    def process_memory_mb(self) -> float | None:
        pid = self._owned_pid
        if pid is None:
            return None
        try:
            return round(psutil.Process(pid).memory_info().rss / (1024**2), 1)
        except psutil.Error:
            return None

    def system_memory_snapshot(self) -> dict[str, float]:
        """Collect system RAM, swap, Forge3D process RSS, and llama-server (+ children) RSS."""
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        server_rss = 0.0
        child_rss = 0.0
        if self._owned_pid is not None:
            try:
                p = psutil.Process(self._owned_pid)
                server_rss = p.memory_info().rss / (1024**2)
                for ch in p.children(recursive=True):
                    try:
                        child_rss += ch.memory_info().rss / (1024**2)
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
        try:
            self_rss = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
        except psutil.Error:
            self_rss = 0.0
        return {
            "total_ram_mb": round(vm.total / (1024**2), 1),
            "used_ram_mb": round(vm.used / (1024**2), 1),
            "available_ram_mb": round(vm.available / (1024**2), 1),
            "ram_percent": round(float(vm.percent), 1),
            "swap_used_mb": round(sw.used / (1024**2), 1),
            "swap_percent": round(float(sw.percent), 1),
            "server_rss_mb": round(server_rss, 1),
            "server_children_rss_mb": round(child_rss, 1),
            "self_rss_mb": round(self_rss, 1),
        }

    def load_model(self, entry: LocalModelEntry, models_dir: Path, **kwargs: Any) -> dict[str, Any]:
        exe = self._resolve_server_exe(models_dir)
        if exe is None:
            raise FileNotFoundError(
                "llama-server.exe not found. Install the llama.cpp Windows CUDA runtime in Model Manager "
                "or configure 'llama_server_path' in Settings."
            )

        target_dir = entry.model_dir(models_dir)
        if entry.external_checkpoint_path:
            model_path = Path(entry.external_checkpoint_path)
        else:
            model_path = target_dir / entry.checkpoint_rel_path
        mmproj_rel = ""
        for f in entry.files:
            if "mmproj" in f.rel_path.lower():
                mmproj_rel = f.rel_path
                break
        mmproj_path = (target_dir / mmproj_rel) if mmproj_rel else Path()

        if not model_path.exists():
            raise FileNotFoundError(f"Vision model GGUF missing: {model_path}. Install '{entry.model_id}' first.")
        if not mmproj_rel or not mmproj_path.exists():
            raise FileNotFoundError(f"Vision projector mmproj GGUF missing: {mmproj_path}.")

        with self._lock:
            if self.is_model_loaded(entry.model_id):
                return {"already_loaded": True, "model_id": entry.model_id, "load_seconds": 0.0}
            self._shutdown_locked()

            n_ctx = int(kwargs.get("context_size", self.context_size))
            startup_timeout = float(kwargs.get("startup_timeout", 180.0))
            extra_args = list(entry.extra_launch_args) + list(kwargs.get("extra_launch_args", []))

            # Check live free VRAM and pick conservative offload settings if tight
            snap = GpuResourceManager._probe_nvidia_smi()
            est_mb = entry.estimated_vram_gb * 1024.0
            if "n_gpu_layers" in kwargs and kwargs["n_gpu_layers"] is not None:
                n_gpu_layers = int(kwargs["n_gpu_layers"])
                mmproj_offload = bool(kwargs.get("mmproj_offload", True))
            else:
                n_gpu_layers = 99
                mmproj_offload = bool(kwargs.get("mmproj_offload", True))
                if snap.available and snap.free_mb > 0:
                    if snap.free_mb < est_mb + 1500.0:
                        mmproj_offload = False
                        logger.info(
                            "VRAM tight (%.0f MiB free vs %.0f MiB est); keeping mmproj on CPU (--no-mmproj-offload).",
                            snap.free_mb,
                            est_mb,
                        )
                    if est_mb >= 12000.0 and snap.free_mb < 12800.0:
                        n_gpu_layers = 28 if snap.free_mb < 11000.0 else 32
                        logger.info(
                            "VRAM free %.0f MiB < 12800 MiB for large model; stepping -ngl down to %d.",
                            snap.free_mb,
                            n_gpu_layers,
                        )

            attempts: list[tuple[int, bool]] = [(n_gpu_layers, mmproj_offload)]
            # Single conservative fallback retry if GPU offload attempt hits OOM
            if n_gpu_layers > 28 or mmproj_offload:
                attempts.append((min(n_gpu_layers, 28), False))

            last_oom: VisionOOMError | None = None
            for attempt_idx, (ngl, proj_gpu) in enumerate(attempts):
                try:
                    return self._start_server_locked(
                        exe=exe,
                        entry=entry,
                        model_path=model_path,
                        mmproj_path=mmproj_path,
                        n_ctx=n_ctx,
                        n_gpu_layers=ngl,
                        mmproj_offload=proj_gpu,
                        extra_args=extra_args,
                        startup_timeout=startup_timeout,
                    )
                except VisionOOMError as exc:
                    last_oom = exc
                    if attempt_idx + 1 < len(attempts):
                        next_ngl, next_proj = attempts[attempt_idx + 1]
                        logger.warning(
                            "llama-server hit CUDA OOM with -ngl %d (mmproj_offload=%s); retrying conservatively with -ngl %d (mmproj_offload=%s).",
                            ngl,
                            proj_gpu,
                            next_ngl,
                            next_proj,
                        )
                        continue
                    raise
            if last_oom is not None:
                raise last_oom
            raise RuntimeError("Failed to start llama-server.")

    def _start_server_locked(
        self,
        *,
        exe: Path,
        entry: LocalModelEntry,
        model_path: Path,
        mmproj_path: Path,
        n_ctx: int,
        n_gpu_layers: int,
        mmproj_offload: bool,
        extra_args: list[str],
        startup_timeout: float,
    ) -> dict[str, Any]:
        port = _find_free_loopback_port()
        api_key = secrets.token_hex(32)
        tmp_dir = Path(tempfile.gettempdir()) / "forge3d_vision_ipc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_file = tmp_dir / f"llama_server_{secrets.token_hex(6)}.log"
        log_fh = log_file.open("wb")

        cmd = [
            str(exe),
            "-m", str(model_path),
            "--mmproj", str(mmproj_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", api_key,
            "-ngl", str(n_gpu_layers),
            "-c", str(n_ctx),
            "--parallel", "1",
            "--no-webui",
        ]
        if not mmproj_offload:
            cmd.append("--no-mmproj-offload")
        if extra_args:
            cmd.extend(extra_args)

        redacted_cmd = list(cmd)
        if "--api-key" in redacted_cmd:
            idx = redacted_cmd.index("--api-key")
            if idx + 1 < len(redacted_cmd):
                redacted_cmd[idx + 1] = "<REDACTED>"

        t0 = time.monotonic()
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        logger.info(
            "Launching local llama-server on 127.0.0.1:%d for %s (-ngl %d, mmproj_offload=%s)",
            port,
            entry.model_id,
            n_gpu_layers,
            mmproj_offload,
        )
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        self._proc = proc
        self._owned_pid = proc.pid
        self._port = port
        self._api_key = api_key
        self._log_file = log_file
        self._log_fh = log_fh

        health_url = f"http://127.0.0.1:{port}/health"
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = self._read_log_tail()
                self._shutdown_locked()
                low = tail.lower()
                if "out of memory" in low or "cuda_error_out_of_memory" in low or "failed to allocate" in low:
                    raise VisionOOMError(f"llama-server ran out of GPU VRAM:\n{tail}")
                raise RuntimeError(f"llama-server exited prematurely (code {proc.returncode}):\n{tail}")
            try:
                req = urllib.request.Request(health_url, headers={"Authorization": f"Bearer {api_key}"})
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        load_s = round(time.monotonic() - t0, 3)
                        self._loaded_model = entry.model_id
                        rss_mb = self.process_memory_mb()
                        logger.info(
                            "llama-server ready in %.2fs (PID %d, RSS %.1f MiB)",
                            load_s,
                            proc.pid,
                            rss_mb or 0.0,
                        )
                        return {
                            "already_loaded": False,
                            "model_id": entry.model_id,
                            "load_seconds": load_s,
                            "pid": proc.pid,
                            "port": port,
                            "n_gpu_layers": n_gpu_layers,
                            "mmproj_offload": mmproj_offload,
                            "server_rss_mb": rss_mb,
                            "launch_cmd_redacted": redacted_cmd,
                        }
            except Exception:
                pass
            time.sleep(0.25)

        tail = self._read_log_tail()
        self._shutdown_locked()
        raise TimeoutError(f"Timed out waiting for llama-server startup.\n{tail}")

    def unload_model(self) -> dict[str, Any]:
        with self._lock:
            self._shutdown_locked()
            return {"unloaded": True}

    def build_chat_payload(
        self,
        labeled_images: list[tuple[str, Path]],
        system_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        presence_penalty: float = 0.0,
        max_image_dim: int = 768,
    ) -> dict[str, Any]:
        messages = build_multimodal_messages(
            labeled_images,
            system_prompt,
            user_prompt,
            max_image_dim=max_image_dim,
        )
        body: dict[str, Any] = {
            "model": self._loaded_model or "local-vlm",
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "presence_penalty": float(presence_penalty),
            "stream": False,
        }
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "inspection_response", "strict": True, "schema": json_schema},
            }
        return body

    def analyze_images(
        self,
        labeled_images: list[tuple[str, Path]],
        system_prompt: str,
        user_prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        presence_penalty: float = 0.0,
        max_image_dim: int = 768,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if not self.is_running():
            raise RuntimeError("Local llama-server vision model is not loaded.")
        self._cancel_flag.clear()
        vm_now = psutil.virtual_memory()
        if (vm_now.available / (1024**2)) < 1536.0:
            gc.collect()
            vm_after = psutil.virtual_memory()
            logger.warning(
                "Host memory pressure detected before vision call (avail=%.0f MiB -> %.0f MiB after GC, %.1f%% used).",
                vm_now.available / (1024**2),
                vm_after.available / (1024**2),
                vm_after.percent,
            )
        self.last_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "grammar_fallback_used": False,
            "max_image_dim_used": int(max_image_dim),
        }

        body = self.build_chat_payload(
            labeled_images,
            system_prompt,
            user_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            presence_penalty=presence_penalty,
            max_image_dim=max_image_dim,
        )

        try:
            return self._post_chat(body, cancel_event=cancel_event)
        except urllib.error.HTTPError as exc:
            err_txt = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            low = err_txt.lower()
            if "exceed_context_size_error" in low and max_image_dim > 512:
                logger.warning("llama-server context exceeded at max_image_dim=%d; retrying at 512px.", max_image_dim)
                retry_body = self.build_chat_payload(
                    labeled_images,
                    system_prompt,
                    user_prompt,
                    json_schema=json_schema,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    presence_penalty=presence_penalty,
                    max_image_dim=512,
                )
                self.last_usage["max_image_dim_used"] = 512
                return self._post_chat(retry_body, cancel_event=cancel_event)
            if json_schema is not None and exc.code in (400, 422, 500) and (
                "grammar" in low or "schema" in low or "response_format" in low
            ):
                logger.warning("llama-server grammar/schema error; retrying without response_format constraint.")
                self.last_usage["grammar_fallback_used"] = True
                body.pop("response_format", None)
                return self._post_chat(body, cancel_event=cancel_event)
            if "out of memory" in low:
                raise VisionOOMError(err_txt) from exc
            raise RuntimeError(f"llama-server HTTP {exc.code}: {err_txt[:1000]}") from exc

    def _post_chat(self, body: dict[str, Any], cancel_event: threading.Event | None = None) -> str:
        if self._cancel_flag.is_set() or (cancel_event and cancel_event.is_set()):
            raise VisionCancelledError("Vision inference cancelled.")

        url = f"http://127.0.0.1:{self._port}/v1/chat/completions"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        # Execute request in a thread so cancellation stops promptly without hanging
        box: dict[str, Any] = {}

        def _do() -> None:
            try:
                with urllib.request.urlopen(req, timeout=240.0) as resp:
                    box["raw"] = resp.read().decode("utf-8", errors="replace")
            except Exception as exc:
                box["exc"] = exc

        t = threading.Thread(target=_do, daemon=True)
        t.start()
        while t.is_alive():
            if self._cancel_flag.is_set() or (cancel_event and cancel_event.is_set()):
                self.emergency_stop()
                raise VisionCancelledError("Vision inference cancelled by user.")
            t.join(timeout=0.15)

        if "exc" in box:
            raise box["exc"]
        parsed = json.loads(box["raw"])
        usage = parsed.get("usage") or {}
        if isinstance(usage, dict):
            self.last_usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
            self.last_usage["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0)
        return str(parsed["choices"][0]["message"]["content"])

    def request_cancel(self) -> None:
        self._cancel_flag.set()

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown_locked()

    def emergency_stop(self) -> int:
        with self._lock:
            return self._kill_locked()

    def _shutdown_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._kill_locked()
        self._proc = None
        self._owned_pid = None
        self._port = 0
        self._loaded_model = ""
        self._cleanup_log_locked()

    def _kill_locked(self) -> int:
        pid = self._owned_pid
        killed = 0
        if pid is not None:
            try:
                parent = psutil.Process(pid)
                for ch in parent.children(recursive=True):
                    try:
                        ch.kill()
                        killed += 1
                    except psutil.Error:
                        pass
                parent.kill()
                killed += 1
            except psutil.NoSuchProcess:
                pass
            except Exception as exc:
                logger.warning("Failed terminating llama-server PID %d: %s", pid, exc)
        self._proc = None
        self._owned_pid = None
        self._port = 0
        self._loaded_model = ""
        self._cleanup_log_locked()
        return killed

    def _read_log_tail(self) -> str:
        if self._log_file and self._log_file.exists():
            try:
                return self._log_file.read_text(encoding="utf-8", errors="replace")[-1600:].strip()
            except Exception:
                pass
        return ""

    def _cleanup_log_locked(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        if self._log_file and self._log_file.exists():
            try:
                self._log_file.unlink()
            except OSError:
                pass
        self._log_file = None
