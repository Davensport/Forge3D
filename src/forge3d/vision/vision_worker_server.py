"""Isolated local VLM inference worker for D:\\Forge3D\\.venv-vision (Transformers Qwen3-VL BF16/4-bit)."""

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
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", ""}


def _install_strict_offline_guard() -> None:
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _is_local(addr: Any) -> bool:
        if isinstance(addr, tuple) and addr:
            return str(addr[0]).strip().lower() in _LOOPBACK_HOSTS
        return True

    def _c(self: socket.socket, addr: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_local(addr):
            raise OSError(f"Forge3D vision strict offline mode blocked {addr!r}.")
        return orig_connect(self, addr)

    def _cx(self: socket.socket, addr: Any) -> int:
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_local(addr):
            raise OSError(f"Forge3D vision strict offline mode blocked {addr!r}.")
        return orig_connect_ex(self, addr)

    socket.socket.connect = _c  # type: ignore[method-assign]
    socket.socket.connect_ex = _cx  # type: ignore[method-assign]


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("Vision worker socket closed.")
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_frame(sock: socket.socket) -> dict[str, Any]:
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    if length <= 0 or length > MAX_FRAME_BYTES:
        raise ValueError(f"Invalid frame length: {length}")
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


class _VisionWorkerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = True
        self.model: Any = None
        self.processor: Any = None
        self.loaded_model_id: str = ""

    def _cuda_stats(self) -> dict[str, Any]:
        try:
            import torch

            if not torch.cuda.is_available():
                return {"cuda_available": False}
            free_b, total_b = torch.cuda.mem_get_info()
            return {
                "cuda_available": True,
                "vram_free_mb": round(free_b / (1024**2), 1),
                "vram_total_mb": round(total_b / (1024**2), 1),
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            }
        except Exception as exc:
            return {"cuda_available": False, "error": str(exc)}

    def unload(self) -> dict[str, Any]:
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        self.loaded_model_id = ""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return {"unloaded": True, **self._cuda_stats()}

    def load(self, params: dict[str, Any]) -> dict[str, Any]:
        model_id = str(params["model_id"])
        model_dir = Path(params["model_dir"]).resolve()
        load_4bit = bool(params.get("load_in_4bit", False))
        if not model_dir.exists():
            raise FileNotFoundError(f"Vision model directory not found: {model_dir}")
        self.unload()

        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        t0 = time.monotonic()
        kwargs: dict[str, Any] = {"device_map": "auto", "local_files_only": True}
        if load_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["dtype"] = torch.bfloat16

        self.processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir), **kwargs)
        self.loaded_model_id = model_id
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return {"model_id": model_id, "load_seconds": round(time.monotonic() - t0, 3), **self._cuda_stats()}

    def analyze(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.model is None or self.processor is None:
            raise RuntimeError("No vision model loaded.")
        import torch
        from PIL import Image

        labeled_images: list[list[str]] = params["labeled_images"]
        system_prompt = str(params["system_prompt"])
        user_prompt = str(params["user_prompt"])
        max_new = int(params.get("max_tokens", 2048))

        content: list[dict[str, Any]] = []
        pil_imgs: list[Image.Image] = []
        for idx, (lbl, path_str) in enumerate(labeled_images, start=1):
            content.append({"type": "text", "text": f"[Image {idx}: {lbl}]"})
            with Image.open(path_str) as im:
                rgb = im.convert("RGB").copy()
            pil_imgs.append(rgb)
            content.append({"type": "image", "image": rgb})
        content.append({"type": "text", "text": user_prompt})
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]

        t0 = time.monotonic()
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            gen_ids = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs["input_ids"], gen_ids)]
        text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return {
            "text": text,
            "inference_seconds": round(time.monotonic() - t0, 3),
            **self._cuda_stats(),
        }


def _parent_watchdog(parent_pid: int, state: _VisionWorkerState, srv: socket.socket) -> None:
    import psutil

    while state.running:
        time.sleep(2.0)
        if not psutil.pid_exists(parent_pid):
            state.running = False
            try:
                srv.close()
            except OSError:
                pass
            state.unload()
            os._exit(0)


def main() -> int:
    if os.environ.get("FORGE3D_STRICT_OFFLINE") == "1":
        _install_strict_offline_guard()
    token = os.environ["FORGE3D_VISION_TOKEN"]
    port_file = Path(os.environ["FORGE3D_VISION_PORT_FILE"])

    state = _VisionWorkerState()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.5)
    port = int(srv.getsockname()[1])

    parent_raw = os.environ.get("FORGE3D_PARENT_PID", "").strip()
    if parent_raw.isdigit() and int(parent_raw) > 0:
        threading.Thread(target=_parent_watchdog, args=(int(parent_raw), state, srv), daemon=True).start()

    port_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = port_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({"host": "127.0.0.1", "port": port, "pid": os.getpid()}), encoding="utf-8")
    os.replace(tmp, port_file)

    try:
        while state.running:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            try:
                req = _recv_frame(conn)
                if not hmac.compare_digest(str(req.get("token", "")), token):
                    _send_frame(conn, {"ok": False, "error": "Invalid vision worker token."})
                    continue
                cmd = str(req.get("cmd", ""))
                params = req.get("params") or {}
                with state.lock:
                    if cmd == "env_info":
                        res = {"pid": os.getpid(), "loaded_model_id": state.loaded_model_id, **state._cuda_stats()}
                    elif cmd == "load_model":
                        res = state.load(params)
                    elif cmd == "unload_model":
                        res = state.unload()
                    elif cmd == "analyze":
                        res = state.analyze(params)
                    elif cmd == "shutdown":
                        state.running = False
                        res = state.unload()
                    else:
                        raise ValueError(f"Unknown vision command: {cmd}")
                _send_frame(conn, {"ok": True, "result": res})
            except Exception as exc:
                code = "CUDA_OOM" if "out of memory" in str(exc).lower() else "ERROR"
                _send_frame(conn, {"ok": False, "error_code": code, "error": str(exc), "tb": traceback.format_exc()})
            finally:
                conn.close()
    finally:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
