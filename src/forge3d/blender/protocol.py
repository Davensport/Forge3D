"""Forge3D-side authenticated length-prefixed TCP IPC client."""

from __future__ import annotations

import json
import socket
import struct
import threading
from typing import Any
from uuid import uuid4

MAX_FRAME_BYTES = 16 * 1024 * 1024


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("Blender IPC connection closed unexpectedly.")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"IPC frame exceeds max size ({len(raw)} bytes).")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_frame(sock: socket.socket) -> dict[str, Any]:
    header = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", header)
    if length <= 0 or length > MAX_FRAME_BYTES:
        raise ValueError(f"Invalid IPC frame length: {length}")
    raw = _recv_exact(sock, length)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("IPC response must be a JSON object.")
    return data


class BlenderIPCError(RuntimeError):
    """Raised when a Blender IPC call fails or returns an error envelope."""


class BlenderIPCClient:
    """Thread-safe persistent localhost TCP client for forge3d_bridge."""

    def __init__(self, host: str, port: int, token: str, timeout: float = 60.0) -> None:
        self.host = host
        self.port = port
        self._token = token
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        with self._lock:
            self._close_locked()
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.settimeout(self.timeout)
            self._sock = sock

    def _close_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def call(
        self,
        tool: str,
        params: dict[str, Any] | None = None,
        token_override: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        req = {
            "id": uuid4().hex,
            "token": self._token if token_override is None else token_override,
            "tool": tool,
            "params": params or {},
        }
        with self._lock:
            eff_timeout = timeout if timeout is not None else self.timeout
            resp: dict[str, Any] | None = None
            for attempt in range(2):
                if self._sock is None:
                    sock = socket.create_connection((self.host, self.port), timeout=eff_timeout)
                    sock.settimeout(eff_timeout)
                    self._sock = sock
                else:
                    self._sock.settimeout(eff_timeout)
                try:
                    send_frame(self._sock, req)
                    resp = recv_frame(self._sock)
                    break
                except ConnectionError as exc:
                    self._close_locked()
                    if attempt == 0 and token_override is None:
                        continue
                    raise BlenderIPCError(f"IPC communication error calling '{tool}': {exc}") from exc
                except OSError as exc:
                    self._close_locked()
                    raise BlenderIPCError(f"IPC communication error calling '{tool}': {exc}") from exc
            assert resp is not None

            if not resp.get("ok"):
                err = resp.get("error") or "Unknown Blender bridge error"
                raise BlenderIPCError(str(err))
            return resp.get("result") or {}
