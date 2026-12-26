"""Length-prefixed JSON framing and constant-time token verification (stdlib only)."""

from __future__ import annotations

import hmac
import json
import socket
import struct
from typing import Any

MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("IPC socket closed while reading frame.")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"IPC frame exceeds max size ({len(raw)} bytes).")
    header = struct.pack("!I", len(raw))
    sock.sendall(header + raw)


def recv_frame(sock: socket.socket) -> dict[str, Any]:
    header = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", header)
    if length <= 0 or length > MAX_FRAME_BYTES:
        raise ValueError(f"Invalid IPC frame length: {length}")
    raw = _recv_exact(sock, length)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("IPC payload must be a JSON object.")
    return data


def verify_token(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
