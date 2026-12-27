"""Local-only authenticated TCP IPC server executing Blender operations on the main thread."""

from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import bpy

from .protocol import recv_frame, send_frame, verify_token
from .tool_executor import dispatch_tool


class _PendingCommand:
    def __init__(self, request: dict[str, Any]) -> None:
        self.request = request
        self.done = threading.Event()
        self.response: dict[str, Any] = {}


_SERVER_LOCK = threading.Lock()
_SOCK: socket.socket | None = None
_ACCEPT_THREAD: threading.Thread | None = None
_CMD_QUEUE: "queue.Queue[_PendingCommand]" = queue.Queue()
_RUNNING = False
_SHUTDOWN_REQUESTED = False
_TOKEN = ""
_PORT = 0
_LAST_TOOL = ""
_CALLS_HANDLED = 0


def get_bridge_status() -> dict[str, Any]:
    return {
        "running": _RUNNING,
        "mode": "background" if bpy.app.background else "live",
        "port": _PORT,
        "last_tool": _LAST_TOOL,
        "calls_handled": _CALLS_HANDLED,
    }


def request_shutdown() -> None:
    global _SHUTDOWN_REQUESTED
    _SHUTDOWN_REQUESTED = True


def _drain_one_command() -> bool:
    global _LAST_TOOL, _CALLS_HANDLED
    try:
        pending = _CMD_QUEUE.get_nowait()
    except queue.Empty:
        return False

    req = pending.request
    req_id = req.get("id", "")
    tool_name = str(req.get("tool", ""))
    params = req.get("params") if isinstance(req.get("params"), dict) else {}
    _LAST_TOOL = tool_name
    _CALLS_HANDLED += 1

    try:
        result = dispatch_tool(tool_name, params)
        pending.response = {"id": req_id, "ok": True, "result": result, "error": None}
    except Exception as exc:
        pending.response = {
            "id": req_id,
            "ok": False,
            "result": None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    finally:
        pending.done.set()
    return True


def _handle_client(conn: socket.socket) -> None:
    try:
        conn.settimeout(120.0)
        while _RUNNING and not _SHUTDOWN_REQUESTED:
            try:
                req = recv_frame(conn)
            except socket.timeout:
                continue
            except (ConnectionError, EOFError, OSError):
                break
            except Exception as exc:
                try:
                    send_frame(conn, {"id": "", "ok": False, "result": None, "error": str(exc)})
                except OSError:
                    pass
                break

            req_id = req.get("id", "")
            token = str(req.get("token", ""))
            if not verify_token(token, _TOKEN):
                send_frame(
                    conn,
                    {
                        "id": req_id,
                        "ok": False,
                        "result": None,
                        "error": "Authentication failed: invalid session token.",
                    },
                )
                break

            pending = _PendingCommand(req)
            _CMD_QUEUE.put(pending)
            long_tools = {
                "bake_high_to_low_maps",
                "generate_decimated_proxy",
                "render_texture_proof_views",
                "render_projection_views",
                "export_textured_pbr_glb",
                "export_exr_to_raw_f32",
                "unwrap_proxy_smart_uv",
                "repair_small_unintended_boundaries",
                "reconstruct_facial_anatomy",
                "bake_v5_textures_onto_r3b_skin",
                "apply_transferred_textures_to_blend",
                "render_facial_anatomy_poses",
            }
            wait_s = 900.0 if req.get("tool") in long_tools else 115.0
            completed = pending.done.wait(timeout=wait_s)
            if not completed:
                send_frame(
                    conn,
                    {
                        "id": req_id,
                        "ok": False,
                        "result": None,
                        "error": f"Timed out waiting for Blender main thread to execute '{req.get('tool')}'.",
                    },
                )
                continue
            send_frame(conn, pending.response)
            if req.get("tool") == "shutdown":
                break
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _accept_loop(sock: socket.socket) -> None:
    sock.settimeout(0.5)
    while _RUNNING and not _SHUTDOWN_REQUESTED:
        try:
            conn, _addr = sock.accept()
        except socket.timeout:
            continue
        except OSError:
            break
        t = threading.Thread(target=_handle_client, args=(conn,), daemon=True)
        t.start()


def _live_timer_callback() -> float | None:
    if not _RUNNING:
        return None
    while _drain_one_command():
        pass
    if _SHUTDOWN_REQUESTED:
        stop_server()
        try:
            bpy.ops.wm.quit_blender()
        except Exception:
            pass
        return None
    return 0.05


@bpy.app.handlers.persistent
def _on_load_post(_dummy: Any) -> None:
    """Keep the IPC timer alive in Live GUI mode after restoring a .blend checkpoint."""
    if _RUNNING and not bpy.app.background:
        if not bpy.app.timers.is_registered(_live_timer_callback):
            bpy.app.timers.register(_live_timer_callback, first_interval=0.05, persistent=True)


def start_server(token: str | None = None, port_file: str | None = None) -> dict[str, Any]:
    global _SOCK, _ACCEPT_THREAD, _RUNNING, _SHUTDOWN_REQUESTED, _TOKEN, _PORT
    with _SERVER_LOCK:
        if _RUNNING:
            return get_bridge_status()

        resolved_token = token or os.environ.get("FORGE3D_IPC_TOKEN", "")
        if not resolved_token:
            raise RuntimeError("FORGE3D_IPC_TOKEN is required to start the Forge3D Bridge server.")
        resolved_port_file = port_file or os.environ.get("FORGE3D_IPC_PORT_FILE", "")

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(8)
        _PORT = int(sock.getsockname()[1])
        _SOCK = sock
        _TOKEN = resolved_token
        _SHUTDOWN_REQUESTED = False
        _RUNNING = True

        if resolved_port_file:
            pf = Path(resolved_port_file)
            pf.parent.mkdir(parents=True, exist_ok=True)
            tmp = pf.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"host": "127.0.0.1", "port": _PORT, "pid": os.getpid()}),
                encoding="utf-8",
            )
            os.replace(tmp, pf)

        _ACCEPT_THREAD = threading.Thread(target=_accept_loop, args=(sock,), daemon=True)
        _ACCEPT_THREAD.start()

        if not bpy.app.background:
            if _on_load_post not in bpy.app.handlers.load_post:
                bpy.app.handlers.load_post.append(_on_load_post)
            if not bpy.app.timers.is_registered(_live_timer_callback):
                bpy.app.timers.register(_live_timer_callback, first_interval=0.05, persistent=True)

        return get_bridge_status()


def run_background_loop() -> None:
    """Main-thread command drain loop used in Blender --background headless mode."""
    try:
        while _RUNNING and not _SHUTDOWN_REQUESTED:
            handled = _drain_one_command()
            if not handled:
                time.sleep(0.02)
    finally:
        # Flush any final response before exiting
        time.sleep(0.1)
        stop_server()


def stop_server() -> None:
    global _SOCK, _RUNNING
    with _SERVER_LOCK:
        _RUNNING = False
        if _SOCK is not None:
            try:
                _SOCK.close()
            except OSError:
                pass
            _SOCK = None
