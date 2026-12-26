"""PID-scoped Blender subprocess manager (never kills unrelated user Blender instances)."""

from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import tempfile
import time
from pathlib import Path

import psutil

from forge3d.core.models import BlenderMode

logger = logging.getLogger(__name__)


def _find_addon_root() -> Path:
    # src/forge3d/blender/process.py -> repo root is 3 levels up from src
    repo_root = Path(__file__).resolve().parents[3]
    addon_root = repo_root / "blender_addon"
    if (addon_root / "forge3d_bridge").exists():
        return addon_root
    raise FileNotFoundError(f"Could not locate blender_addon/forge3d_bridge at {addon_root}")


class BlenderProcessManager:
    """Spawns, tracks, and safely terminates ONLY the Blender process owned by Forge3D."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._owned_pid: int | None = None
        self._mode: BlenderMode | None = None
        self._token: str = ""
        self._port_file: Path | None = None
        self._log_file: Path | None = None
        self._log_fh = None
        self._host: str = "127.0.0.1"
        self._port: int = 0
        self._executable: str = ""

    @property
    def owned_pid(self) -> int | None:
        return self._owned_pid

    @property
    def mode(self) -> BlenderMode | None:
        return self._mode

    @property
    def token(self) -> str:
        return self._token

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def executable(self) -> str:
        return self._executable

    def is_running(self) -> bool:
        if self._proc is None:
            return False
        if self._proc.poll() is not None:
            self._owned_pid = None
            return False
        return True

    def launch(
        self,
        blender_executable: str,
        mode: BlenderMode,
        blend_file: Path | None = None,
        startup_timeout: float = 25.0,
    ) -> tuple[str, int, str]:
        """Launch an owned Blender instance and wait for its authenticated IPC port file."""
        if self.is_running():
            raise RuntimeError(f"An owned Blender instance (PID {self._owned_pid}) is already running.")

        exe = Path(blender_executable)
        if not exe.exists():
            raise FileNotFoundError(f"Blender executable not found: {exe}")

        addon_root = _find_addon_root()
        bootstrap_script = Path(__file__).resolve().parent / "bootstrap.py"

        tmp_dir = Path(tempfile.gettempdir()) / "forge3d_ipc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(32)
        port_file = tmp_dir / f"bridge_{secrets.token_hex(8)}.json"

        env = os.environ.copy()
        env["FORGE3D_IPC_TOKEN"] = token
        env["FORGE3D_IPC_PORT_FILE"] = str(port_file)
        env["FORGE3D_ADDON_ROOT"] = str(addon_root)
        env["FORGE3D_CLEAN_STARTUP"] = "1" if blend_file is None else "0"

        cmd = [str(exe)]
        if mode == BlenderMode.BACKGROUND:
            cmd.append("--background")
        cmd.append("--factory-startup")
        if blend_file is not None and blend_file.exists():
            cmd.append(str(blend_file.resolve()))
        cmd.extend(["--python", str(bootstrap_script)])

        logger.info("Launching Blender (%s): %s", mode.value, " ".join(cmd))
        creation_flags = 0
        log_file: Path | None = None
        log_fh = None
        if os.name == "nt" and mode == BlenderMode.BACKGROUND:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if mode == BlenderMode.BACKGROUND:
            # Write stdout/stderr to a file rather than an unread PIPE to prevent OS pipe-buffer deadlocks
            log_file = tmp_dir / f"blender_{secrets.token_hex(6)}.log"
            log_fh = log_file.open("wb")

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL if mode == BlenderMode.LIVE else log_fh,
            stderr=subprocess.DEVNULL if mode == BlenderMode.LIVE else subprocess.STDOUT,
            creationflags=creation_flags,
        )
        self._proc = proc
        self._owned_pid = proc.pid
        self._mode = mode
        self._token = token
        self._port_file = port_file
        self._log_file = log_file
        self._log_fh = log_fh
        self._executable = str(exe)

        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = ""
                if log_file is not None and log_file.exists():
                    try:
                        out = log_file.read_text(encoding="utf-8", errors="replace")[-1200:]
                    except Exception:
                        pass
                self.cleanup_temp()
                self._owned_pid = None
                raise RuntimeError(
                    f"Blender exited prematurely (code {proc.returncode}). Output: {out.strip()}"
                )
            if port_file.exists():
                try:
                    data = json.loads(port_file.read_text(encoding="utf-8"))
                    self._host = str(data["host"])
                    self._port = int(data["port"])
                    logger.info(
                        "Blender bridge ready on %s:%d (PID %d, mode=%s)",
                        self._host,
                        self._port,
                        self._owned_pid or 0,
                        mode.value,
                    )
                    return self._host, self._port, self._token
                except Exception:
                    pass
            time.sleep(0.1)

        self.emergency_stop()
        raise TimeoutError(f"Timed out waiting for Blender bridge IPC startup ({startup_timeout}s).")

    def wait_for_exit(self, timeout: float = 5.0) -> bool:
        if self._proc is None:
            return True
        try:
            self._proc.wait(timeout=timeout)
            self._owned_pid = None
            self.cleanup_temp()
            return True
        except subprocess.TimeoutExpired:
            return False

    def emergency_stop(self) -> int:
        """Terminate ONLY the Forge3D-owned Blender PID tree. Never touches unrelated processes."""
        pid = self._owned_pid
        if pid is None:
            self.cleanup_temp()
            return 0
        killed = 0
        try:
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.terminate()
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
            logger.warning("Emergency stop terminated Forge3D-owned Blender PID %d", pid)
        except psutil.NoSuchProcess:
            pass
        except Exception as exc:
            logger.error("Error terminating owned Blender PID %d: %s", pid, exc)
        finally:
            self._owned_pid = None
            self._proc = None
            self._mode = None
            self._port = 0
            self.cleanup_temp()
        return killed

    def cleanup_temp(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        if self._port_file and self._port_file.exists():
            try:
                self._port_file.unlink()
            except OSError:
                pass
        self._port_file = None
        if self._log_file and self._log_file.exists():
            try:
                self._log_file.unlink()
            except OSError:
                pass
        self._log_file = None
