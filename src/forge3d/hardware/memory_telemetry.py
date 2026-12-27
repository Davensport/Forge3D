"""Cross-process memory telemetry (VRAM, Windows commit charge, worker/tree RSS).

Uses pure stdlib ctypes on Windows + psutil + nvidia-smi so it runs safely inside
both the desktop `.venv` and isolated AI workers (`.venv-ai`, `.venv-tex`).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class MemoryTelemetrySnapshot:
    """Point-in-time GPU, RAM, and Windows commit-limit measurements."""

    gpu_vram_used_mb: float = 0.0
    gpu_vram_free_mb: float = 0.0
    gpu_vram_total_mb: float = 0.0
    shared_gpu_pressure: str = "ok"
    ram_used_mb: float = 0.0
    ram_free_mb: float = 0.0
    ram_total_mb: float = 0.0
    commit_used_mb: float = 0.0
    commit_limit_mb: float = 0.0
    commit_free_mb: float = 0.0
    process_rss_mb: float = 0.0
    process_vms_mb: float = 0.0
    tree_rss_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def query_windows_commit_mb() -> tuple[float, float, float]:
    """Return (commit_used_mb, commit_limit_mb, commit_free_mb) via GlobalMemoryStatusEx."""
    if os.name != "nt":
        return 0.0, 0.0, 0.0
    try:
        ms = _MemoryStatusEx()
        ms.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return 0.0, 0.0, 0.0
        limit_mb = float(ms.ullTotalPageFile) / (1024.0 * 1024.0)
        free_mb = float(ms.ullAvailPageFile) / (1024.0 * 1024.0)
        used_mb = max(0.0, limit_mb - free_mb)
        return round(used_mb, 1), round(limit_mb, 1), round(free_mb, 1)
    except Exception:
        return 0.0, 0.0, 0.0


def query_gpu_vram_mb() -> tuple[float, float, float]:
    """Return (used_mb, free_mb, total_mb) from nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0.0, 0.0, 0.0
        first = proc.stdout.strip().splitlines()[0]
        used, free, total = [float(x.strip()) for x in first.split(",")[:3]]
        return round(used, 1), round(free, 1), round(total, 1)
    except Exception:
        return 0.0, 0.0, 0.0


def capture_memory_telemetry(pid: int | None = None) -> MemoryTelemetrySnapshot:
    """Capture a complete VRAM + RAM + Windows Commit + Process-Tree RSS snapshot."""
    v_used, v_free, v_total = query_gpu_vram_mb()
    c_used, c_limit, c_free = query_windows_commit_mb()

    ram_used = ram_free = ram_total = 0.0
    proc_rss = proc_vms = tree_rss = 0.0
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total = round(float(vm.total) / (1024.0 * 1024.0), 1)
        ram_free = round(float(vm.available) / (1024.0 * 1024.0), 1)
        ram_used = round(max(0.0, ram_total - ram_free), 1)

        target_pid = int(pid) if pid is not None else os.getpid()
        if psutil.pid_exists(target_pid):
            p = psutil.Process(target_pid)
            mi = p.memory_info()
            proc_rss = round(float(mi.rss) / (1024.0 * 1024.0), 1)
            proc_vms = round(float(mi.vms) / (1024.0 * 1024.0), 1)
            t_rss = float(mi.rss)
            for ch in p.children(recursive=True):
                try:
                    t_rss += float(ch.memory_info().rss)
                except Exception:
                    pass
            tree_rss = round(t_rss / (1024.0 * 1024.0), 1)
    except Exception:
        pass

    # Heuristic shared-GPU pressure warning when either VRAM or Windows commit nears limit
    pressure = "ok"
    if (v_total > 0 and v_free < 1536.0) or (c_limit > 0 and c_free < 3072.0):
        pressure = "critical"
    elif (v_total > 0 and v_free < 3072.0) or (c_limit > 0 and c_free < 6144.0):
        pressure = "elevated"

    return MemoryTelemetrySnapshot(
        gpu_vram_used_mb=v_used,
        gpu_vram_free_mb=v_free,
        gpu_vram_total_mb=v_total,
        shared_gpu_pressure=pressure,
        ram_used_mb=ram_used,
        ram_free_mb=ram_free,
        ram_total_mb=ram_total,
        commit_used_mb=c_used,
        commit_limit_mb=c_limit,
        commit_free_mb=c_free,
        process_rss_mb=proc_rss,
        process_vms_mb=proc_vms,
        tree_rss_mb=tree_rss,
    )


def check_memory_headroom(
    *,
    min_vram_free_mb: float = 0.0,
    min_commit_free_mb: float = 4096.0,
) -> tuple[bool, str, MemoryTelemetrySnapshot]:
    """Validate GPU VRAM and Windows commit headroom before starting heavy GPU/meshing work."""
    snap = capture_memory_telemetry()
    if min_vram_free_mb > 0 and snap.gpu_vram_total_mb > 0 and snap.gpu_vram_free_mb < min_vram_free_mb:
        return (
            False,
            (
                f"Insufficient dedicated VRAM ({snap.gpu_vram_free_mb:.0f} MiB free; "
                f"need >= {min_vram_free_mb:.0f} MiB). Unload peer models or enable Low-VRAM offload."
            ),
            snap,
        )
    if min_commit_free_mb > 0 and snap.commit_limit_mb > 0 and snap.commit_free_mb < min_commit_free_mb:
        return (
            False,
            (
                f"Insufficient Windows committed memory headroom ({snap.commit_free_mb:.0f} MiB free "
                f"of {snap.commit_limit_mb:.0f} MiB limit; need >= {min_commit_free_mb:.0f} MiB). "
                "Close heavy background apps or reduce octree/texture resolution."
            ),
            snap,
        )
    return True, "Memory headroom OK.", snap
