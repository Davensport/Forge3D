"""Cross-process memory telemetry (VRAM, Windows commit charge, worker/tree RSS).

Uses pure stdlib ctypes on Windows + psutil + nvidia-smi so it runs safely inside
both the desktop `.venv` and isolated AI workers (`.venv-ai`, `.venv-tex`).
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import threading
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


# --- Backward-compatible R3-A / R3-B system & PDH peak-tracking helpers ---


class _PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    ]


def _get_windows_commit_stats() -> dict[str, float]:
    out = {
        "commit_used_mb": 0.0,
        "commit_limit_mb": 0.0,
        "commit_peak_mb": 0.0,
        "phys_used_mb": 0.0,
        "phys_avail_mb": 0.0,
        "phys_total_mb": 0.0,
    }
    try:
        pi = _PERFORMANCE_INFORMATION()
        pi.cb = ctypes.sizeof(pi)
        ok = ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)  # type: ignore[attr-defined]
        if not ok:
            return out
        ps_mb = float(pi.PageSize) / (1024.0 * 1024.0)
        tot = float(pi.PhysicalTotal) * ps_mb
        avail = float(pi.PhysicalAvailable) * ps_mb
        out["commit_used_mb"] = round(float(pi.CommitTotal) * ps_mb, 1)
        out["commit_limit_mb"] = round(float(pi.CommitLimit) * ps_mb, 1)
        out["commit_peak_mb"] = round(float(pi.CommitPeak) * ps_mb, 1)
        out["phys_total_mb"] = round(tot, 1)
        out["phys_avail_mb"] = round(avail, 1)
        out["phys_used_mb"] = round(max(0.0, tot - avail), 1)
    except Exception:
        try:
            import psutil

            vm = psutil.virtual_memory()
            out["phys_total_mb"] = round(vm.total / (1024.0 * 1024.0), 1)
            out["phys_avail_mb"] = round(vm.available / (1024.0 * 1024.0), 1)
            out["phys_used_mb"] = round(vm.used / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    return out


def _get_windows_pdh_gpu_memory_mb() -> dict[str, float]:
    """Query Windows GPU Adapter Memory Dedicated & Shared Usage (max adapter, in MiB)."""
    res = {"pdh_dedicated_mb": 0.0, "pdh_shared_mb": 0.0}
    if os.name != "nt":
        return res
    try:
        cmd = (
            "Get-Counter -Counter '\\GPU Adapter Memory(*)\\Dedicated Usage',"
            "'\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue "
            "| Select-Object -ExpandProperty CounterSamples "
            "| ForEach-Object { $_.Path + '=' + [math]::Round($_.CookedValue/1048576, 1) }"
        )
        p = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=3.5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if p.returncode != 0 or not p.stdout.strip():
            return res
        max_ded = 0.0
        max_sh = 0.0
        for line in p.stdout.splitlines():
            m = re.search(r"=(.+)$", line.strip())
            if not m:
                continue
            try:
                val = float(m.group(1).strip())
            except ValueError:
                continue
            low = line.lower()
            if "dedicated usage" in low and val > max_ded:
                max_ded = val
            elif "shared usage" in low and val > max_sh:
                max_sh = val
        res["pdh_dedicated_mb"] = round(max_ded, 1)
        res["pdh_shared_mb"] = round(max_sh, 1)
    except Exception:
        pass
    return res


def _get_process_rss_mb(pid: int | None = None) -> float:
    try:
        import psutil

        proc = psutil.Process(pid or os.getpid())
        return round(proc.memory_info().rss / (1024.0 * 1024.0), 1)
    except Exception:
        return 0.0


def capture_system_memory_snapshot(
    *,
    target_pid: int | None = None,
    include_pdh: bool = True,
) -> dict[str, float]:
    """Capture point-in-time GPU dedicated/shared, Windows commit charge, physical RAM, and RSS."""
    snap: dict[str, float] = {}
    snap.update(_get_windows_commit_stats())
    v_used, _v_free, _v_total = query_gpu_vram_mb()
    snap["gpu_dedicated_used_mb"] = v_used
    if include_pdh:
        snap.update(_get_windows_pdh_gpu_memory_mb())
    else:
        snap["pdh_dedicated_mb"] = 0.0
        snap["pdh_shared_mb"] = 0.0
    snap["process_rss_mb"] = _get_process_rss_mb(target_pid)
    return snap


class MemoryPeakTracker:
    """Background daemon sampler tracking peak GPU dedicated/shared, Windows commit, RAM & RSS."""

    def __init__(
        self,
        *,
        target_pid: int | None = None,
        poll_interval_s: float = 0.4,
        pdh_every_n: int = 3,
    ) -> None:
        self.target_pid = target_pid
        self.poll_interval_s = max(0.2, float(poll_interval_s))
        self.pdh_every_n = max(1, int(pdh_every_n))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.sample_count = 0
        self.baseline: dict[str, float] = {}
        self.peaks: dict[str, float] = {
            "peak_gpu_dedicated_used_mb": 0.0,
            "peak_pdh_dedicated_mb": 0.0,
            "peak_pdh_shared_mb": 0.0,
            "peak_commit_used_mb": 0.0,
            "commit_limit_mb": 0.0,
            "peak_phys_used_mb": 0.0,
            "phys_total_mb": 0.0,
            "peak_process_rss_mb": 0.0,
        }

    def _update_peaks(self, snap: dict[str, float]) -> None:
        with self._lock:
            self.sample_count += 1
            for pk, sk in (
                ("peak_gpu_dedicated_used_mb", "gpu_dedicated_used_mb"),
                ("peak_pdh_dedicated_mb", "pdh_dedicated_mb"),
                ("peak_pdh_shared_mb", "pdh_shared_mb"),
                ("peak_commit_used_mb", "commit_used_mb"),
                ("peak_phys_used_mb", "phys_used_mb"),
                ("peak_process_rss_mb", "process_rss_mb"),
            ):
                val = float(snap.get(sk, 0.0) or 0.0)
                if val > self.peaks[pk]:
                    self.peaks[pk] = round(val, 1)
            if snap.get("commit_limit_mb", 0.0) > 0:
                self.peaks["commit_limit_mb"] = round(float(snap["commit_limit_mb"]), 1)
            if snap.get("phys_total_mb", 0.0) > 0:
                self.peaks["phys_total_mb"] = round(float(snap["phys_total_mb"]), 1)

    def _loop(self) -> None:
        tick = 0
        while not self._stop.is_set():
            include_pdh = (tick % self.pdh_every_n) == 0
            snap = capture_system_memory_snapshot(target_pid=self.target_pid, include_pdh=include_pdh)
            self._update_peaks(snap)
            tick += 1
            self._stop.wait(self.poll_interval_s)

    def start(self) -> dict[str, float]:
        self.baseline = capture_system_memory_snapshot(target_pid=self.target_pid, include_pdh=True)
        self._update_peaks(self.baseline)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="Forge3D-MemTracker", daemon=True)
        self._thread.start()
        return dict(self.baseline)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None
        end = capture_system_memory_snapshot(target_pid=self.target_pid, include_pdh=True)
        self._update_peaks(end)
        with self._lock:
            return {
                "samples": self.sample_count,
                "baseline": dict(self.baseline),
                "peaks": dict(self.peaks),
                "end": end,
            }
