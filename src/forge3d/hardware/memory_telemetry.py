"""Lightweight Windows GPU & system commit memory telemetry for Forge3D workers.

Uses stdlib `ctypes` (`psapi.GetPerformanceInfo`), `nvidia-smi`, optional Windows PDH
`\\GPU Adapter Memory(*)\\Dedicated|Shared Usage` counters, and `psutil` RSS — zero extra
dependencies and safe fallbacks on non-Windows hosts or restricted environments.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import threading
import time
from typing import Any

import psutil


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
        vm = psutil.virtual_memory()
        out["phys_total_mb"] = round(vm.total / (1024.0 * 1024.0), 1)
        out["phys_avail_mb"] = round(vm.available / (1024.0 * 1024.0), 1)
        out["phys_used_mb"] = round(vm.used / (1024.0 * 1024.0), 1)
    return out


def _get_nvidia_smi_used_mb() -> float:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if p.returncode == 0 and p.stdout.strip():
            return round(float(p.stdout.strip().splitlines()[0].strip()), 1)
    except Exception:
        pass
    return 0.0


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
    snap["gpu_dedicated_used_mb"] = _get_nvidia_smi_used_mb()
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
