"""Non-blocking QThread polling CPU, RAM, GPU utilization, and VRAM."""

from __future__ import annotations

import psutil
from PySide6.QtCore import QThread, Signal

from forge3d.core.models import HardwareSnapshot
from forge3d.hardware.detector import query_nvidia_gpu


def collect_hardware_snapshot() -> HardwareSnapshot:
    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=None)
    gpu = query_nvidia_gpu()
    if gpu:
        return HardwareSnapshot(
            cpu_percent=cpu_pct,
            ram_used_gb=round((vm.total - vm.available) / (1024**3), 2),
            ram_total_gb=round(vm.total / (1024**3), 2),
            ram_percent=vm.percent,
            gpu_available=True,
            gpu_name=str(gpu.get("name", "")),
            gpu_util_percent=float(gpu.get("utilization_percent", 0.0)),
            gpu_temp_c=gpu.get("temperature_c"),
            vram_used_mb=float(gpu.get("memory_used_mb", 0.0)),
            vram_free_mb=float(gpu.get("memory_free_mb", 0.0)),
            vram_total_mb=float(gpu.get("memory_total_mb", 0.0)),
        )
    return HardwareSnapshot(
        cpu_percent=cpu_pct,
        ram_used_gb=round((vm.total - vm.available) / (1024**3), 2),
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_percent=vm.percent,
        gpu_available=False,
    )


class HardwareMonitor(QThread):
    """Background telemetry poller emitting HardwareSnapshot without blocking the UI."""

    snapshot_ready = Signal(object)

    def __init__(self, interval_ms: int = 1500, parent=None) -> None:
        super().__init__(parent)
        self._interval_ms = max(500, interval_ms)
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True
        self.requestInterruption()

    def run(self) -> None:
        # Prime psutil cpu_percent counter
        psutil.cpu_percent(interval=None)
        while not self._stop_requested and not self.isInterruptionRequested():
            try:
                snap = collect_hardware_snapshot()
                self.snapshot_ready.emit(snap)
            except Exception:
                pass
            slept = 0
            while slept < self._interval_ms and not self._stop_requested and not self.isInterruptionRequested():
                self.msleep(100)
                slept += 100
