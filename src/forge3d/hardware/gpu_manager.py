"""Centralized GPU VRAM resource manager coordinating generation, vision, Blender, viewport, and texture slots."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

logger = logging.getLogger(__name__)

GpuSlot = Literal["generation", "vision", "blender_render", "viewport", "texture"]


@dataclass
class ModelResidency:
    slot: GpuSlot
    model_id: str
    backend_id: str = ""
    estimated_vram_mb: float = 0.0
    measured_vram_mb: float = 0.0
    pinned_by_user: bool = False
    loaded_at: float = field(default_factory=time.monotonic)


@dataclass
class VramSnapshot:
    available: bool
    used_mb: float = 0.0
    free_mb: float = 0.0
    total_mb: float = 0.0
    pressure: str = "unknown"  # ok, elevated, critical, unknown


class GpuResourceManager:
    """Coordinates sequential GPU residency across Forge3D workers inside a 16 GB VRAM budget."""

    def __init__(
        self,
        *,
        reserve_mb: float = 2048.0,
        budget_mb: float = 14500.0,
        vram_probe: Callable[[], VramSnapshot] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.reserve_mb = float(reserve_mb)
        self.budget_mb = float(budget_mb)
        self._vram_probe = vram_probe or self._probe_nvidia_smi
        self._residencies: dict[GpuSlot, ModelResidency] = {}
        self._unload_hooks: dict[GpuSlot, Callable[[], Any]] = {}
        self._events: list[str] = []

    @staticmethod
    def _probe_nvidia_smi() -> VramSnapshot:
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
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return VramSnapshot(available=False)
            first = proc.stdout.strip().splitlines()[0]
            used, free, total = [float(x.strip()) for x in first.split(",")[:3]]
            return VramSnapshot(available=True, used_mb=used, free_mb=free, total_mb=total)
        except Exception:
            return VramSnapshot(available=False)

    def register_unload_hook(self, slot: GpuSlot, fn: Callable[[], Any]) -> None:
        with self._lock:
            self._unload_hooks[slot] = fn

    def query_vram(self) -> VramSnapshot:
        snap = self._vram_probe()
        if not snap.available or snap.total_mb <= 0:
            return snap
        if snap.free_mb < self.reserve_mb * 0.75:
            snap.pressure = "critical"
        elif snap.free_mb < self.reserve_mb * 1.5:
            snap.pressure = "elevated"
        else:
            snap.pressure = "ok"
        return snap

    def mark_loaded(
        self,
        slot: GpuSlot,
        model_id: str,
        *,
        backend_id: str = "",
        estimated_vram_mb: float = 0.0,
        measured_vram_mb: float = 0.0,
        pinned_by_user: bool = False,
    ) -> None:
        with self._lock:
            self._residencies[slot] = ModelResidency(
                slot=slot,
                model_id=model_id,
                backend_id=backend_id,
                estimated_vram_mb=estimated_vram_mb,
                measured_vram_mb=measured_vram_mb,
                pinned_by_user=pinned_by_user,
            )
            self._log_event(f"Loaded {slot}:{model_id} (est={estimated_vram_mb:.0f} MiB, meas={measured_vram_mb:.0f} MiB)")

    def mark_unloaded(self, slot: GpuSlot) -> None:
        with self._lock:
            old = self._residencies.pop(slot, None)
            if old is not None:
                self._log_event(f"Unloaded {slot}:{old.model_id}")

    def set_pinned(self, slot: GpuSlot, pinned: bool) -> None:
        with self._lock:
            if slot in self._residencies:
                self._residencies[slot].pinned_by_user = bool(pinned)

    def get_residency(self, slot: GpuSlot) -> ModelResidency | None:
        with self._lock:
            return self._residencies.get(slot)

    def list_residencies(self) -> list[ModelResidency]:
        with self._lock:
            return list(self._residencies.values())

    def unload_slot(self, slot: GpuSlot, force: bool = False) -> bool:
        with self._lock:
            res = self._residencies.get(slot)
            if res is not None and res.pinned_by_user and not force:
                logger.info("Skipping auto-unload of %s:%s (pinned by user).", slot, res.model_id)
                return False
            hook = self._unload_hooks.get(slot)
            if hook is not None:
                try:
                    hook()
                except Exception as exc:
                    logger.warning("Unload hook failed for slot '%s': %s", slot, exc)
            self.mark_unloaded(slot)
            return True

    def ensure_capacity_for(
        self,
        target_slot: GpuSlot,
        required_vram_mb: float,
        *,
        prefer_sequential: bool = True,
        allow_unload_peers: bool = True,
    ) -> tuple[bool, str, list[str]]:
        """Ensure sufficient VRAM before loading a heavy model; defaults to sequential unloading when uncertain.

        Returns:
            (ok, message, unloaded_slots)
        """
        with self._lock:
            unloaded: list[str] = []
            snap = self.query_vram()
            need_total = float(required_vram_mb) + self.reserve_mb

            # Default policy: when switching between generation & vision (or texture),
            # unload peer heavy model first if memory is uncertain or insufficient.
            peer_slots: list[GpuSlot] = [
                s for s in ("generation", "vision", "texture") if s != target_slot and s in self._residencies
            ]

            should_unload_peers = allow_unload_peers and (
                (not snap.available and prefer_sequential)
                or (snap.available and snap.free_mb < need_total)
                or (prefer_sequential and bool(peer_slots) and (snap.available and snap.free_mb < need_total + 1500.0))
            )

            if should_unload_peers:
                for peer in peer_slots:
                    if self.unload_slot(peer, force=False):
                        unloaded.append(peer)
                # Re-query live VRAM after releasing peer model
                snap = self.query_vram()

            if snap.available and snap.free_mb < float(required_vram_mb) + min(512.0, self.reserve_mb * 0.5):
                msg = (
                    f"Insufficient VRAM for {target_slot} ({snap.free_mb:.0f} MiB free, "
                    f"need ~{required_vram_mb:.0f} MiB + {self.reserve_mb:.0f} MiB reserve)."
                )
                self._log_event(f"PRESSURE: {msg}")
                return False, msg, unloaded

            if unloaded:
                msg = f"Automatically unloaded {', '.join(unloaded)} to free VRAM for {target_slot}."
            elif not snap.available:
                msg = f"VRAM telemetry unavailable; proceeding sequentially for {target_slot}."
            else:
                msg = f"VRAM check OK ({snap.free_mb:.0f} MiB free for ~{required_vram_mb:.0f} MiB {target_slot})."
            return True, msg, unloaded

    def handle_oom(self, slot: GpuSlot) -> str:
        """Graceful OOM recovery: unload failing slot & clear residency without silent model switching."""
        with self._lock:
            self.unload_slot(slot, force=True)
            msg = (
                f"CUDA Out of Memory on '{slot}' worker. Released model residency to recover GPU memory. "
                "Try closing other GPU applications or selecting a smaller quantized model."
            )
            self._log_event(f"OOM_RECOVERY: {slot}")
            return msg

    def recent_events(self, limit: int = 20) -> list[str]:
        with self._lock:
            return list(self._events[-limit:])

    def _log_event(self, text: str) -> None:
        self._events.append(text)
        if len(self._events) > 200:
            self._events = self._events[-200:]
        logger.info("[GpuManager] %s", text)
