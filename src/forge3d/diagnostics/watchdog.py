"""Stage diagnostic timing logger and Qt event-loop freeze watchdog with stack dumps."""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from PySide6.QtCore import QObject, QTimer

from forge3d.config.settings import get_app_data_dir

logger = logging.getLogger(__name__)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StageDiagnosticTimer:
    """Records start time, completion time, duration, and thread identity for a pipeline stage."""

    def __init__(self, target_logger: logging.Logger, stage_name: str, detail: str = "") -> None:
        self._logger = target_logger
        self.stage_name = stage_name
        self.detail = detail
        self._t0 = 0.0
        self._start_iso = ""
        self.duration_ms = 0.0

    def __enter__(self) -> "StageDiagnosticTimer":
        th = threading.current_thread()
        self._start_iso = _iso_now()
        self._t0 = time.perf_counter()
        suffix = f" | {self.detail}" if self.detail else ""
        self._logger.info(
            "[STAGE_START] stage=%s start=%s thread=%s:%s%s",
            self.stage_name,
            self._start_iso,
            th.name,
            th.ident,
            suffix,
            extra={
                "stage_event": {
                    "event": "start",
                    "stage": self.stage_name,
                    "start": self._start_iso,
                    "detail": self.detail,
                }
            },
        )
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, _exc_tb: Any) -> None:
        self.duration_ms = (time.perf_counter() - self._t0) * 1000.0
        end_iso = _iso_now()
        th = threading.current_thread()
        status = "error" if exc_type is not None else "ok"
        err_note = f" error={exc_type.__name__}: {exc_val}" if exc_type is not None else ""
        self._logger.info(
            "[STAGE_END] stage=%s status=%s start=%s end=%s duration_ms=%.1f thread=%s:%s%s",
            self.stage_name,
            status,
            self._start_iso,
            end_iso,
            self.duration_ms,
            th.name,
            th.ident,
            err_note,
            extra={
                "stage_event": {
                    "event": "end",
                    "stage": self.stage_name,
                    "status": status,
                    "start": self._start_iso,
                    "end": end_iso,
                    "duration_ms": round(self.duration_ms, 2),
                    "detail": self.detail,
                }
            },
        )


@contextmanager
def log_stage(target_logger: logging.Logger, stage_name: str, detail: str = "") -> Iterator[StageDiagnosticTimer]:
    """Context manager logging millisecond-accurate stage boundaries and thread identity."""
    timer = StageDiagnosticTimer(target_logger, stage_name, detail)
    with timer:
        yield timer


def format_all_thread_stacks(reason: str) -> str:
    """Capture stack traces for every live Python thread with MainThread ordered first."""
    frames = sys._current_frames()
    names_by_id = {t.ident: t.name for t in threading.enumerate() if t.ident is not None}
    lines = [
        "=" * 78,
        f"GUI FREEZE WATCHDOG DUMP  |  {_iso_now()}",
        f"Reason: {reason}",
        "=" * 78,
    ]
    ordered = sorted(
        frames.items(),
        key=lambda kv: (0 if names_by_id.get(kv[0]) == "MainThread" else 1, names_by_id.get(kv[0], str(kv[0]))),
    )
    for tid, frame in ordered:
        tname = names_by_id.get(tid, f"Thread-{tid}")
        lines.append(f"\n--- Thread: {tname} (id={tid}) ---")
        lines.extend(traceback.format_stack(frame))
    lines.append("")
    return "\n".join(lines)


class GuiResponsivenessWatchdog(QObject):
    """Monitors Qt main-thread event-loop latency and dumps all thread stacks on prolonged stalls."""

    def __init__(
        self,
        interval_ms: int = 100,
        freeze_threshold_s: float = 2.0,
        log_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.interval_ms = max(25, int(interval_ms))
        self.freeze_threshold_s = max(0.15, float(freeze_threshold_s))
        self.log_path = log_path or (get_app_data_dir() / "logs" / "gui_freeze_dumps.log")

        self._lock = threading.Lock()
        self._active = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._has_first_tick = False
        self._last_tick_mono = 0.0
        self._dumped_for_tick = False
        self._episode_start_mono = 0.0

        self.max_stall_ms: float = 0.0
        self.last_stall_ms: float = 0.0
        self.stalls_over_250ms: int = 0
        self.freeze_dump_count: int = 0
        self.recent_stalls: deque[tuple[str, float]] = deque(maxlen=50)

        self._timer = QTimer(self)
        self._timer.setInterval(self.interval_ms)
        self._timer.timeout.connect(self._on_heartbeat)

    def start(self) -> None:
        with self._lock:
            if self._active:
                return
            self._active = True
            self._has_first_tick = False
            self._dumped_for_tick = False
            self._last_tick_mono = time.monotonic()
            self._stop_event.clear()
        self._timer.start()
        self._thread = threading.Thread(target=self._monitor_loop, name="GuiWatchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._timer.stop()
        with self._lock:
            self._active = False
            self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def reset_metrics(self) -> None:
        with self._lock:
            self.max_stall_ms = 0.0
            self.last_stall_ms = 0.0
            self.stalls_over_250ms = 0
            self.freeze_dump_count = 0
            self.recent_stalls.clear()
            self._dumped_for_tick = False
            self._last_tick_mono = time.monotonic()
            self._has_first_tick = True

    def _on_heartbeat(self) -> None:
        now = time.monotonic()
        recovered_ms: float | None = None
        with self._lock:
            if not self._active:
                return
            if self._has_first_tick:
                dt_ms = (now - self._last_tick_mono) * 1000.0
                stall_ms = max(0.0, dt_ms - self.interval_ms)
                self.last_stall_ms = stall_ms
                if stall_ms > self.max_stall_ms:
                    self.max_stall_ms = stall_ms
                if stall_ms >= 250.0:
                    self.stalls_over_250ms += 1
                    self.recent_stalls.append((_iso_now(), round(stall_ms, 1)))
                if self._dumped_for_tick:
                    recovered_ms = (now - self._episode_start_mono) * 1000.0
                    self._dumped_for_tick = False
            else:
                self._has_first_tick = True
            self._last_tick_mono = now

        if recovered_ms is not None:
            logger.warning("[GUI_WATCHDOG] Event loop recovered after %.1f ms stall.", recovered_ms)

    def _monitor_loop(self) -> None:
        poll_s = min(0.2, max(0.05, self.freeze_threshold_s * 0.25))
        while not self._stop_event.wait(timeout=poll_s):
            should_dump = False
            stalled_s = 0.0
            with self._lock:
                if not self._active:
                    break
                stalled_s = time.monotonic() - self._last_tick_mono
                if stalled_s >= self.freeze_threshold_s and not self._dumped_for_tick:
                    self._dumped_for_tick = True
                    self._episode_start_mono = self._last_tick_mono
                    self.freeze_dump_count += 1
                    should_dump = True
                    if stalled_s * 1000.0 > self.max_stall_ms:
                        self.max_stall_ms = stalled_s * 1000.0

            if should_dump:
                dump_text = format_all_thread_stacks(
                    f"Qt event loop unresponsive for {stalled_s:.2f}s (threshold={self.freeze_threshold_s:.2f}s)"
                )
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(dump_text + "\n")
                except Exception:
                    pass
                logger.error(
                    "[GUI_WATCHDOG] Qt event loop unresponsive for %.2fs! Stack traces written to %s",
                    stalled_s,
                    self.log_path,
                )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_stall_ms": round(self.max_stall_ms, 1),
                "last_stall_ms": round(self.last_stall_ms, 1),
                "stalls_over_250ms": self.stalls_over_250ms,
                "freeze_dump_count": self.freeze_dump_count,
                "freeze_log_path": str(self.log_path),
                "recent_stalls": list(self.recent_stalls),
            }
