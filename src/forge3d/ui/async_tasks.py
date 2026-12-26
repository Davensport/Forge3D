"""Reusable QThread runner keeping blocking IPC and CPU work off the Qt GUI main thread."""

from __future__ import annotations

import logging
import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from forge3d.diagnostics.watchdog import log_stage

logger = logging.getLogger(__name__)


class BackgroundTaskWorker(QThread):
    """Runs an arbitrary callable on a named worker thread with timestamped stage logging."""

    task_succeeded = Signal(object)
    task_failed = Signal(str, str)  # error_message, traceback_text

    def __init__(self, task_name: str, fn: Callable[[], Any], parent=None) -> None:
        super().__init__(parent)
        self.task_name = task_name
        self._fn = fn
        self.setObjectName(f"Task-{task_name}")

    def run(self) -> None:
        threading.current_thread().name = f"Task-{self.task_name}"
        try:
            with log_stage(logger, f"task:{self.task_name}"):
                result = self._fn()
            self.task_succeeded.emit(result)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("Background task '%s' failed: %s\n%s", self.task_name, exc, tb)
            self.task_failed.emit(str(exc), tb)
