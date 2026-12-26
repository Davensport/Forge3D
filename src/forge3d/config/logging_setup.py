"""Structured logging setup with rotating file, JSONL diagnostics, and Qt signal sink."""

from __future__ import annotations

import json
import logging
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable

from forge3d.config.settings import get_app_data_dir


class JsonlFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects for diagnostics."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "thread_name": record.threadName,
            "thread_id": record.thread,
            "logger": record.name,
            "message": record.getMessage(),
        }
        stage_event = getattr(record, "stage_event", None)
        if isinstance(stage_event, dict):
            payload["stage_event"] = stage_event
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class CallbackLogHandler(logging.Handler):
    """Thread-safe ring-buffered handler forwarding formatted entries to UI subscribers."""

    def __init__(self, maxlen: int = 1000) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._buffer: deque[tuple[str, str, str]] = deque(maxlen=maxlen)
        self._listeners: list[Callable[[str, str, str], None]] = []

    def subscribe(self, fn: Callable[[str, str, str], None]) -> None:
        with self._lock:
            self._listeners.append(fn)

    def unsubscribe(self, fn: Callable[[str, str, str], None]) -> None:
        with self._lock:
            self._listeners = [cb for cb in self._listeners if cb is not fn]

    def recent_entries(self) -> list[tuple[str, str, str]]:
        with self._lock:
            return list(self._buffer)

    def recent_errors(self, limit: int = 50) -> list[tuple[str, str, str]]:
        with self._lock:
            errs = [e for e in self._buffer if e[1] in ("ERROR", "CRITICAL", "WARNING")]
            return errs[-limit:]

    def emit(self, record: logging.LogRecord) -> None:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.%f")[:-3]
        level = record.levelname
        msg = self.format(record)
        with self._lock:
            self._buffer.append((ts, level, msg))
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(ts, level, msg)
            except Exception:
                pass


_CALLBACK_HANDLER: CallbackLogHandler | None = None
_CONFIGURED = False


def get_ui_log_handler() -> CallbackLogHandler:
    global _CALLBACK_HANDLER
    if _CALLBACK_HANDLER is None:
        _CALLBACK_HANDLER = CallbackLogHandler()
        _CALLBACK_HANDLER.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    return _CALLBACK_HANDLER


def configure_logging(log_dir: Path | None = None, level: int = logging.INFO) -> Path:
    """Configure application-wide readable + JSONL rotating logs."""
    global _CONFIGURED
    root = logging.getLogger()
    root.setLevel(level)

    target_dir = log_dir or (get_app_data_dir() / "logs")
    target_dir.mkdir(parents=True, exist_ok=True)
    text_log = target_dir / "forge3d.log"
    jsonl_log = target_dir / "forge3d.jsonl"

    if not _CONFIGURED:
        text_fmt = logging.Formatter(
            "%(asctime)s.%(msecs)03d [%(levelname)s] [%(threadName)s:%(thread)d] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        fh = RotatingFileHandler(text_log, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        fh.setFormatter(text_fmt)
        fh.setLevel(level)
        root.addHandler(fh)

        jh = RotatingFileHandler(jsonl_log, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        jh.setFormatter(JsonlFormatter())
        jh.setLevel(level)
        root.addHandler(jh)

        if sys.stderr is not None:
            ch = logging.StreamHandler(sys.stderr)
            ch.setFormatter(text_fmt)
            ch.setLevel(logging.WARNING)
            root.addHandler(ch)

        ui_handler = get_ui_log_handler()
        ui_handler.setLevel(level)
        root.addHandler(ui_handler)

        _CONFIGURED = True

    return text_log
