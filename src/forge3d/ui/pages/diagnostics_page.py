"""Diagnostics page displaying detected environment, Blender self-test, and recent warnings/errors."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.logging_setup import get_ui_log_handler
from forge3d.hardware.detector import detect_environment


class DiagnosticsPage(QWidget):
    blender_selftest_requested = Signal()

    def __init__(self, watchdog=None, parent=None) -> None:
        super().__init__(parent)
        self._watchdog = watchdog
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Diagnostics & Environment Report")
        title.setObjectName("pageTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)

        refresh_b = QPushButton("Re-run Detection")
        copy_b = QPushButton("Copy Report")
        selftest_b = QPushButton("Blender Bridge Self-Test")
        selftest_b.setObjectName("primaryBtn")
        refresh_b.clicked.connect(self.refresh)
        copy_b.clicked.connect(self._copy)
        selftest_b.clicked.connect(self.blender_selftest_requested.emit)
        hdr.addWidget(refresh_b)
        hdr.addWidget(copy_b)
        hdr.addWidget(selftest_b)
        root.addLayout(hdr)

        self.report_edit = QPlainTextEdit()
        self.report_edit.setReadOnly(True)
        self.report_edit.setFont(QFont("Consolas", 9))
        root.addWidget(self.report_edit, 2)

        lbl = QLabel("RECENT WARNINGS & ERRORS")
        lbl.setObjectName("sectionTitle")
        root.addWidget(lbl)

        self.errors_edit = QPlainTextEdit()
        self.errors_edit.setReadOnly(True)
        self.errors_edit.setFont(QFont("Consolas", 8.5))
        self.errors_edit.setMaximumHeight(160)
        root.addWidget(self.errors_edit, 1)

        self.refresh()

    def refresh(self) -> None:
        try:
            report = detect_environment()
            self.report_edit.setPlainText(report.to_pretty_text())
        except Exception as exc:
            self.report_edit.setPlainText(f"Environment detection failed: {exc}")

        if self._watchdog is not None:
            snap = self._watchdog.snapshot()
            wd_txt = (
                "\nGUI RESPONSIVENESS WATCHDOG\n"
                "---------------------------\n"
                f"Max Event-Loop Stall : {snap['max_stall_ms']:.1f} ms\n"
                f"Last Stall           : {snap['last_stall_ms']:.1f} ms\n"
                f"Stalls > 250 ms      : {snap['stalls_over_250ms']}\n"
                f"Freeze Dumps Logged  : {snap['freeze_dump_count']}\n"
                f"Freeze Dump Log      : {snap['freeze_log_path']}\n"
            )
            self.report_edit.appendPlainText(wd_txt)

        errs = get_ui_log_handler().recent_errors(limit=50)
        if errs:
            self.errors_edit.setPlainText("\n".join(f"[{ts}] [{lvl}] {msg}" for ts, lvl, msg in errs))
        else:
            self.errors_edit.setPlainText("No warnings or errors recorded in this session.")

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.report_edit.toPlainText())
