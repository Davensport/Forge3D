"""Always-accessible top Live Interruption & Control bar."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton

from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, TEXT_SECONDARY, WARN_AMBER


class ControlBar(QFrame):
    """Persistent top strip exposing Pause/Resume/Stop/E-Stop, Checkpoints, Mode Switch, and Export."""

    pause_clicked = Signal()
    resume_clicked = Signal()
    stop_clicked = Signal()
    emergency_stop_clicked = Signal()
    save_checkpoint_clicked = Signal()
    restore_checkpoint_clicked = Signal()
    switch_mode_clicked = Signal()
    export_glb_clicked = Signal()
    export_blend_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("controlBar")
        self.setFixedHeight(44)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(6)

        self.project_lbl = QLabel("No Project Open")
        self.project_lbl.setStyleSheet("font-weight: 600; font-size: 9.5pt; padding-right: 6px;")
        layout.addWidget(self.project_lbl)

        self.blender_pill = QLabel("Blender: Disconnected")
        self.blender_pill.setObjectName("statusPill")
        self._set_pill_color(self.blender_pill, TEXT_SECONDARY)
        layout.addWidget(self.blender_pill)

        self.job_pill = QLabel("Idle")
        self.job_pill.setObjectName("statusPill")
        self._set_pill_color(self.job_pill, TEXT_SECONDARY)
        layout.addWidget(self.job_pill)

        layout.addStretch(1)

        self.pause_btn = QPushButton("Pause")
        self.resume_btn = QPushButton("Resume")
        self.stop_btn = QPushButton("Stop")
        self.estop_btn = QPushButton("Emergency Stop")
        self.estop_btn.setObjectName("dangerBtn")

        self.chk_save_btn = QPushButton("Save Checkpoint")
        self.chk_restore_btn = QPushButton("Restore")
        self.mode_btn = QPushButton("Switch Mode")
        self.export_glb_btn = QPushButton("Export GLB")
        self.export_glb_btn.setObjectName("primaryBtn")
        self.export_blend_btn = QPushButton("Export BLEND")

        self.pause_btn.clicked.connect(self.pause_clicked.emit)
        self.resume_btn.clicked.connect(self.resume_clicked.emit)
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        self.estop_btn.clicked.connect(self.emergency_stop_clicked.emit)
        self.chk_save_btn.clicked.connect(self.save_checkpoint_clicked.emit)
        self.chk_restore_btn.clicked.connect(self.restore_checkpoint_clicked.emit)
        self.mode_btn.clicked.connect(self.switch_mode_clicked.emit)
        self.export_glb_btn.clicked.connect(self.export_glb_clicked.emit)
        self.export_blend_btn.clicked.connect(self.export_blend_clicked.emit)

        for btn in (
            self.pause_btn,
            self.resume_btn,
            self.stop_btn,
            self.estop_btn,
            self.chk_save_btn,
            self.chk_restore_btn,
            self.mode_btn,
            self.export_blend_btn,
            self.export_glb_btn,
        ):
            layout.addWidget(btn)

        self.set_job_state("idle")
        self.set_blender_status(False, None, None)

    @staticmethod
    def _set_pill_color(label: QLabel, color: str) -> None:
        label.setStyleSheet(
            f"background-color: #23272D; border: 1px solid {color}; border-radius: 10px; "
            f"padding: 2px 10px; font-size: 8pt; font-weight: 600; color: {color};"
        )

    def set_project_name(self, name: str | None) -> None:
        self.project_lbl.setText(name if name else "No Project Open")

    def set_blender_status(self, connected: bool, mode: str | None, pid: int | None) -> None:
        if connected:
            m = (mode or "connected").title()
            self.blender_pill.setText(f"Blender: {m} (PID {pid or '?'})")
            self._set_pill_color(self.blender_pill, ACCENT_EMERALD if m == "Live" else ACCENT_TEAL)
            self.mode_btn.setText("Switch to Background" if m == "Live" else "Switch to Live")
            self.mode_btn.setEnabled(True)
            self.chk_save_btn.setEnabled(True)
            self.chk_restore_btn.setEnabled(True)
            self.export_glb_btn.setEnabled(True)
            self.export_blend_btn.setEnabled(True)
            self.estop_btn.setEnabled(True)
        else:
            self.blender_pill.setText("Blender: Disconnected")
            self._set_pill_color(self.blender_pill, TEXT_SECONDARY)
            self.mode_btn.setText("Switch Mode")
            self.mode_btn.setEnabled(False)
            self.chk_save_btn.setEnabled(False)
            self.chk_restore_btn.setEnabled(False)
            self.export_glb_btn.setEnabled(False)
            self.export_blend_btn.setEnabled(False)
            self.estop_btn.setEnabled(False)

    def set_job_state(self, state: str) -> None:
        s = state.lower()
        mapping = {
            "idle": ("Idle", TEXT_SECONDARY),
            "running": ("Running", ACCENT_TEAL),
            "paused": ("Paused", WARN_AMBER),
            "cancelling": ("Stopping…", WARN_AMBER),
            "completed": ("Completed", ACCENT_EMERALD),
            "cancelled": ("Cancelled", WARN_AMBER),
            "failed": ("Failed", ERR_CRIMSON),
        }
        text, color = mapping.get(s, (s.title(), TEXT_SECONDARY))
        self.job_pill.setText(text)
        self._set_pill_color(self.job_pill, color)

        self.pause_btn.setEnabled(s == "running")
        self.resume_btn.setEnabled(s == "paused")
        self.stop_btn.setEnabled(s in ("running", "paused"))
