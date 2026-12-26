"""Blender Connection & Tool Registry Inspector page."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forge3d.blender.detector import detect_blender_installations
from forge3d.config.settings import AppSettings
from forge3d.tools.registry import ToolRegistry
from forge3d.ui.theme import ACCENT_EMERALD, TEXT_MUTED


class BlenderPage(QWidget):
    launch_live_requested = Signal(str)
    launch_bg_requested = Signal(str)
    disconnect_requested = Signal()
    ping_requested = Signal()
    blender_path_changed = Signal(str)

    def __init__(self, settings: AppSettings, registry: ToolRegistry, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.registry = registry

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel("Blender Connection & Tool Registry")
        title.setObjectName("pageTitle")
        root.addWidget(title)

        # Installation Detection Group
        det_grp = QGroupBox("Detected Blender Installations")
        dv = QVBoxLayout(det_grp)
        self.installs_list = QListWidget()
        self.installs_list.setMaximumHeight(90)
        self.installs_list.itemClicked.connect(self._on_install_picked)
        dv.addWidget(self.installs_list)

        path_row = QHBoxLayout()
        self.exe_edit = QLineEdit(settings.blender_executable)
        self.exe_edit.setPlaceholderText("Path to blender.exe")
        browse_b = QPushButton("Browse…")
        rescan_b = QPushButton("Rescan")
        browse_b.clicked.connect(self._browse_exe)
        rescan_b.clicked.connect(self.rescan)
        path_row.addWidget(self.exe_edit, 1)
        path_row.addWidget(browse_b)
        path_row.addWidget(rescan_b)
        dv.addLayout(path_row)

        ctrl_row = QHBoxLayout()
        self.live_btn = QPushButton("Launch Live GUI")
        self.bg_btn = QPushButton("Launch Background")
        self.bg_btn.setObjectName("primaryBtn")
        self.ping_btn = QPushButton("Ping Bridge")
        self.disc_btn = QPushButton("Disconnect")
        self.live_btn.clicked.connect(lambda: self.launch_live_requested.emit(self.selected_executable()))
        self.bg_btn.clicked.connect(lambda: self.launch_bg_requested.emit(self.selected_executable()))
        self.ping_btn.clicked.connect(self.ping_requested.emit)
        self.disc_btn.clicked.connect(self.disconnect_requested.emit)
        for b in (self.live_btn, self.bg_btn, self.ping_btn, self.disc_btn):
            ctrl_row.addWidget(b)
        ctrl_row.addStretch(1)
        dv.addLayout(ctrl_row)

        self.status_lbl = QLabel("Status: Disconnected")
        self.status_lbl.setObjectName("secondary")
        dv.addWidget(self.status_lbl)
        root.addWidget(det_grp)

        # Tool Registry Table
        reg_hdr = QHBoxLayout()
        lbl_t = QLabel("ALLOWLISTED BLENDER TOOL REGISTRY")
        lbl_t.setObjectName("sectionTitle")
        reg_hdr.addWidget(lbl_t)
        reg_hdr.addStretch(1)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter tools…")
        self.search_edit.setFixedWidth(220)
        self.search_edit.textChanged.connect(self._populate_tools)
        reg_hdr.addWidget(self.search_edit)
        root.addLayout(reg_hdr)

        self.tools_table = QTableWidget(0, 5)
        self.tools_table.setHorizontalHeaderLabels(["Tool Name", "Category", "Phase / Status", "GUI Req", "Description"])
        self.tools_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tools_table.verticalHeader().setVisible(False)
        self.tools_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tools_table.setAlternatingRowColors(True)
        root.addWidget(self.tools_table, 1)

        self.rescan()
        self._populate_tools()

    def selected_executable(self) -> str:
        return self.exe_edit.text().strip()

    def rescan(self) -> None:
        self.installs_list.clear()
        installs = detect_blender_installations(self.settings.blender_executable)
        for inst in installs:
            item = QListWidgetItem(f"{inst.version} ({inst.source}) — {inst.executable}")
            item.setData(256, inst.executable)
            self.installs_list.addItem(item)
        if not self.exe_edit.text().strip() and installs:
            self.exe_edit.setText(installs[0].executable)
            self.blender_path_changed.emit(installs[0].executable)

    def _on_install_picked(self, item: QListWidgetItem) -> None:
        exe = str(item.data(256) or "")
        if exe:
            self.exe_edit.setText(exe)
            self.blender_path_changed.emit(exe)

    def _browse_exe(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Blender Executable", "", "Executable (blender.exe);;All Files (*)"
        )
        if path:
            self.exe_edit.setText(path)
            self.blender_path_changed.emit(path)

    def set_status(self, text: str) -> None:
        self.status_lbl.setText(f"Status: {text}")

    def _populate_tools(self) -> None:
        q = self.search_edit.text().strip().lower()
        tools = [
            t
            for t in self.registry.list_tools()
            if not q or q in t.name.lower() or q in t.description.lower() or q in t.category.value.lower()
        ]
        self.tools_table.setRowCount(len(tools))
        for r, t in enumerate(tools):
            self.tools_table.setItem(r, 0, QTableWidgetItem(t.name))
            self.tools_table.setItem(r, 1, QTableWidgetItem(t.category.value))
            st = QTableWidgetItem("Active (Phase 1)" if t.implemented_in_phase1 else f"Planned ({t.phase_target})")
            st.setForeground(QColor(ACCENT_EMERALD if t.implemented_in_phase1 else TEXT_MUTED))
            self.tools_table.setItem(r, 2, st)
            self.tools_table.setItem(r, 3, QTableWidgetItem("Yes" if t.requires_gui else "No"))
            self.tools_table.setItem(r, 4, QTableWidgetItem(t.description))
