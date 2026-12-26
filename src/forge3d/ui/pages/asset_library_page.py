"""Asset Library page: browse project assets and read-only default export folder (e.g. H:\\Blender Assets)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.settings import AppSettings
from forge3d.project.manager import ProjectManager

ASSET_EXTS = {".glb", ".gltf", ".obj", ".stl", ".fbx", ".blend"}


class AssetLibraryPage(QWidget):
    load_in_viewport_requested = Signal(str)
    import_copy_requested = Signal(str)

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._project: ProjectManager | None = None
        self._paths: list[Path] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Asset Library")
        title.setObjectName("pageTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)
        refresh_b = QPushButton("Refresh")
        refresh_b.clicked.connect(self.refresh)
        hdr.addWidget(refresh_b)
        root.addLayout(hdr)

        note = QLabel(
            "External library folders (such as H:\\Blender Assets) are read-only here. "
            "Forge3D never overwrites existing user assets."
        )
        note.setObjectName("muted")
        root.addWidget(note)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["File", "Source", "Size", "Path"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, 1)

        btns = QHBoxLayout()
        view_b = QPushButton("Preview in Viewport")
        view_b.setObjectName("primaryBtn")
        copy_b = QPushButton("Import Copy into Project")
        view_b.clicked.connect(self._on_preview)
        copy_b.clicked.connect(self._on_import_copy)
        btns.addWidget(view_b)
        btns.addWidget(copy_b)
        btns.addStretch(1)
        root.addLayout(btns)

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        self.refresh()

    def refresh(self) -> None:
        entries: list[tuple[Path, str]] = []
        if self._project is not None:
            for p in self._project.list_asset_files():
                entries.append((p, "Current Project"))
        exp_dir = Path(self.settings.default_export_dir)
        if exp_dir.exists():
            for p in sorted(exp_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in ASSET_EXTS:
                    entries.append((p, str(exp_dir)))

        self._paths = [p for p, _ in entries]
        self.table.setRowCount(len(entries))
        for r, (p, src) in enumerate(entries):
            sz_kb = p.stat().st_size / 1024.0 if p.exists() else 0.0
            sz_str = f"{sz_kb / 1024.0:.2f} MB" if sz_kb >= 1024 else f"{sz_kb:.1f} KB"
            self.table.setItem(r, 0, QTableWidgetItem(p.name))
            self.table.setItem(r, 1, QTableWidgetItem(src))
            self.table.setItem(r, 2, QTableWidgetItem(sz_str))
            item = QTableWidgetItem(str(p))
            item.setToolTip(str(p))
            self.table.setItem(r, 3, item)

    def _selected_path(self) -> Path | None:
        row = self.table.currentRow()
        if 0 <= row < len(self._paths):
            return self._paths[row]
        return None

    def _on_preview(self) -> None:
        p = self._selected_path()
        if p and p.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
            self.load_in_viewport_requested.emit(str(p))

    def _on_import_copy(self) -> None:
        p = self._selected_path()
        if p:
            self.import_copy_requested.emit(str(p))
