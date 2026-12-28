"""Asset Library page: project/export files + Reusable Modular Component Library."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from forge3d.components.library import ComponentLibraryManager
from forge3d.components.schemas import LibraryComponentMetadata
from forge3d.config.settings import AppSettings
from forge3d.project.manager import ProjectManager

ASSET_EXTS = {".glb", ".gltf", ".obj", ".stl", ".fbx", ".blend"}


class AssetLibraryPage(QWidget):
    load_in_viewport_requested = Signal(str)
    import_copy_requested = Signal(str)
    insert_library_component_requested = Signal(str)  # entry_id
    export_library_component_requested = Signal(str, str)  # entry_id, dest_path

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._project: ProjectManager | None = None
        self._paths: list[Path] = []
        self._lib_entries: list[LibraryComponentMetadata] = []
        self._lib = ComponentLibraryManager()

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Asset & Component Library")
        title.setObjectName("pageTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)
        refresh_b = QPushButton("Refresh")
        refresh_b.clicked.connect(self.refresh)
        hdr.addWidget(refresh_b)
        root.addLayout(hdr)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            "QTabWidget::pane { background: #1A1D23; border: 1px solid #2E343D; }"
            "QTabBar::tab { background: #23272D; color: #C5CDD8; padding: 6px 14px; border: 1px solid #2E343D; }"
            "QTabBar::tab:selected { background: #2C333E; color: #FFFFFF; border-bottom-color: #2C333E; }"
        )

        # --- Tab 1: Existing Project & Export Files ---
        files_tab = QWidget()
        fv = QVBoxLayout(files_tab)
        fv.setContentsMargins(6, 8, 6, 6)
        note = QLabel(
            "External library folders (such as H:\\Blender Assets) are read-only here. "
            "Forge3D never overwrites existing user assets."
        )
        note.setStyleSheet("color: #A8B3C2; font-size: 12px;")
        fv.addWidget(note)

        _table_qss = (
            "QTableWidget { background-color: #16191F; alternate-background-color: #1D2129; "
            "color: #E2E8F0; gridline-color: #2E343D; border: 1px solid #2E343D; selection-background-color: #2B5B84; }"
            "QTableWidget::item { padding: 4px 6px; }"
            "QHeaderView::section { background-color: #23272D; color: #CBD5E1; padding: 5px; border: 1px solid #2E343D; font-weight: 600; }"
            "QTableCornerButton::section { background-color: #23272D; border: 1px solid #2E343D; }"
        )
        self.table = QTableWidget(0, 4)
        self.table.setStyleSheet(_table_qss)
        self.table.setHorizontalHeaderLabels(["File", "Source", "Size", "Path"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        fv.addWidget(self.table, 1)

        btns = QHBoxLayout()
        view_b = QPushButton("Preview in Viewport")
        view_b.setObjectName("primaryBtn")
        copy_b = QPushButton("Import Copy into Project")
        view_b.clicked.connect(self._on_preview)
        copy_b.clicked.connect(self._on_import_copy)
        btns.addWidget(view_b)
        btns.addWidget(copy_b)
        btns.addStretch(1)
        fv.addLayout(btns)
        self.tabs.addTab(files_tab, "Project & Export Files")

        # --- Tab 2: Reusable Modular Components ---
        comp_tab = QWidget()
        cv = QVBoxLayout(comp_tab)
        cv.setContentsMargins(6, 8, 6, 6)
        cnote = QLabel(
            f"Shared reusable component store: {self._lib.root}  "
            "(Inserting deep-copies the mesh; originals remain immutable)."
        )
        cnote.setStyleSheet("color: #A8B3C2; font-size: 12px;")
        cv.addWidget(cnote)

        search_row = QHBoxLayout()
        self.comp_search_edit = QLineEdit()
        self.comp_search_edit.setPlaceholderText("Search components, roles, tags, variants…")
        self.comp_search_edit.textChanged.connect(self._refresh_component_table)
        search_row.addWidget(self.comp_search_edit, 1)
        cv.addLayout(search_row)

        self.comp_table = QTableWidget(0, 7)
        self.comp_table.setStyleSheet(_table_qss)
        self.comp_table.setHorizontalHeaderLabels(
            ["Name", "Category", "Role", "Tris", "Articulation", "Version / Variant", "Provenance"]
        )
        self.comp_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.comp_table.verticalHeader().setVisible(False)
        self.comp_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.comp_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.comp_table.setAlternatingRowColors(True)
        cv.addWidget(self.comp_table, 1)

        cbtns = QHBoxLayout()
        self.comp_preview_btn = QPushButton("Preview in Viewport")
        self.comp_preview_btn.setObjectName("primaryBtn")
        self.comp_insert_btn = QPushButton("Insert into Current Project")
        self.comp_export_btn = QPushButton("Export Standalone GLB…")
        self.comp_preview_btn.clicked.connect(self._on_preview_component)
        self.comp_insert_btn.clicked.connect(self._on_insert_component)
        self.comp_export_btn.clicked.connect(self._on_export_component)
        cbtns.addWidget(self.comp_preview_btn)
        cbtns.addWidget(self.comp_insert_btn)
        cbtns.addWidget(self.comp_export_btn)
        cbtns.addStretch(1)
        cv.addLayout(cbtns)
        self.tabs.addTab(comp_tab, "Reusable Components")

        root.addWidget(self.tabs, 1)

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

        # Refresh Reusable Components table
        self._refresh_component_table()

    def _refresh_component_table(self) -> None:
        q = self.comp_search_edit.text().strip() if hasattr(self, "comp_search_edit") else ""
        self._lib_entries = self._lib.search_components(q) if q else self._lib.list_components()
        self.comp_table.setRowCount(len(self._lib_entries))
        for r, meta in enumerate(self._lib_entries):
            vv = f"v{meta.version}" + (f" ({meta.variant_label})" if meta.variant_label else "")
            self.comp_table.setItem(r, 0, QTableWidgetItem(meta.name))
            self.comp_table.setItem(r, 1, QTableWidgetItem(meta.category))
            self.comp_table.setItem(r, 2, QTableWidgetItem(meta.role_tag))
            self.comp_table.setItem(r, 3, QTableWidgetItem(f"{meta.triangle_count:,}"))
            self.comp_table.setItem(r, 4, QTableWidgetItem(meta.articulation.articulation_type))
            self.comp_table.setItem(r, 5, QTableWidgetItem(vv))
            self.comp_table.setItem(r, 6, QTableWidgetItem(meta.provenance))

    def _selected_path(self) -> Path | None:
        row = self.table.currentRow()
        if 0 <= row < len(self._paths):
            return self._paths[row]
        return None

    def _selected_component(self) -> LibraryComponentMetadata | None:
        row = self.comp_table.currentRow()
        if 0 <= row < len(self._lib_entries):
            return self._lib_entries[row]
        return None

    def _on_preview(self) -> None:
        p = self._selected_path()
        if p and p.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
            self.load_in_viewport_requested.emit(str(p))

    def _on_import_copy(self) -> None:
        p = self._selected_path()
        if p:
            self.import_copy_requested.emit(str(p))

    def _on_preview_component(self) -> None:
        meta = self._selected_component()
        if meta is None:
            return
        try:
            mp = self._lib.resolve_mesh_path(meta.entry_id)
            self.load_in_viewport_requested.emit(str(mp))
        except Exception:
            pass

    def _on_insert_component(self) -> None:
        meta = self._selected_component()
        if meta is not None:
            self.insert_library_component_requested.emit(meta.entry_id)

    def _on_export_component(self) -> None:
        meta = self._selected_component()
        if meta is None:
            return
        dst, _ = QFileDialog.getSaveFileName(
            self,
            "Export Reusable Component",
            str(Path(self.settings.default_export_dir) / f"{meta.name.replace(' ', '_')}.glb"),
            "GLB Files (*.glb)",
        )
        if dst:
            self.export_library_component_requested.emit(meta.entry_id, dst)
