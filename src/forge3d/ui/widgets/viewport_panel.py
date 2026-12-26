"""Center Viewport panel wrapping GLViewportWidget with shading, views, compare, and ref overlay controls."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from forge3d.core.models import CheckpointRecord
from forge3d.project.manager import ProjectManager
from forge3d.references.slots import SLOT_SPEC_MAP
from forge3d.viewport.gl_viewport import CompareMode, GLViewportWidget, ShadingMode


class ViewportPanel(QFrame):
    """Center workspace hosting the interactive OpenGL 3D viewport and compact toolbar."""

    import_model_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self._project: ProjectManager | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        # Row 1: Shading, Projection, Views, Import
        bar1 = QHBoxLayout()
        bar1.setSpacing(4)

        self._shading_group = QButtonGroup(self)
        for mode_id, lbl in (("solid", "Solid"), ("material", "Material"), ("wireframe", "Wireframe")):
            b = QPushButton(lbl)
            b.setCheckable(True)
            b.setChecked(mode_id == "material")
            b.clicked.connect(lambda _c=False, m=mode_id: self._set_shading(m))
            self._shading_group.addButton(b)
            bar1.addWidget(b)

        bar1.addSpacing(8)
        self.ortho_btn = QPushButton("Ortho")
        self.ortho_btn.setCheckable(True)
        self.ortho_btn.toggled.connect(self._toggle_ortho)
        bar1.addWidget(self.ortho_btn)

        bar1.addSpacing(8)
        for view_key, lbl in (
            ("front", "F"),
            ("back", "Bk"),
            ("left", "L"),
            ("right", "R"),
            ("top", "T"),
            ("three_quarter", "3/4"),
        ):
            vb = QPushButton(lbl)
            vb.setFixedWidth(30)
            vb.setToolTip(f"{view_key.replace('_', ' ').title()} View")
            vb.clicked.connect(lambda _c=False, v=view_key: self.viewport.set_view_preset(v))
            bar1.addWidget(vb)

        frame_btn = QPushButton("Frame")
        frame_btn.clicked.connect(lambda: self.viewport.frame_model())
        bar1.addWidget(frame_btn)

        bar1.addStretch(1)
        import_btn = QPushButton("Import GLB/OBJ")
        import_btn.clicked.connect(self.import_model_clicked.emit)
        bar1.addWidget(import_btn)
        root.addLayout(bar1)

        # Row 2: Before/After Comparison + Reference Overlay
        bar2 = QHBoxLayout()
        bar2.setSpacing(6)
        bar2.addWidget(QLabel("Compare:"))
        self.compare_combo = QComboBox()
        self.compare_combo.setMinimumWidth(145)
        self.compare_combo.addItem("None", "")
        self.compare_combo.currentIndexChanged.connect(self._on_compare_changed)
        bar2.addWidget(self.compare_combo)

        self.compare_mode_combo = QComboBox()
        self.compare_mode_combo.addItem("Off", "none")
        self.compare_mode_combo.addItem("Ghost Overlay", "ghost")
        self.compare_mode_combo.addItem("Split Before/After", "split")
        self.compare_mode_combo.currentIndexChanged.connect(self._on_compare_changed)
        bar2.addWidget(self.compare_mode_combo)

        bar2.addSpacing(12)
        bar2.addWidget(QLabel("Ref Overlay:"))
        self.ref_combo = QComboBox()
        self.ref_combo.setMinimumWidth(135)
        self.ref_combo.addItem("None", "")
        self.ref_combo.currentIndexChanged.connect(self._on_ref_changed)
        bar2.addWidget(self.ref_combo)

        self.ref_opacity = QSlider(Qt.Orientation.Horizontal)
        self.ref_opacity.setRange(5, 100)
        self.ref_opacity.setValue(35)
        self.ref_opacity.setFixedWidth(90)
        self.ref_opacity.valueChanged.connect(lambda val: self.viewport.set_reference_opacity(val / 100.0))
        bar2.addWidget(self.ref_opacity)
        bar2.addStretch(1)
        root.addLayout(bar2)

        # Genuine interactive OpenGL viewport
        self.viewport = GLViewportWidget()
        root.addWidget(self.viewport, 1)

    def _set_shading(self, mode: str) -> None:
        self.viewport.set_shading_mode(mode)  # type: ignore[arg-type]

    def _toggle_ortho(self, checked: bool) -> None:
        self.viewport.set_orthographic(checked)
        self.ortho_btn.setText("Ortho" if checked else "Persp")

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        self.refresh_references()
        self.refresh_checkpoints()

    def refresh_references(self) -> None:
        prev = self.ref_combo.currentData()
        self.ref_combo.blockSignals(True)
        self.ref_combo.clear()
        self.ref_combo.addItem("None", "")
        if self._project is not None:
            for ref in self._project.metadata.references:
                spec = SLOT_SPEC_MAP[ref.slot]
                proc = str(self._project.root_dir / ref.processed_rel_path)
                self.ref_combo.addItem(f"{spec.short_label}: {ref.source_filename[:18]}", proc)
        if prev:
            idx = self.ref_combo.findData(prev)
            if idx >= 0:
                self.ref_combo.setCurrentIndex(idx)
        self.ref_combo.blockSignals(False)
        self._on_ref_changed()

    def refresh_checkpoints(self, checkpoints: list[CheckpointRecord] | None = None) -> None:
        prev = self.compare_combo.currentData()
        self.compare_combo.blockSignals(True)
        self.compare_combo.clear()
        self.compare_combo.addItem("None", "")
        if checkpoints is None and self._project is not None:
            checkpoints = self._project.db.list_checkpoints(limit=50)
        for chk in checkpoints or []:
            if chk.preview_glb_path and Path(chk.preview_glb_path).exists():
                self.compare_combo.addItem(f"{chk.label} ({chk.vertex_count:,}v)", chk.preview_glb_path)
        if prev:
            idx = self.compare_combo.findData(prev)
            if idx >= 0:
                self.compare_combo.setCurrentIndex(idx)
        self.compare_combo.blockSignals(False)

    def set_compare_checkpoint(self, glb_path: str) -> None:
        idx = self.compare_combo.findData(glb_path)
        if idx >= 0:
            self.compare_combo.setCurrentIndex(idx)
            if self.compare_mode_combo.currentData() == "none":
                self.compare_mode_combo.setCurrentIndex(2)  # Split Before/After
            self._on_compare_changed()

    def _on_compare_changed(self) -> None:
        glb_path = str(self.compare_combo.currentData() or "")
        mode = str(self.compare_mode_combo.currentData() or "none")
        if not glb_path or mode == "none":
            self.viewport.set_compare_mode("none")
            self.viewport.load_compare_model(None)
            return
        try:
            self.viewport.load_compare_model(glb_path)
            self.viewport.set_compare_mode(mode)  # type: ignore[arg-type]
        except Exception:
            self.viewport.set_compare_mode("none")

    def _on_ref_changed(self) -> None:
        path = str(self.ref_combo.currentData() or "")
        if not path or not Path(path).exists():
            self.viewport.set_reference_overlay(None)
            return
        self.viewport.set_reference_overlay(
            path,
            opacity=self.ref_opacity.value() / 100.0,
            label=self.ref_combo.currentText(),
        )
