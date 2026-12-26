"""Regional Inspection dialog: manual rectangular ROI selector, regional refs with provenance, and close-up renders."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from forge3d.inspection.regional import attach_regional_reference, render_closeup_for_region
from forge3d.inspection.regions import project_bbox_to_3d_surface
from forge3d.inspection.schemas import AssetRegion, InspectionReport, ReferenceProvenance


class _RoiImageLabel(QLabel):
    """Displays a rendered view and lets the user drag a normalized rectangular ROI."""

    roi_selected = Signal(list)  # [x0, y0, x1, y1] normalized

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 320)
        self.setStyleSheet("background-color:#14161A; border:1px solid #2E343D;")
        self._base_pm: QPixmap | None = None
        self._start: QPoint | None = None
        self._end: QPoint | None = None
        self._img_rect = QRect()

    def set_image(self, path: Path | None) -> None:
        if path and path.exists():
            pm = QPixmap(str(path))
            self._base_pm = pm if not pm.isNull() else None
        else:
            self._base_pm = None
        self._start = None
        self._end = None
        self.update()

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.MouseButton.LeftButton and self._base_pm is not None:
            self._start = ev.position().toPoint()
            self._end = self._start
            self.update()

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if self._start is not None:
            self._end = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if self._start is not None and self._end is not None and not self._img_rect.isEmpty():
            r = QRect(self._start, self._end).normalized().intersected(self._img_rect)
            if r.width() >= 8 and r.height() >= 8:
                x0 = (r.left() - self._img_rect.left()) / max(1, self._img_rect.width())
                y0 = (r.top() - self._img_rect.top()) / max(1, self._img_rect.height())
                x1 = (r.right() - self._img_rect.left()) / max(1, self._img_rect.width())
                y1 = (r.bottom() - self._img_rect.top()) / max(1, self._img_rect.height())
                self.roi_selected.emit([round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)])
        self._start = None
        self._end = None
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 22, 26))
        if self._base_pm is not None:
            scaled = self._base_pm.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = (self.width() - scaled.width()) // 2
            oy = (self.height() - scaled.height()) // 2
            self._img_rect = QRect(ox, oy, scaled.width(), scaled.height())
            p.drawPixmap(ox, oy, scaled)
        else:
            self._img_rect = QRect()
            p.setPen(QColor(135, 146, 158))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No rendered view available")
        if self._start is not None and self._end is not None:
            r = QRect(self._start, self._end).normalized()
            p.setPen(QPen(QColor(245, 184, 52), 2))
            p.drawRect(r)
        p.end()


class RegionalInspectionDialog(QDialog):
    """Manage localized asset regions, manual ROI fallback, dedicated regional refs, and high-res close-ups."""

    focus_region_requested = Signal(object)  # AssetRegion

    def __init__(
        self,
        report: InspectionReport,
        blender_executable: str,
        storage_root: Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.report = report
        self.blender_executable = blender_executable
        self.storage_root = storage_root
        self.setWindowTitle("Regional Inspection & Close-Up Manager")
        self.resize(980, 620)

        root = QHBoxLayout(self)

        # Left column: Region list & actions
        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Identified Regions</b>"))
        self.region_list = QListWidget()
        self.region_list.currentRowChanged.connect(self._on_select_region)
        left.addWidget(self.region_list, 1)

        btn_focus = QPushButton("Focus in Viewport")
        btn_focus.clicked.connect(self._on_focus)
        btn_attach = QPushButton("Attach Regional Reference…")
        btn_attach.clicked.connect(self._on_attach_ref)
        btn_closeup = QPushButton("Render 1024px Close-Up")
        btn_closeup.clicked.connect(self._on_render_closeup)
        for b in (btn_focus, btn_attach, btn_closeup):
            left.addWidget(b)

        self.provenance_combo = QComboBox()
        self.provenance_combo.addItem("Independent Detail Reference", ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE)
        self.provenance_combo.addItem("Original Full-Object Reference", ReferenceProvenance.ORIGINAL_FULL_REFERENCE)
        self.provenance_combo.addItem("Cropped Original Reference", ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE)
        left.addWidget(QLabel("Reference Provenance:"))
        left.addWidget(self.provenance_combo)

        self.detail_lbl = QLabel("")
        self.detail_lbl.setWordWrap(True)
        self.detail_lbl.setObjectName("muted")
        left.addWidget(self.detail_lbl)
        root.addLayout(left, 1)

        # Right column: Manual ROI selector on rendered view
        right = QVBoxLayout()
        top = QHBoxLayout()
        top.addWidget(QLabel("<b>Manual ROI Selector</b> (drag rectangle to add region):"))
        self.view_combo = QComboBox()
        for v in self.report.rendered_views.keys():
            self.view_combo.addItem(v.replace("_", " ").title(), v)
        self.view_combo.currentIndexChanged.connect(self._load_view_image)
        top.addWidget(self.view_combo)
        right.addLayout(top)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("New Region Label:"))
        self.new_label_edit = QLineEdit("Custom Region")
        name_row.addWidget(self.new_label_edit, 1)
        right.addLayout(name_row)

        self.roi_canvas = _RoiImageLabel()
        self.roi_canvas.roi_selected.connect(self._on_roi_drawn)
        right.addWidget(self.roi_canvas, 1)

        close_btn = QPushButton("Done")
        close_btn.clicked.connect(self.accept)
        right.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)
        root.addLayout(right, 2)

        self._refresh_regions()
        self._load_view_image()

    def _refresh_regions(self) -> None:
        self.region_list.clear()
        for r in self.report.regions:
            tag = " [P4.5]" if r.suitable_for_regional_reconstruction else ""
            item = QListWidgetItem(f"{r.label}{tag}  ({r.detection_method}, {int(r.localization_confidence * 100)}%)")
            self.region_list.addItem(item)
        if self.report.regions:
            self.region_list.setCurrentRow(0)

    def _selected_region(self) -> AssetRegion | None:
        row = self.region_list.currentRow()
        if 0 <= row < len(self.report.regions):
            return self.report.regions[row]
        return None

    def _on_select_region(self, _row: int) -> None:
        r = self._selected_region()
        if r is None:
            self.detail_lbl.setText("")
            return
        self.detail_lbl.setText(
            f"Views: {', '.join(r.source_views)}\n"
            f"Faces mapped: {len(r.associated_face_indices):,}\n"
            f"Attached refs: {len(r.regional_references)}\n"
            f"Close-up renders: {len(r.closeup_render_paths)}"
        )

    def _load_view_image(self) -> None:
        v = str(self.view_combo.currentData() or "")
        clay = self.report.rendered_views.get(v, {}).get("clay")
        self.roi_canvas.set_image(Path(clay) if clay else None)

    def _on_roi_drawn(self, bbox_norm: list[float]) -> None:
        v = str(self.view_combo.currentData() or "front")
        label = self.new_label_edit.text().strip() or "Custom Region"
        fidx: list[int] = []
        vidx: list[int] = []
        g_bounds = None
        b_bounds = None
        conf = 0.65
        if self.report.render_cache_dir:
            cam_json = Path(self.report.render_cache_dir) / "cameras.json"
            depth_p = self.report.rendered_views.get(v, {}).get("depth")
            if cam_json.exists():
                fidx, vidx, g_bounds, b_bounds, conf = project_bbox_to_3d_surface(
                    self.report.mesh_path,
                    cam_json,
                    v,
                    bbox_norm,
                    depth_png_path=depth_p,
                )
        reg = AssetRegion(
            label=label,
            detection_method="manual_roi",
            source_views=[v],
            bboxes_2d={v: bbox_norm},
            associated_face_indices=fidx[:2000],
            associated_vertex_indices=vidx[:2000],
            bounds_3d_gltf=g_bounds,
            bounds_3d_blender=b_bounds,
            localization_confidence=conf,
            mesh_version_id=self.report.mesh_version_id,
            suitable_for_regional_reconstruction=True,
            reconstruction_rationale="User-selected region of interest.",
        )
        self.report.regions.append(reg)
        self._refresh_regions()
        self.region_list.setCurrentRow(len(self.report.regions) - 1)
        if g_bounds:
            self.focus_region_requested.emit(reg)

    def _on_focus(self) -> None:
        r = self._selected_region()
        if r and r.bounds_3d_gltf:
            self.focus_region_requested.emit(r)

    def _on_attach_ref(self) -> None:
        r = self._selected_region()
        if r is None:
            return
        fp, _ = QFileDialog.getOpenFileName(
            self,
            f"Attach Reference for {r.label}",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if not fp:
            return
        prov = self.provenance_combo.currentData()
        attach_regional_reference(r, fp, prov, self.storage_root / "regional_refs")
        self._on_select_region(self.region_list.currentRow())
        QMessageBox.information(self, "Reference Attached", f"Attached {Path(fp).name} to '{r.label}' ({prov.value}).")

    def _on_render_closeup(self) -> None:
        r = self._selected_region()
        if r is None:
            return
        if not self.blender_executable or not Path(self.blender_executable).exists():
            QMessageBox.warning(self, "Blender Not Found", "Configure Blender executable in Settings first.")
            return
        try:
            saved = render_closeup_for_region(
                region=r,
                mesh_path=self.report.mesh_path,
                blender_executable=self.blender_executable,
                cache_root=self.storage_root / "closeup_cache",
                resolution=1024,
            )
            self._on_select_region(self.region_list.currentRow())
            QMessageBox.information(
                self,
                "Close-Up Render Complete",
                f"Rendered {len(saved)} close-up view(s) for '{r.label}' at 1024px.",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Close-Up Render Failed", str(exc))
