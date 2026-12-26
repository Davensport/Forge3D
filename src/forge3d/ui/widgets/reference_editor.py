"""Non-destructive Reference Image Editor dialog (crop, rotate, mirror, bg removal, normalize)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from forge3d.core.models import ReferenceImageItem, ReferenceTransform
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import update_reference_transform
from forge3d.references.slots import SLOT_SPEC_MAP


class ReferenceEditorDialog(QDialog):
    """Edits derived reference image transforms while leaving the original file untouched."""

    def __init__(self, project: ProjectManager, item: ReferenceImageItem, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self.item = item
        spec = SLOT_SPEC_MAP[item.slot]
        self.setWindowTitle(f"Edit Reference — {spec.label} ({item.source_filename})")
        self.resize(740, 480)

        main = QHBoxLayout(self)

        # Left: Preview
        preview_box = QVBoxLayout()
        self.preview_lbl = QLabel()
        self.preview_lbl.setMinimumSize(360, 360)
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setStyleSheet(
            "background-color: #141618; border: 1px solid #2E343D; border-radius: 4px;"
        )
        preview_box.addWidget(self.preview_lbl, 1)
        self.meta_lbl = QLabel("")
        self.meta_lbl.setObjectName("muted")
        preview_box.addWidget(self.meta_lbl)
        main.addLayout(preview_box, 1)

        # Right: Controls
        ctrl = QWidget()
        ctrl.setFixedWidth(310)
        form = QFormLayout(ctrl)
        t = item.transform

        self.crop_x = self._spin(0.0, 0.95, 0.02, t.crop_x)
        self.crop_y = self._spin(0.0, 0.95, 0.02, t.crop_y)
        self.crop_w = self._spin(0.05, 1.0, 0.02, t.crop_w)
        self.crop_h = self._spin(0.05, 1.0, 0.02, t.crop_h)
        self.rotation = self._spin(-360.0, 360.0, 90.0, t.rotation_deg, decimals=1)
        self.zoom = self._spin(0.25, 4.0, 0.1, t.zoom)
        self.weight = self._spin(0.0, 2.0, 0.1, item.weight)

        self.mirror_h = QCheckBox("Mirror Horizontally")
        self.mirror_h.setChecked(t.mirror_horizontal)
        self.mirror_v = QCheckBox("Mirror Vertically")
        self.mirror_v.setChecked(t.mirror_vertical)
        self.remove_bg = QCheckBox("Remove Background (OpenCV GrabCut)")
        self.remove_bg.setChecked(t.remove_background)
        self.norm_scale = QCheckBox("Normalize Scale (80% height, centered)")
        self.norm_scale.setChecked(t.normalize_scale)

        self.annotation = QLineEdit(item.annotation)
        self.annotation.setPlaceholderText("Notes for this reference view…")

        form.addRow("Crop X:", self.crop_x)
        form.addRow("Crop Y:", self.crop_y)
        form.addRow("Crop Width:", self.crop_w)
        form.addRow("Crop Height:", self.crop_h)
        form.addRow("Rotation (°):", self.rotation)
        rot_btns = QHBoxLayout()
        for delta in (-90, 90, 180):
            b = QPushButton(f"{delta:+d}°")
            b.clicked.connect(lambda _c=False, d=delta: self.rotation.setValue(((self.rotation.value() + d) + 180) % 360 - 180))
            rot_btns.addWidget(b)
        form.addRow("", rot_btns)
        form.addRow("Zoom:", self.zoom)
        form.addRow("Weight:", self.weight)
        form.addRow(self.mirror_h)
        form.addRow(self.mirror_v)
        form.addRow(self.remove_bg)
        form.addRow(self.norm_scale)
        form.addRow("Annotation:", self.annotation)

        apply_btn = QPushButton("Apply Preview")
        apply_btn.clicked.connect(self._apply_changes)
        form.addRow(apply_btn)

        reset_btn = QPushButton("Reset to Original")
        reset_btn.clicked.connect(self._reset_transform)
        form.addRow(reset_btn)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        main.addWidget(ctrl)
        self._refresh_preview()

    @staticmethod
    def _spin(lo: float, hi: float, step: float, val: float, decimals: int = 2) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setDecimals(decimals)
        sp.setValue(val)
        return sp

    def _build_transform(self) -> ReferenceTransform:
        cx = self.crop_x.value()
        cy = self.crop_y.value()
        cw = min(self.crop_w.value(), max(0.05, 1.0 - cx))
        ch = min(self.crop_h.value(), max(0.05, 1.0 - cy))
        return ReferenceTransform(
            crop_x=cx,
            crop_y=cy,
            crop_w=cw,
            crop_h=ch,
            rotation_deg=self.rotation.value(),
            mirror_horizontal=self.mirror_h.isChecked(),
            mirror_vertical=self.mirror_v.isChecked(),
            remove_background=self.remove_bg.isChecked(),
            normalize_scale=self.norm_scale.isChecked(),
            zoom=self.zoom.value(),
        )

    def _refresh_preview(self) -> None:
        proc = self.project.root_dir / self.item.processed_rel_path
        pm = QPixmap(str(proc))
        if not pm.isNull():
            self.preview_lbl.setPixmap(
                pm.scaled(350, 350, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        fg_txt = f"{self.item.foreground_height_ratio * 100:.0f}%" if self.item.foreground_height_ratio else "n/a"
        self.meta_lbl.setText(
            f"{self.item.width}×{self.item.height} px  |  Alpha: {'Yes' if self.item.has_alpha else 'No'}  |  FG Height: {fg_txt}"
        )

    def _apply_changes(self) -> bool:
        try:
            self.item = update_reference_transform(
                self.project,
                self.item.id,
                self._build_transform(),
                weight=self.weight.value(),
                annotation=self.annotation.text().strip(),
            )
            self._refresh_preview()
            return True
        except Exception as exc:
            QMessageBox.warning(self, "Reference Processing Error", str(exc))
            return False

    def _reset_transform(self) -> None:
        self.crop_x.setValue(0.0)
        self.crop_y.setValue(0.0)
        self.crop_w.setValue(1.0)
        self.crop_h.setValue(1.0)
        self.rotation.setValue(0.0)
        self.zoom.setValue(1.0)
        self.mirror_h.setChecked(False)
        self.mirror_v.setChecked(False)
        self.remove_bg.setChecked(False)
        self.norm_scale.setChecked(False)
        self._apply_changes()

    def _accept(self) -> None:
        if self._apply_changes():
            self.accept()
