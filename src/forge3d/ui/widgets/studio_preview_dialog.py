"""On-demand Blender 5.2 EEVEE studio preview dialog (separate from interactive OpenGL viewport)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from forge3d.inspection.renderer import InspectionRenderResult


class BlenderStudioPreviewDialog(QDialog):
    """Displays standardized Blender EEVEE studio renders & diagnostic passes."""

    def __init__(self, result: InspectionRenderResult, asset_name: str = "", parent=None) -> None:
        super().__init__(parent)
        self._result = result
        self.setWindowTitle(f"Blender 5.2 Studio Preview — {asset_name or 'Current Model'}")
        self.resize(1120, 740)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        hdr = QHBoxLayout()
        cache_tag = "Cached" if result.cache_hit else f"Rendered in {result.duration_seconds:.1f}s"
        info = QLabel(
            f"<b>{asset_name or 'Active Model'}</b> &nbsp;|&nbsp; "
            f"Blender EEVEE &nbsp;|&nbsp; {result.resolution}×{result.resolution}px &nbsp;|&nbsp; {cache_tag}"
        )
        hdr.addWidget(info, 1)

        hdr.addWidget(QLabel("Pass:"))
        self.pass_combo = QComboBox()
        for p in result.passes:
            self.pass_combo.addItem(p.replace("_", " ").title(), p)
        self.pass_combo.currentIndexChanged.connect(self._refresh_grid)
        hdr.addWidget(self.pass_combo)

        close_b = QPushButton("Close")
        close_b.clicked.connect(self.accept)
        hdr.addWidget(close_b)
        root.addLayout(hdr)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._host = QWidget()
        self._grid = QGridLayout(self._host)
        self._grid.setSpacing(10)
        self._scroll.setWidget(self._host)
        root.addWidget(self._scroll, 1)

        self._refresh_grid()

    def _refresh_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        pass_name = str(self.pass_combo.currentData() or (self._result.passes[0] if self._result.passes else "clay"))
        cols = 3 if len(self._result.views) > 4 else 2
        for idx, view in enumerate(self._result.views):
            card = QWidget()
            cv = QVBoxLayout(card)
            cv.setContentsMargins(6, 6, 6, 6)
            lbl = QLabel(view.replace("_", " ").title())
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("font-weight: 600; font-size: 9pt; color: #35B3A4;")
            cv.addWidget(lbl)

            img_lbl = QLabel()
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img_lbl.setStyleSheet("background-color: #161A1E; border: 1px solid #2E343D; border-radius: 4px;")
            img_lbl.setMinimumSize(280, 280)
            p = self._result.get_pass(view, pass_name)
            if p and p.exists():
                pm = QPixmap(str(p))
                if not pm.isNull():
                    img_lbl.setPixmap(
                        pm.scaled(320, 320, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    )
                else:
                    img_lbl.setText("Failed to decode image")
            else:
                img_lbl.setText("Pass unavailable")
            cv.addWidget(img_lbl, 1)
            self._grid.addWidget(card, idx // cols, idx % cols)
