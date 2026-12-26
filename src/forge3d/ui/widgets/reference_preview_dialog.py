"""Modal preview showing the exact processed images sent to the AI backend vs retained views."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QVBoxLayout,
)

from forge3d.generation.schemas import PreparedReferenceBundle


class ProcessedReferencePreviewDialog(QDialog):
    """Lets the artist visually inspect orientation, padding, and background cutout before generation."""

    def __init__(self, bundle: PreparedReferenceBundle, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Processed AI Input Preview — {bundle.model_id} ({bundle.input_mode})")
        self.resize(860, 460)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        info = QLabel(
            "These exact 512×512 aspect-preserving cutouts (shown on white backdrop matching DINOv2 encoder input) "
            "are passed to the backend. No horizontal mirroring is applied."
        )
        info.setWordWrap(True)
        info.setObjectName("secondary")
        root.addWidget(info)

        if bundle.warnings:
            warn = QLabel("\n".join(f"• {w}" for w in bundle.warnings))
            warn.setWordWrap(True)
            warn.setObjectName("bannerUpcoming")
            root.addWidget(warn)

        row = QHBoxLayout()
        row.setSpacing(10)
        for view_key, prep in bundle.used_views.items():
            card = QFrame()
            card.setObjectName("card")
            cv = QVBoxLayout(card)
            cv.setContentsMargins(8, 8, 8, 8)
            title = QLabel(f"{view_key.upper()}  ({prep.source_filename[:18]})")
            title.setStyleSheet("font-weight: 600;")
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cv.addWidget(title)

            img_lbl = QLabel()
            img_lbl.setFixedSize(184, 184)
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img_lbl.setStyleSheet("background-color: #FFFFFF; border: 1px solid #3C4450; border-radius: 3px;")
            pm = QPixmap(prep.preview_rgb_path)
            if not pm.isNull():
                img_lbl.setPixmap(
                    pm.scaled(180, 180, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
            cv.addWidget(img_lbl, alignment=Qt.AlignmentFlag.AlignCenter)

            bg_txt = "BG removed" if prep.used_background_removal else "Alpha preserved"
            meta = QLabel(f"{prep.original_size[0]}×{prep.original_size[1]} → 512×512\n{bg_txt}")
            meta.setAlignment(Qt.AlignmentFlag.AlignCenter)
            meta.setObjectName("muted")
            cv.addWidget(meta)
            row.addWidget(card)
        row.addStretch(1)
        root.addLayout(row)

        ret_lbl = QLabel("RETAINED FOR FUTURE INSPECTION / REFINEMENT (NOT DISCARDED)")
        ret_lbl.setObjectName("sectionTitle")
        root.addWidget(ret_lbl)

        ret_list = QListWidget()
        ret_list.setMaximumHeight(110)
        if bundle.retained_views:
            for r in bundle.retained_views:
                ret_list.addItem(f"[{r.source_slot}] {r.source_filename} — {r.reason}")
        else:
            ret_list.addItem("All populated project references are included above.")
        root.addWidget(ret_list)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        root.addWidget(btns)
