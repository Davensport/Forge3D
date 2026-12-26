"""Model Manager page displaying researched Phase 2 local AI backends (no automatic downloads)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.settings import AppSettings
from forge3d.models.catalog import LocalModelEntry, get_model_catalog
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, WARN_AMBER


class ModelManagerPage(QWidget):
    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._entries: list[LocalModelEntry] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Local AI Model Manager")
        title.setObjectName("pageTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)
        refresh_b = QPushButton("Rescan Models Dir")
        refresh_b.clicked.connect(self.refresh)
        hdr.addWidget(refresh_b)
        root.addLayout(hdr)

        banner = QLabel(
            "Phase 2 Upcoming: Local image-to-3D model downloads and isolated inference workers are not active "
            "in Phase 1. Forge3D NEVER downloads large weights automatically without showing sizes and obtaining "
            "explicit user confirmation."
        )
        banner.setObjectName("bannerUpcoming")
        banner.setWordWrap(True)
        root.addWidget(banner)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Model / Backend", "Views", "Download Size", "Est. VRAM", "Status", "License", "Compatibility"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._on_select)
        root.addWidget(self.table, 1)

        self.detail_lbl = QLabel("Select a model to view repository, license notes, and Phase 2 recommendations.")
        self.detail_lbl.setObjectName("secondary")
        self.detail_lbl.setWordWrap(True)
        root.addWidget(self.detail_lbl)

        btns = QHBoxLayout()
        dl_btn = QPushButton("Download / Install (Phase 2 — Confirmation Required)")
        dl_btn.setEnabled(False)
        btns.addWidget(dl_btn)
        rm_btn = QPushButton("Remove Selected")
        rm_btn.setEnabled(False)
        btns.addWidget(rm_btn)
        info_btn = QPushButton("Show Install Requirements")
        info_btn.clicked.connect(self._show_selected_info)
        btns.addWidget(info_btn)
        btns.addStretch(1)
        root.addLayout(btns)

        self.refresh()

    def refresh(self) -> None:
        models_dir = Path(self.settings.models_dir) if self.settings.models_dir else None
        self._entries = get_model_catalog(models_dir=models_dir, gpu_vram_gb=16.0)
        self.table.setRowCount(len(self._entries))
        for r, e in enumerate(self._entries):
            self.table.setItem(r, 0, QTableWidgetItem(e.display_name))
            self.table.setItem(r, 1, QTableWidgetItem(", ".join(e.supported_views)))
            self.table.setItem(r, 2, QTableWidgetItem(f"~{e.estimated_download_gb:.1f} GB"))
            vram_item = QTableWidgetItem(f"~{e.estimated_vram_gb:.1f} GB")
            if "fits-vram" in e.tags:
                vram_item.setForeground(QColor(ACCENT_EMERALD))
            elif "tight-vram" in e.tags:
                vram_item.setForeground(QColor(WARN_AMBER))
            self.table.setItem(r, 3, vram_item)

            status_txt = f"Installed ({e.disk_usage_gb:.2f} GB)" if e.installed else f"Not installed ({e.phase_available})"
            st_item = QTableWidgetItem(status_txt)
            st_item.setForeground(QColor(ACCENT_TEAL if e.installed else WARN_AMBER))
            self.table.setItem(r, 4, st_item)

            self.table.setItem(r, 5, QTableWidgetItem(e.license_name))
            self.table.setItem(r, 6, QTableWidgetItem(e.windows_compatibility))

    def _on_select(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._entries):
            e = self._entries[row]
            self.detail_lbl.setText(
                f"{e.display_name} — Repo: {e.repository}\n"
                f"License Note: {e.license_notes}  |  Notes: {e.notes}"
            )

    def _show_selected_info(self) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._entries)):
            return
        e = self._entries[row]
        QMessageBox.information(
            self,
            e.display_name,
            f"Repository: {e.repository}\n"
            f"Estimated Download: ~{e.estimated_download_gb:.1f} GB\n"
            f"Estimated VRAM: ~{e.estimated_vram_gb:.1f} GB\n"
            f"License: {e.license_name}\n"
            f"Notes: {e.license_notes}\n\n"
            f"Windows Compatibility: {e.windows_compatibility}\n"
            f"Available in: {e.phase_available}\n\n"
            f"{e.notes}",
        )
