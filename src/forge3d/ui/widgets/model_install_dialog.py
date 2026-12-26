"""Pre-download confirmation dialog showing exact files, sizes, destination, free space, and license."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from forge3d.models.manager import DownloadPlan
from forge3d.ui.theme import ACCENT_EMERALD, ERR_CRIMSON


def _fmt_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GiB ({n / 1e9:.2f} GB)"
    if n >= 1024**2:
        return f"{n / (1024**2):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


class ModelInstallConfirmDialog(QDialog):
    """Mandatory confirmation prompt displayed before downloading any local AI model weights."""

    def __init__(self, plan: DownloadPlan, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Confirm Model Download — {plan.display_name}")
        self.resize(680, 420)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QLabel(
            f"<b>{plan.display_name}</b> will be downloaded directly into your local models folder.<br>"
            "No duplicate HuggingFace cache will be created."
        )
        hdr.setWordWrap(True)
        root.addWidget(hdr)

        table = QTableWidget(len(plan.files), 4)
        table.setHorizontalHeaderLabels(["File", "Size", "Required", "SHA-256"])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        for r, spec in enumerate(plan.files):
            table.setItem(r, 0, QTableWidgetItem(spec.rel_path))
            table.setItem(r, 1, QTableWidgetItem(_fmt_bytes(spec.size_bytes)))
            table.setItem(r, 2, QTableWidgetItem("Yes" if spec.required else "Optional"))
            table.setItem(r, 3, QTableWidgetItem(spec.sha256[:16] + "…" if spec.sha256 else "Size check"))
        root.addWidget(table, 1)

        space_color = ACCENT_EMERALD if plan.has_enough_space else ERR_CRIMSON
        summary = QLabel(
            f"<b>Destination:</b> {plan.target_dir}<br>"
            f"<b>Total manifest size:</b> {_fmt_bytes(plan.total_bytes)}<br>"
            f"<b>Already downloaded:</b> {_fmt_bytes(plan.already_downloaded_bytes)}<br>"
            f"<b>Remaining download:</b> {_fmt_bytes(plan.bytes_to_download)}<br>"
            f"<b>Available disk space:</b> <span style='color:{space_color};'>{_fmt_bytes(plan.free_disk_bytes)}</span>"
        )
        summary.setWordWrap(True)
        summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(summary)

        lic_html = (
            f"<b>License:</b> <a style='color:#35B3A4;' href='{plan.license_url}'>{plan.license_name}</a> — {plan.license_notes}"
            if plan.license_url
            else f"<b>License:</b> {plan.license_name} — {plan.license_notes}"
        )
        lic = QLabel(lic_html)
        lic.setWordWrap(True)
        lic.setOpenExternalLinks(True)
        root.addWidget(lic)

        btns = QDialogButtonBox()
        ok_btn = btns.addButton(
            "Confirm && Download" if plan.already_downloaded_bytes == 0 else "Resume Download",
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        ok_btn.setObjectName("primaryBtn")
        ok_btn.setEnabled(plan.has_enough_space)
        btns.addButton(QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
