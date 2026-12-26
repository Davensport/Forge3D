"""Generation Queue & Processing Mode budget configuration page."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forge3d.core.models import PROCESSING_MODE_BUDGETS, ProcessingMode
from forge3d.project.manager import ProjectManager


class QueuePage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._project: ProjectManager | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title = QLabel("Generation Queue & Processing Budgets")
        title.setObjectName("pageTitle")
        root.addWidget(title)

        note = QLabel(
            "Processing mode budgets are time LIMITS, not guaranteed completion times or artificial delays. "
            "Extended autonomous refinement activates in Phases 4 and 8."
        )
        note.setObjectName("bannerUpcoming")
        note.setWordWrap(True)
        root.addWidget(note)

        # Budget configuration
        grp = QGroupBox("Project Processing Budget")
        form = QFormLayout(grp)
        self.mode_combo = QComboBox()
        for m in ProcessingMode:
            desc, _ = PROCESSING_MODE_BUDGETS[m]
            self.mode_combo.addItem(f"{m.value.title()} — {desc}", m)
        self.budget_min = QSpinBox()
        self.budget_min.setRange(1, 2880)
        self.budget_min.setSuffix(" min")
        self.max_iters = QSpinBox()
        self.max_iters.setRange(1, 500)
        self.candidates = QSpinBox()
        self.candidates.setRange(1, 16)
        self.tex_res = QComboBox()
        for r in (512, 1024, 2048, 4096):
            self.tex_res.addItem(f"{r}×{r}", r)
        self.max_polys = QSpinBox()
        self.max_polys.setRange(500, 5000000)
        self.max_polys.setSingleStep(5000)
        self.target_game_polys = QSpinBox()
        self.target_game_polys.setRange(200, 500000)
        self.target_game_polys.setSingleStep(1000)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)

        form.addRow("Processing Mode:", self.mode_combo)
        form.addRow("Max Processing Time:", self.budget_min)
        form.addRow("Max Refinement Iterations:", self.max_iters)
        form.addRow("Candidate Count:", self.candidates)
        form.addRow("Texture Resolution:", self.tex_res)
        form.addRow("Max Polygon Budget:", self.max_polys)
        form.addRow("Target Game Polygons:", self.target_game_polys)
        form.addRow("Random Seed:", self.seed)

        save_row = QHBoxLayout()
        self.save_btn = QPushButton("Save Budget Settings to Project")
        self.save_btn.setObjectName("primaryBtn")
        self.save_btn.clicked.connect(self._save)
        save_row.addWidget(self.save_btn)
        save_row.addStretch(1)
        form.addRow("", save_row)
        root.addWidget(grp)

        # Job History Table
        lbl_h = QLabel("JOB HISTORY (SQLite)")
        lbl_h.setObjectName("sectionTitle")
        root.addWidget(lbl_h)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Job Title", "Status", "Steps", "Elapsed", "Current / Error"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, 1)

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        if project is None:
            self.table.setRowCount(0)
            self.save_btn.setEnabled(False)
            return
        self.save_btn.setEnabled(True)
        m = project.metadata
        idx = self.mode_combo.findData(m.processing_mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.budget_min.setValue(m.max_budget_minutes)
        self.max_iters.setValue(m.max_refinement_iterations)
        self.candidates.setValue(m.candidate_count)
        tidx = self.tex_res.findData(m.texture_resolution)
        if tidx >= 0:
            self.tex_res.setCurrentIndex(tidx)
        self.max_polys.setValue(m.max_polygon_count)
        self.target_game_polys.setValue(m.target_game_polygon_count)
        self.seed.setValue(m.random_seed)
        self.refresh_jobs()

    def refresh_jobs(self) -> None:
        if self._project is None:
            self.table.setRowCount(0)
            return
        jobs = self._project.db.list_jobs(limit=100)
        self.table.setRowCount(len(jobs))
        for r, j in enumerate(jobs):
            self.table.setItem(r, 0, QTableWidgetItem(j.title))
            self.table.setItem(r, 1, QTableWidgetItem(j.status))
            self.table.setItem(r, 2, QTableWidgetItem(f"{j.completed_steps}/{j.total_steps}"))
            self.table.setItem(r, 3, QTableWidgetItem(f"{j.elapsed_seconds:.1f}s"))
            self.table.setItem(r, 4, QTableWidgetItem(j.error_message or j.current_step))

    def _save(self) -> None:
        if self._project is None:
            return
        m = self._project.metadata
        mode = self.mode_combo.currentData()
        if isinstance(mode, ProcessingMode):
            m.processing_mode = mode
        m.max_budget_minutes = self.budget_min.value()
        m.max_refinement_iterations = self.max_iters.value()
        m.candidate_count = self.candidates.value()
        m.texture_resolution = int(self.tex_res.currentData())
        m.max_polygon_count = self.max_polys.value()
        m.target_game_polygon_count = self.target_game_polys.value()
        m.random_seed = self.seed.value()
        self._project.save()
