"""End-to-End Forge3D Asset Generation & Inspection Workflow Panel (`Pipeline` tab).

Wires genuine existing production services (AssetWorkflowRunner) directly into the desktop
UI with stage-level progress, cancellation, safe retry/resume, live VRAM + Windows commit
telemetry, and one-click Godot 4.7.2 / Live Blender / Exports inspection.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory, GenerationQualityPreset, HardwareSnapshot
from forge3d.hardware.memory_telemetry import capture_memory_telemetry, query_windows_commit_mb
from forge3d.pipeline.asset_workflow import (
    AssetWorkflowConfig,
    AssetWorkflowManifest,
    WORKFLOW_STAGE_ORDER,
    find_latest_workflow_manifest,
)
from forge3d.project.manager import ProjectManager
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, ERR_CRIMSON, WARN_AMBER

_NON_BIO_CATEGORIES = {
    AssetCategory.APPAREL_ARMOR,
    AssetCategory.WEAPON_EQUIPMENT,
    AssetCategory.ARCHITECTURE,
    AssetCategory.FURNITURE_PROP,
    AssetCategory.VEGETATION,
    AssetCategory.VEHICLE_MECHANICAL,
    AssetCategory.ENVIRONMENT,
    AssetCategory.PRECISION,
    AssetCategory.PROP,
}


class WorkflowPanel(QWidget):
    """Unified vertical-slice desktop workflow panel running strictly via BackgroundTaskWorker."""

    run_workflow_requested = Signal(object)     # AssetWorkflowConfig
    resume_workflow_requested = Signal(object)  # AssetWorkflowManifest
    cancel_workflow_requested = Signal()
    load_in_viewport_requested = Signal(str)    # glb path
    inspect_in_godot_requested = Signal(str)    # glb path
    open_in_blender_requested = Signal(str)     # blend or glb path
    open_exports_requested = Signal()

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._project: ProjectManager | None = None
        self._latest_manifest: AssetWorkflowManifest | None = None
        self._last_output_glb: str = ""
        self._last_output_blend: str = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setObjectName("scrollViewport")
        host = QWidget()
        host.setObjectName("scrollHost")
        v = QVBoxLayout(host)
        v.setContentsMargins(6, 8, 6, 8)
        v.setSpacing(8)

        intro = QLabel(
            "Run a complete local offline asset pipeline from your project references or active mesh. "
            "Every stage is saved atomically for safe resume and zero external API calls."
        )
        intro.setObjectName("muted")
        intro.setWordWrap(True)
        v.addWidget(intro)

        # --- Configuration ---
        cfg_grp = QGroupBox("Workflow Configuration")
        f = QFormLayout(cfg_grp)
        f.setSpacing(6)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.name_edit = QLineEdit("ForgeAsset")
        f.addRow("Asset Name:", self.name_edit)

        self.cat_combo = QComboBox()
        self.cat_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for c in AssetCategory:
            self.cat_combo.addItem(c.value.replace("_", " ").title(), c)
        self.cat_combo.currentIndexChanged.connect(self._update_bio_controls)
        f.addRow("Category:", self.cat_combo)

        self.style_combo = QComboBox()
        self.style_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for s_lbl, s_id in (
            ("Stylized Realistic", "stylized_realistic"),
            ("Realistic", "realistic"),
            ("Semi-Realistic", "semi_realistic"),
            ("Low-Poly", "low_poly"),
            ("Hand-Painted", "hand_painted"),
            ("Cartoon / Anime", "stylized_cartoon"),
        ):
            self.style_combo.addItem(s_lbl, s_id)
        f.addRow("Art Style:", self.style_combo)

        self.species_combo = QComboBox()
        self.species_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for lbl, val in (
            ("Auto (by category)", "auto"),
            ("Reptilian Creature", "reptilian"),
            ("Human / Humanoid", "human"),
            ("Generic Organic", "generic"),
        ):
            self.species_combo.addItem(lbl, val)
        f.addRow("Anatomy Hint:", self.species_combo)

        self.preset_combo = QComboBox()
        self.preset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.preset_combo.addItem("Draft (fast)", GenerationQualityPreset.DRAFT)
        self.preset_combo.addItem("Balanced", GenerationQualityPreset.BALANCED)
        self.preset_combo.addItem("High", GenerationQualityPreset.HIGH)
        self.preset_combo.setCurrentIndex(1)
        f.addRow("Gen Quality:", self.preset_combo)

        mesh_row = QHBoxLayout()
        self.mesh_path_edit = QLineEdit()
        self.mesh_path_edit.setPlaceholderText("Leave blank to generate from static refs")
        browse_mesh_btn = QPushButton("…")
        browse_mesh_btn.setFixedWidth(28)
        browse_mesh_btn.setToolTip("Reuse an existing GLB/OBJ mesh as immutable input")
        browse_mesh_btn.clicked.connect(self._on_browse_mesh)
        mesh_row.addWidget(self.mesh_path_edit, 1)
        mesh_row.addWidget(browse_mesh_btn)
        f.addRow("Existing Mesh:", mesh_row)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2147483647)
        self.seed_spin.setValue(42)
        f.addRow("Seed:", self.seed_spin)

        self.tri_spin = QSpinBox()
        self.tri_spin.setRange(1000, 300000)
        self.tri_spin.setSingleStep(5000)
        self.tri_spin.setValue(60000)
        f.addRow("Triangle Budget:", self.tri_spin)

        self.tex_res_combo = QComboBox()
        for r in (1024, 2048, 4096):
            self.tex_res_combo.addItem(f"{r} × {r}", r)
        self.tex_res_combo.setCurrentIndex(1)
        f.addRow("Texture Res:", self.tex_res_combo)
        v.addWidget(cfg_grp)

        # --- Optional Stages ---
        opt_grp = QGroupBox("Pipeline Stages")
        ov = QVBoxLayout(opt_grp)
        ov.setSpacing(4)
        self.chk_repair = QCheckBox("Safe Boundary Repair (preserves intentional openings)")
        self.chk_repair.setChecked(True)
        self.chk_optimize = QCheckBox("Optimize Regional Triangle Budget")
        self.chk_optimize.setChecked(True)
        self.chk_facial = QCheckBox("Reconstruct Functional Facial Anatomy (eyes/lids/jaw)")
        self.chk_facial.setChecked(False)
        self.chk_extremities = QCheckBox("Reconstruct Articulated Extremities (hands/feet/digits)")
        self.chk_extremities.setChecked(False)
        self.chk_bake = QCheckBox("Prepare UV / Bake & Texture Pipeline")
        self.chk_bake.setChecked(True)
        self.chk_ai_tex = QCheckBox("Enable Optional Local AI Texturing (.venv-tex)")
        tex_py = Path(__file__).resolve().parents[4] / ".venv-tex" / "Scripts" / "python.exe"
        from forge3d.texturing.desktop_texturing import is_mvadapter_ready

        ai_tex_ready, ai_tex_why = is_mvadapter_ready(
            Path(self.settings.models_dir) if self.settings.models_dir else None,
            tex_py if tex_py.exists() else None,
        )
        if not ai_tex_ready:
            self.chk_ai_tex.setToolTip(f"AI texturing unavailable ({ai_tex_why}); deterministic projection bake used.")
            self.chk_ai_tex.setText(f"Local AI Texturing ({ai_tex_why})")
            self.chk_ai_tex.setEnabled(False)
            self.chk_ai_tex.setChecked(False)
        else:
            self.chk_ai_tex.setToolTip("Runs offline 6-view MV-Adapter IG2MV SDXL via isolated .venv-tex.")
            self.chk_ai_tex.setChecked(True)
        self.chk_godot = QCheckBox("Verify Clean Godot 4.7.2 Import")
        self.chk_godot.setChecked(True)
        for cb in (
            self.chk_repair,
            self.chk_optimize,
            self.chk_facial,
            self.chk_extremities,
            self.chk_bake,
            self.chk_ai_tex,
            self.chk_godot,
        ):
            ov.addWidget(cb)
        v.addWidget(opt_grp)

        # --- Actions ---
        act_row = QHBoxLayout()
        self.run_btn = QPushButton("Run End-to-End Workflow")
        self.run_btn.setObjectName("primaryBtn")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._on_run)
        self.cancel_btn.clicked.connect(self.cancel_workflow_requested.emit)
        act_row.addWidget(self.run_btn, 1)
        act_row.addWidget(self.cancel_btn)
        v.addLayout(act_row)

        self.resume_btn = QPushButton("Resume Last Run")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self._on_resume)
        v.addWidget(self.resume_btn)

        self.status_lbl = QLabel("Idle — open a project to run workflow.")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("font-weight: 600;")
        v.addWidget(self.status_lbl)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        v.addWidget(self.progress)

        self.mem_lbl = QLabel("VRAM: — | Commit Free: —")
        self.mem_lbl.setObjectName("muted")
        self.mem_lbl.setWordWrap(True)
        v.addWidget(self.mem_lbl)

        self.workers_lbl = QLabel("Workers: checking…")
        self.workers_lbl.setObjectName("muted")
        self.workers_lbl.setWordWrap(True)
        v.addWidget(self.workers_lbl)

        self.stage_list = QListWidget()
        self.stage_list.setMaximumHeight(168)
        for _sid, lbl in WORKFLOW_STAGE_ORDER:
            self.stage_list.addItem(f"[ ] {lbl}")
        v.addWidget(self.stage_list)

        # --- Inspection & Export ---
        insp_grp = QGroupBox("Inspect & Export")
        iv = QVBoxLayout(insp_grp)
        note = QLabel(
            "Note: Forge3D's inline OpenGL viewport currently shows geometry/clay preview "
            "(full PBR shader arrives in R7). Use Godot 4.7.2 or Live Blender for complete PBR & animation inspection."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        iv.addWidget(note)

        row_i1 = QHBoxLayout()
        self.btn_view = QPushButton("Load in Viewport")
        self.btn_godot = QPushButton("Inspect in Godot 4.7.2")
        self.btn_view.clicked.connect(lambda: self._emit_glb(self.load_in_viewport_requested))
        self.btn_godot.clicked.connect(lambda: self._emit_glb(self.inspect_in_godot_requested))
        row_i1.addWidget(self.btn_view)
        row_i1.addWidget(self.btn_godot)
        iv.addLayout(row_i1)

        row_i2 = QHBoxLayout()
        self.btn_blender = QPushButton("Open in Live Blender")
        self.btn_exports = QPushButton("Open Exports Folder")
        self.btn_blender.clicked.connect(self._on_open_blender)
        self.btn_exports.clicked.connect(self.open_exports_requested.emit)
        row_i2.addWidget(self.btn_blender)
        row_i2.addWidget(self.btn_exports)
        iv.addLayout(row_i2)
        v.addWidget(insp_grp)

        v.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll)

        self._update_bio_controls()
        self.refresh_memory_label()
        self.refresh_worker_readiness()
        self._update_output_buttons()

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        if project is not None:
            self.name_edit.setText(project.metadata.name.replace(" ", "_"))
            idx = self.cat_combo.findData(project.metadata.asset_category)
            if idx >= 0:
                self.cat_combo.setCurrentIndex(idx)
            self._latest_manifest = find_latest_workflow_manifest(project)
            if self._latest_manifest is not None:
                self.apply_manifest(self._latest_manifest)
                self.resume_btn.setEnabled(not self._latest_manifest.completed)
                if self._latest_manifest.final_exported_glb:
                    self._last_output_glb = self._latest_manifest.final_exported_glb
                if self._latest_manifest.editable_blend:
                    self._last_output_blend = self._latest_manifest.editable_blend
            else:
                self.resume_btn.setEnabled(False)
                self._last_output_glb = (
                    str(project.root_dir / project.metadata.active_model_rel_path)
                    if project.metadata.active_model_rel_path
                    else ""
                )
        else:
            self._latest_manifest = None
            self.resume_btn.setEnabled(False)
            self._last_output_glb = ""
            self._last_output_blend = ""
        self._update_bio_controls()
        self.refresh_worker_readiness()
        self._update_output_buttons()

    def set_running(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.resume_btn.setEnabled(
            (not running) and (self._latest_manifest is not None) and (not self._latest_manifest.completed)
        )
        self.cancel_btn.setEnabled(running)

    def update_hardware_telemetry(self, snap: HardwareSnapshot) -> None:
        """Fast non-blocking GUI update reusing HardwareMonitor snapshot + ctypes commit query."""
        c_used, c_limit, c_free = query_windows_commit_mb()
        v_txt = f"{snap.vram_free_mb:.0f}/{snap.vram_total_mb:.0f} MiB free" if snap.gpu_available and snap.vram_total_mb > 0 else "N/A"
        c_txt = f"{c_free:.0f}/{c_limit:.0f} MiB free" if c_limit > 0 else "N/A"
        self.mem_lbl.setText(f"VRAM: {v_txt}  |  Commit: {c_txt}")

    def refresh_memory_label(self) -> None:
        snap = capture_memory_telemetry()
        v_txt = f"{snap.gpu_vram_free_mb:.0f}/{snap.gpu_vram_total_mb:.0f} MiB free" if snap.gpu_vram_total_mb > 0 else "N/A"
        c_txt = f"{snap.commit_free_mb:.0f}/{snap.commit_limit_mb:.0f} MiB free" if snap.commit_limit_mb > 0 else "N/A"
        self.mem_lbl.setText(f"VRAM: {v_txt}  |  Commit: {c_txt}")

    def refresh_worker_readiness(self) -> None:
        from forge3d.blender.detector import detect_blender_installations
        from forge3d.models.manager import ModelManagerService
        from forge3d.texturing.desktop_texturing import is_mvadapter_ready

        bl_ok = bool(self.settings.blender_executable and Path(self.settings.blender_executable).exists())
        if not bl_ok:
            bl_ok = bool(detect_blender_installations())
        ai_py = self.settings.resolve_ai_worker_python()
        ai_ok = ai_py.exists()
        model_ok = False
        model_name = "Hunyuan3D-2mv"
        if self.settings.models_dir and Path(self.settings.models_dir).exists():
            try:
                inst = [m for m in ModelManagerService(Path(self.settings.models_dir)).list_models() if m.installable_in_phase2 and m.installed]
                if inst:
                    model_ok = True
                    model_name = inst[0].display_name
            except Exception:
                pass
        tex_py = Path(__file__).resolve().parents[4] / ".venv-tex" / "Scripts" / "python.exe"
        tex_ok, tex_why = is_mvadapter_ready(
            Path(self.settings.models_dir) if self.settings.models_dir else None,
            tex_py if tex_py.exists() else None,
        )
        bl_txt = "Blender 5.2 ✓" if bl_ok else "Blender missing (Settings)"
        if ai_ok and model_ok:
            ai_txt = f".venv-ai + {model_name} ✓"
        elif not ai_ok:
            ai_txt = ".venv-ai missing (setup_ai_venv.ps1)"
        else:
            ai_txt = f"{model_name} missing (Model Manager)"
        tex_txt = ".venv-tex + MV-Adapter ✓" if tex_ok else f"AI Tex: {tex_why}"
        self.workers_lbl.setText(f"Workers (auto-started): {bl_txt} | {ai_txt} | {tex_txt}")

    def apply_manifest(self, manifest: AssetWorkflowManifest, progress_frac: float | None = None) -> None:
        self._latest_manifest = manifest
        if manifest.final_exported_glb:
            self._last_output_glb = manifest.final_exported_glb
        if manifest.editable_blend:
            self._last_output_blend = manifest.editable_blend
        self.stage_list.clear()
        glyphs = {"pending": "[ ]", "running": "[~]", "done": "[✓]", "skipped": "[-]", "failed": "[✗]", "cancelled": "[!]"}
        for st in manifest.stages:
            msg_part = f" — {st.message}" if st.message else ""
            item = QListWidgetItem(f"{glyphs.get(st.status, '[ ]')} {st.label}{msg_part}")
            if st.status == "done":
                item.setForeground(Qt.GlobalColor.green)
            elif st.status == "failed":
                item.setForeground(Qt.GlobalColor.red)
            elif st.status == "running":
                item.setForeground(Qt.GlobalColor.cyan)
            elif st.status == "skipped":
                item.setForeground(Qt.GlobalColor.gray)
            self.stage_list.addItem(item)
        if progress_frac is not None:
            self.progress.setValue(int(max(0, min(100, round(progress_frac * 100.0)))))
        if manifest.completed:
            self.status_lbl.setText(f"Completed: {Path(manifest.final_exported_glb).name}")
            self.status_lbl.setStyleSheet(f"font-weight: 600; color: {ACCENT_EMERALD};")
        elif manifest.error_message:
            self.status_lbl.setText(f"Stopped: {manifest.error_message}")
            self.status_lbl.setStyleSheet(f"font-weight: 600; color: {ERR_CRIMSON};")
        self.resume_btn.setEnabled(not manifest.completed)
        self.refresh_memory_label()
        self._update_output_buttons()

    def set_status_message(self, msg: str, frac: float) -> None:
        self.status_lbl.setText(msg)
        self.status_lbl.setStyleSheet(f"font-weight: 600; color: {ACCENT_TEAL};")
        self.progress.setValue(int(max(0, min(100, round(frac * 100.0)))))

    def _update_bio_controls(self) -> None:
        cat = self.cat_combo.currentData()
        is_bio = cat not in _NON_BIO_CATEGORIES
        self.species_combo.setEnabled(is_bio)
        self.chk_facial.setEnabled(is_bio)
        self.chk_extremities.setEnabled(is_bio)
        if not is_bio:
            self.chk_facial.setChecked(False)
            self.chk_extremities.setChecked(False)

    def _update_output_buttons(self) -> None:
        has_glb = bool(self._last_output_glb) and Path(self._last_output_glb).exists()
        self.btn_view.setEnabled(has_glb)
        self.btn_godot.setEnabled(has_glb)
        self.btn_blender.setEnabled(has_glb or (bool(self._last_output_blend) and Path(self._last_output_blend).exists()))
        self.btn_exports.setEnabled(self._project is not None)

    def _on_browse_mesh(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Select Existing Mesh", "", "3D Meshes (*.glb *.gltf *.obj)")
        if p:
            self.mesh_path_edit.setText(p)

    def _on_run(self) -> None:
        cat = self.cat_combo.currentData() or AssetCategory.CUSTOM
        cfg = AssetWorkflowConfig(
            asset_name=self.name_edit.text().strip() or "ForgeAsset",
            asset_category=cat,
            art_style=str(self.style_combo.currentData() or "stylized_realistic"),
            species_hint=str(self.species_combo.currentData() or "auto"),
            quality_preset=self.preset_combo.currentData() or GenerationQualityPreset.BALANCED,
            seed=int(self.seed_spin.value()),
            reuse_existing_mesh_path=self.mesh_path_edit.text().strip(),
            target_triangles=int(self.tri_spin.value()),
            texture_resolution=int(self.tex_res_combo.currentData() or 2048),  # type: ignore[arg-type]
            enable_safe_repair=self.chk_repair.isChecked(),
            enable_optimize_and_uv=self.chk_optimize.isChecked(),
            enable_facial_anatomy=self.chk_facial.isChecked(),
            enable_extremities=self.chk_extremities.isChecked(),
            enable_bake_and_texture=self.chk_bake.isChecked(),
            enable_ai_texturing=self.chk_ai_tex.isChecked() and self.chk_ai_tex.isEnabled(),
            enable_godot_verify=self.chk_godot.isChecked(),
        )
        self.run_workflow_requested.emit(cfg)

    def _on_resume(self) -> None:
        if self._latest_manifest is not None:
            self.resume_workflow_requested.emit(self._latest_manifest)

    def _emit_glb(self, sig) -> None:
        if self._last_output_glb and Path(self._last_output_glb).exists():
            sig.emit(self._last_output_glb)

    def _on_open_blender(self) -> None:
        target = self._last_output_blend if (self._last_output_blend and Path(self._last_output_blend).exists()) else self._last_output_glb
        if target and Path(target).exists():
            self.open_in_blender_requested.emit(target)
