"""End-to-End Forge3D Asset Generation & Inspection Workflow Panel (`Pipeline` tab).

Wires genuine existing production services (AssetWorkflowRunner) directly into the desktop
UI with stage-level progress, cancellation, safe retry/resume, live VRAM + Windows commit
telemetry, and one-click Godot 4.7.2 / Live Blender / Exports inspection.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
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
from forge3d.generation.schemas import QUALITY_PRESETS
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


class InspectionSheetDialog(QDialog):
    """Preview dialog for generated 3x3 Godot inspection sheet with Save As & Copy to Clipboard."""

    def __init__(self, sheet_path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.sheet_path = Path(sheet_path).resolve()
        self.setWindowTitle(f"Inspection Sheet — {self.sheet_path.name}")
        self.resize(980, 920)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self._qimage = QImage(str(self.sheet_path))
        self.preview_lbl = QLabel()
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if not self._qimage.isNull():
            pm = QPixmap.fromImage(self._qimage).scaled(
                940, 820, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.preview_lbl.setPixmap(pm)
        else:
            self.preview_lbl.setText(f"Could not preview image: {self.sheet_path}")
        lay.addWidget(self.preview_lbl, 1)

        btn_row = QHBoxLayout()
        self.btn_copy = QPushButton("Copy to Clipboard")
        self.btn_save = QPushButton("Save As…")
        self.btn_folder = QPushButton("Open Folder")
        self.btn_close = QPushButton("Close")
        self.btn_copy.clicked.connect(self._on_copy)
        self.btn_save.clicked.connect(self._on_save)
        self.btn_folder.clicked.connect(self._on_open_folder)
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_copy)
        btn_row.addWidget(self.btn_save)
        btn_row.addWidget(self.btn_folder)
        btn_row.addStretch(1)
        self.status_lbl = QLabel(str(self.sheet_path.name))
        self.status_lbl.setObjectName("muted")
        btn_row.addWidget(self.status_lbl)
        btn_row.addWidget(self.btn_close)
        lay.addLayout(btn_row)

    def copy_to_clipboard(self) -> bool:
        if self._qimage.isNull():
            return False
        cb = QApplication.clipboard()
        if cb is None:
            return False
        cb.setImage(self._qimage)
        return True

    def _on_copy(self) -> None:
        if self.copy_to_clipboard():
            self.status_lbl.setText("Copied to clipboard!")
        else:
            self.status_lbl.setText("Clipboard copy failed.")

    def _on_save(self) -> None:
        import shutil

        dst, _ = QFileDialog.getSaveFileName(
            self, "Save Inspection Sheet", str(self.sheet_path), "PNG Image (*.png)"
        )
        if dst:
            shutil.copy2(self.sheet_path, dst)
            self.status_lbl.setText(f"Saved: {Path(dst).name}")

    def _on_open_folder(self) -> None:
        import os

        if hasattr(os, "startfile"):
            os.startfile(str(self.sheet_path.parent))  # type: ignore[attr-defined]


class WorkflowPanel(QWidget):
    """Unified vertical-slice desktop workflow panel running strictly via BackgroundTaskWorker."""

    run_workflow_requested = Signal(object)     # AssetWorkflowConfig
    resume_workflow_requested = Signal(object)  # AssetWorkflowManifest
    cancel_workflow_requested = Signal()
    load_in_viewport_requested = Signal(str)    # glb path
    inspect_in_godot_requested = Signal(str)    # glb path
    generate_inspection_sheet_requested = Signal(str)  # glb path
    open_in_blender_requested = Signal(str)     # blend or glb path
    open_exports_requested = Signal()
    open_components_tab_requested = Signal()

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

        self.gen_mode_combo = QComboBox()
        self.gen_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.gen_mode_combo.addItem("Standard (Single Mesh)", "standard")
        self.gen_mode_combo.addItem("Autonomous Component-First (Full Hierarchical Assembly)", "autonomous_component_first")
        self.gen_mode_combo.addItem("Fidelity Hybrid (Preserve Detail + Modular)", "hybrid")
        self.gen_mode_combo.addItem("Draft Modular (Fast Primitive Prototype)", "draft_modular")
        self.gen_mode_combo.addItem("Detailed Modular (Full Independent Separation)", "modular")
        self.gen_mode_combo.setToolTip(
            "Autonomous Component-First analyzes references locally (Qwen3-VL-8B + 3D CV), segments hole-preserving "
            "component masks, decomposes nested subcomponents, builds clean empty parent structures, and assembles "
            "instanced, editable, mechanically validated parts with harmonized 2K PBR."
        )
        f.addRow("Gen Mode:", self.gen_mode_combo)

        self.detail_combo = QComboBox()
        self.detail_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.detail_combo.addItem("Basic (Major Masses)", "basic")
        self.detail_combo.addItem("Functional (Moving & Gameplay Parts)", "functional")
        self.detail_combo.addItem("Detailed (Spokes, Rivets, Sub-Parts)", "detailed")
        self.detail_combo.addItem("Maximum (Full Micro-Assembly)", "maximum")
        self.detail_combo.setCurrentIndex(2)
        f.addRow("Construction Detail:", self.detail_combo)

        self.priority_combo = QComboBox()
        self.priority_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.priority_combo.addItem("Balanced", "balanced")
        self.priority_combo.addItem("Visual Fidelity", "visual_fidelity")
        self.priority_combo.addItem("Strict Triangle Budget", "strict_budget")
        f.addRow("Quality Priority:", self.priority_combo)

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
        self.preset_combo.addItem("Draft (25 steps, 256³)", GenerationQualityPreset.DRAFT)
        self.preset_combo.addItem("Standard (30 steps, 380³)", GenerationQualityPreset.STANDARD)
        self.preset_combo.addItem("High (50 steps, 512³)", GenerationQualityPreset.HIGH)
        self.preset_combo.addItem("Maximum (75 steps, 640³)", GenerationQualityPreset.MAXIMUM)
        self.preset_combo.addItem("Custom", GenerationQualityPreset.CUSTOM)
        self.preset_combo.setCurrentIndex(1)
        self._updating_preset = False
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        f.addRow("Gen Quality:", self.preset_combo)

        self.adv_toggle_chk = QCheckBox("Show Advanced Generation Settings")
        self.adv_toggle_chk.setChecked(False)
        f.addRow(self.adv_toggle_chk)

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
        f.addRow("Game Tri Budget:", self.tri_spin)

        self.tex_res_combo = QComboBox()
        for r in (1024, 2048, 4096):
            self.tex_res_combo.addItem(f"{r} × {r}", r)
        self.tex_res_combo.setCurrentIndex(1)
        f.addRow("Texture Res:", self.tex_res_combo)
        v.addWidget(cfg_grp)

        # --- Advanced Generation Settings (collapsible) ---
        self.adv_grp = QGroupBox("Advanced Generation Settings")
        af = QFormLayout(self.adv_grp)
        af.setSpacing(5)
        af.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.adv_steps_spin = QSpinBox()
        self.adv_steps_spin.setRange(5, 120)
        self.adv_steps_spin.setValue(int(QUALITY_PRESETS[GenerationQualityPreset.STANDARD]["num_inference_steps"]))
        self.adv_steps_spin.valueChanged.connect(self._mark_preset_custom)
        af.addRow("Inference Steps:", self.adv_steps_spin)

        self.adv_octree_spin = QSpinBox()
        self.adv_octree_spin.setRange(128, 768)
        self.adv_octree_spin.setSingleStep(32)
        self.adv_octree_spin.setValue(int(QUALITY_PRESETS[GenerationQualityPreset.STANDARD]["octree_resolution"]))
        self.adv_octree_spin.valueChanged.connect(self._mark_preset_custom)
        af.addRow("Octree Resolution:", self.adv_octree_spin)

        self.adv_cfg_spin = QDoubleSpinBox()
        self.adv_cfg_spin.setRange(1.0, 15.0)
        self.adv_cfg_spin.setSingleStep(0.5)
        self.adv_cfg_spin.setValue(float(QUALITY_PRESETS[GenerationQualityPreset.STANDARD]["guidance_scale"]))
        self.adv_cfg_spin.valueChanged.connect(self._mark_preset_custom)
        af.addRow("Guidance Scale:", self.adv_cfg_spin)

        self.adv_cand_combo = QComboBox()
        for nc in (1, 3, 5):
            self.adv_cand_combo.addItem(f"{nc} candidate{'s' if nc > 1 else ''}", nc)
        af.addRow("Candidates:", self.adv_cand_combo)

        self.adv_keep_cands_chk = QCheckBox("Keep all candidates for comparison")
        self.adv_keep_cands_chk.setChecked(True)
        af.addRow(self.adv_keep_cands_chk)

        self.adv_input_res_combo = QComboBox()
        for ir in (512, 768, 1024):
            self.adv_input_res_combo.addItem(f"{ir} × {ir}", ir)
        af.addRow("Input Prep Res:", self.adv_input_res_combo)

        self.adv_bg_mode_combo = QComboBox()
        self.adv_bg_mode_combo.addItem("Auto (alpha / GrabCut)", "auto")
        self.adv_bg_mode_combo.addItem("Preserve Alpha", "preserve_alpha")
        self.adv_bg_mode_combo.addItem("Force GrabCut", "grabcut")
        af.addRow("Background Mode:", self.adv_bg_mode_combo)

        self.adv_flashvdm_chk = QCheckBox("Use FlashVDM volume decoder")
        self.adv_flashvdm_chk.setChecked(False)
        af.addRow(self.adv_flashvdm_chk)

        self.adv_source_tri_spin = QSpinBox()
        self.adv_source_tri_spin.setRange(0, 2000000)
        self.adv_source_tri_spin.setSingleStep(50000)
        self.adv_source_tri_spin.setSpecialValueText("Full Raw Source")
        self.adv_source_tri_spin.setValue(0)
        af.addRow("Source Tri Cap:", self.adv_source_tri_spin)

        self.adv_mv_steps_spin = QSpinBox()
        self.adv_mv_steps_spin.setRange(10, 50)
        self.adv_mv_steps_spin.setValue(25)
        af.addRow("MV-Adapter Steps:", self.adv_mv_steps_spin)

        self.adv_export_highres_chk = QCheckBox("Export high-res source GLB")
        self.adv_export_highres_chk.setChecked(True)
        af.addRow(self.adv_export_highres_chk)

        self.adv_gen_lods_chk = QCheckBox("Generate LOD0 / LOD1 / LOD2")
        self.adv_gen_lods_chk.setChecked(False)
        af.addRow(self.adv_gen_lods_chk)

        self.adv_marigold_delight_chk = QCheckBox("Marigold albedo delighting")
        self.adv_marigold_delight_chk.setChecked(False)
        af.addRow(self.adv_marigold_delight_chk)

        self.adv_marigold_app_chk = QCheckBox("Marigold appearance PBR")
        self.adv_marigold_app_chk.setChecked(False)
        af.addRow(self.adv_marigold_app_chk)

        self.adv_grp.setVisible(False)
        self.adv_toggle_chk.toggled.connect(self.adv_grp.setVisible)
        v.addWidget(self.adv_grp)

        # --- Optional Stages ---
        opt_grp = QGroupBox("Pipeline Stages")
        ov = QVBoxLayout(opt_grp)
        ov.setSpacing(4)
        self.chk_repair = QCheckBox("Safe Boundary Repair (preserves intentional openings)")
        self.chk_repair.setChecked(True)
        self.chk_preserve_orig = QCheckBox("Preserve Original Geometry & 2K/4K Materials (Modular)")
        self.chk_preserve_orig.setChecked(True)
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
        self.chk_vlm_understand = QCheckBox("Auto Object Understanding (Local Qwen3-VL-8B)")
        self.chk_vlm_understand.setChecked(True)
        self.chk_seg_masks = QCheckBox("Semantic Segmentation & Component Mask Prep")
        self.chk_seg_masks.setChecked(True)
        self.chk_mat_harm = QCheckBox("Assembly-Wide Material Harmonization")
        self.chk_mat_harm.setChecked(True)
        self.chk_comp_reuse = QCheckBox("Instanced Component Reuse (Spokes/Rivets)")
        self.chk_comp_reuse.setChecked(True)
        self.chk_articulation = QCheckBox("Articulation Pivots & Sockets")
        self.chk_articulation.setChecked(True)
        self.chk_destruction = QCheckBox("Optional Destruction Readiness Metadata")
        self.chk_destruction.setChecked(False)
        for cb in (
            self.chk_repair,
            self.chk_preserve_orig,
            self.chk_optimize,
            self.chk_vlm_understand,
            self.chk_seg_masks,
            self.chk_mat_harm,
            self.chk_comp_reuse,
            self.chk_articulation,
            self.chk_destruction,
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

        self.qc_summary_lbl = QLabel("Refs & QC: —")
        self.qc_summary_lbl.setObjectName("muted")
        self.qc_summary_lbl.setWordWrap(True)
        v.addWidget(self.qc_summary_lbl)

        # --- Inspection & Export ---
        insp_grp = QGroupBox("Inspect & Export")
        iv = QVBoxLayout(insp_grp)
        note = QLabel(
            "Forge3D's inline OpenGL 3.3 Core viewport renders textured PBR GLB materials, "
            "component isolation, highlights, pivots, and live exploded previews. Use Godot 4.7.2 or Live Blender for full game/Cycles checks."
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

        self.btn_sheet = QPushButton("Generate Inspection Sheet (3×3 PNG)")
        self.btn_sheet.setToolTip(
            "Captures Front, Back, Left, Right, Top, Bottom, Front 3/4, Rear 3/4 & Close-Up in Godot 4.7.2."
        )
        self.btn_sheet.clicked.connect(lambda: self._emit_glb(self.generate_inspection_sheet_requested))
        iv.addWidget(self.btn_sheet)

        row_i2 = QHBoxLayout()
        self.btn_blender = QPushButton("Open in Live Blender")
        self.btn_exports = QPushButton("Open Exports Folder")
        self.btn_blender.clicked.connect(self._on_open_blender)
        self.btn_exports.clicked.connect(self.open_exports_requested.emit)
        row_i2.addWidget(self.btn_blender)
        row_i2.addWidget(self.btn_exports)
        iv.addLayout(row_i2)

        self.btn_open_components = QPushButton("Open in Components Tab")
        self.btn_open_components.setToolTip("Inspect hierarchy, exploded view, articulation & reusable library options.")
        self.btn_open_components.clicked.connect(self.open_components_tab_requested.emit)
        iv.addWidget(self.btn_open_components)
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
        self._update_qc_summary(manifest)
        self.resume_btn.setEnabled(not manifest.completed)
        self.refresh_memory_label()
        self._update_output_buttons()

    def _update_qc_summary(self, manifest: AssetWorkflowManifest) -> None:
        ru = manifest.reference_utilization or {}
        qc = manifest.texture_quality_report or {}
        if not ru and not qc:
            self.qc_summary_lbl.setText("Refs & QC: —")
            self.qc_summary_lbl.setStyleSheet("")
            return
        proj_v = list(ru.get("projected_user_views") or [])
        supp_v = list(ru.get("supplied_views") or [])
        unused_v = list(ru.get("unused_views") or [])
        warns = list(qc.get("warnings") or [])
        fixes = list(qc.get("auto_corrections") or [])
        r_mean = qc.get("roughness_mean")
        m_hi = qc.get("metallic_high_pct")
        parts = [f"Refs projected: {len(proj_v)}/{len(supp_v)} ({', '.join(proj_v) or 'none'})"]
        if unused_v:
            parts.append(f"unused: {len(unused_v)}")
        if r_mean is not None and m_hi is not None:
            parts.append(f"R mean={r_mean:.2f}, M>0.5={m_hi:.1f}%")
        if fixes:
            parts.append(f"{len(fixes)} auto-fix")
        if warns:
            parts.append(f"{len(warns)} QC warning(s)")
            self.qc_summary_lbl.setStyleSheet(f"color: {WARN_AMBER};")
        else:
            parts.append("QC OK")
            self.qc_summary_lbl.setStyleSheet(f"color: {ACCENT_EMERALD};")
        mv = manifest.modular_verification or {}
        fv = manifest.fidelity_validation or {}
        if mv:
            parts.append(
                f"Modular: {mv.get('mesh_node_count', 0)} parts, {mv.get('material_count', 0)} mats, "
                f"ok={mv.get('ok', False)}"
            )
            if fv:
                parts.append(
                    f"Fidelity: {fv.get('status', '?')} ({fv.get('geometry_retention_pct', 0.0):.0f}% orig retained)"
                )
        elif (manifest.modular_assembly_summary or {}).get("skipped_modular"):
            parts.append("Modular: kept Standard")
        self.qc_summary_lbl.setText(" | ".join(parts))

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
        self.btn_sheet.setEnabled(has_glb)
        self.btn_blender.setEnabled(has_glb or (bool(self._last_output_blend) and Path(self._last_output_blend).exists()))
        self.btn_exports.setEnabled(self._project is not None)

    def _on_browse_mesh(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Select Existing Mesh", "", "3D Meshes (*.glb *.gltf *.obj)")
        if p:
            self.mesh_path_edit.setText(p)

    def _on_preset_changed(self) -> None:
        preset = self.preset_combo.currentData()
        if preset not in QUALITY_PRESETS:
            return
        cfg = QUALITY_PRESETS[preset]
        self._updating_preset = True
        try:
            self.adv_steps_spin.setValue(int(cfg["num_inference_steps"]))
            self.adv_octree_spin.setValue(int(cfg["octree_resolution"]))
            self.adv_cfg_spin.setValue(float(cfg["guidance_scale"]))
        finally:
            self._updating_preset = False

    def _mark_preset_custom(self) -> None:
        if not self._updating_preset:
            idx = self.preset_combo.findData(GenerationQualityPreset.CUSTOM)
            if idx >= 0:
                self.preset_combo.blockSignals(True)
                self.preset_combo.setCurrentIndex(idx)
                self.preset_combo.blockSignals(False)

    def _on_run(self) -> None:
        cat = self.cat_combo.currentData() or AssetCategory.CUSTOM
        preset = self.preset_combo.currentData() or GenerationQualityPreset.STANDARD
        cfg = AssetWorkflowConfig(
            asset_name=self.name_edit.text().strip() or "ForgeAsset",
            asset_category=cat,
            generation_mode=str(self.gen_mode_combo.currentData() or "standard"),  # type: ignore[arg-type]
            construction_detail=str(self.detail_combo.currentData() or "detailed"),  # type: ignore[arg-type]
            quality_priority=str(self.priority_combo.currentData() or "balanced"),  # type: ignore[arg-type]
            enable_vlm_understanding=self.chk_vlm_understand.isChecked(),
            enable_semantic_segmentation=self.chk_seg_masks.isChecked(),
            enable_material_harmonization=self.chk_mat_harm.isChecked(),
            enable_component_reuse=self.chk_comp_reuse.isChecked(),
            enable_articulation=self.chk_articulation.isChecked(),
            enable_destruction_readiness=self.chk_destruction.isChecked(),
            preserve_original_geometry=self.chk_preserve_orig.isChecked(),
            art_style=str(self.style_combo.currentData() or "stylized_realistic"),
            species_hint=str(self.species_combo.currentData() or "auto"),
            quality_preset=preset,
            num_inference_steps=int(self.adv_steps_spin.value()),
            octree_resolution=int(self.adv_octree_spin.value()),
            guidance_scale=float(self.adv_cfg_spin.value()),
            input_resolution=int(self.adv_input_res_combo.currentData() or 512),
            candidate_count=int(self.adv_cand_combo.currentData() or 1),
            keep_all_candidates=self.adv_keep_cands_chk.isChecked(),
            use_flashvdm_decoder=self.adv_flashvdm_chk.isChecked(),
            background_mode=str(self.adv_bg_mode_combo.currentData() or "auto"),  # type: ignore[arg-type]
            source_triangle_budget=int(self.adv_source_tri_spin.value()),
            mvadapter_steps=int(self.adv_mv_steps_spin.value()),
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
            enable_marigold_delight=self.adv_marigold_delight_chk.isChecked(),
            enable_marigold_appearance=self.adv_marigold_app_chk.isChecked(),
            export_source_highres=self.adv_export_highres_chk.isChecked(),
            generate_lods=self.adv_gen_lods_chk.isChecked(),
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
