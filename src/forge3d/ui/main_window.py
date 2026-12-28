"""Primary Forge3D desktop MainWindow orchestrating UI, Blender bridge, jobs, and telemetry."""

from __future__ import annotations

import base64
import logging
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QByteArray, QObject, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from forge3d import __app_name__, __version__
from forge3d.blender.bridge import BlenderBridge, POTION_STEP_NAMES, ProgressiveJobWorker
from forge3d.blender.detector import detect_blender_installations
from forge3d.components import (
    AssemblyBlenderSyncManager,
    AssemblyGraph,
    AssemblyService,
    CandidatePrepSpec,
    ComponentGenerationParams,
    ComponentWorkspaceManager,
    FitPreviewRecord,
    FitTransformSpec,
    RegionCutSpec,
    RegionalGenerationWorker,
    assign_dedicated_component_references,
    auto_crop_component_references,
    blender_aabb_to_gltf,
    build_cut_spec_gizmo_lines,
    clear_component_references,
    gltf_point_to_blender,
    infer_slot_map_from_paths,
    replace_component_reference,
    resolve_project_path,
    verify_modular_glb_export,
)
from forge3d.config.logging_setup import get_ui_log_handler
from forge3d.config.settings import AppSettings
from forge3d.core.models import (
    AssetCategory,
    BlenderMode,
    CheckpointRecord,
    ExportRecord,
    GenerationRecord,
    HardwareSnapshot,
    JobRecord,
    MeshStats,
    OperationRecord,
    ProcessingMode,
)
from forge3d.diagnostics.watchdog import GuiResponsivenessWatchdog
from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
from forge3d.generation.job_runner import GenerationJobWorker
from forge3d.generation.schemas import CandidateResult, GenerationJobResult, GenerationParams
from forge3d.generation.validator import create_optional_cleaned_copy
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.hardware.monitor import HardwareMonitor
from forge3d.inspection.job_runner import InspectionJobWorker
from forge3d.inspection.schemas import AssetRegion, InspectionFinding, InspectionReport
from forge3d.inspection.storage import save_inspection_report
from forge3d.models.manager import ModelManagerService
from forge3d.project.exporter import resolve_safe_export_path
from forge3d.project.manager import ProjectManager
from forge3d.project.recovery import apply_project_recovery, scan_project_for_recovery
from forge3d.refinement.blender_sync import RefinedBlenderSyncManager
from forge3d.refinement.schemas import ApprovalMode
from forge3d.refinement.session import (
    InteractiveRefinementSession,
    InteractiveSessionConfig,
    ProposalViewItem,
    RepairPreviewResult,
    SessionProgressSnapshot,
)
from forge3d.refinement.session_worker import RefinementSessionWorker
from forge3d.refinement.worker_pool import ManagedRenderWorker
from forge3d.ui.async_tasks import BackgroundTaskWorker
from forge3d.ui.pages.asset_library_page import AssetLibraryPage
from forge3d.ui.pages.blender_page import BlenderPage
from forge3d.ui.pages.diagnostics_page import DiagnosticsPage
from forge3d.ui.pages.model_manager_page import ModelManagerPage
from forge3d.ui.pages.queue_page import QueuePage
from forge3d.ui.pages.settings_page import SettingsPage
from forge3d.ui.widgets.approval_dialog import (
    ProtectedRegionDialog,
    RepairApprovalDialog,
    SyncConflictDialog,
)
from forge3d.ui.widgets.bottom_panel import BottomPanel
from forge3d.ui.widgets.control_bar import ControlBar
from forge3d.ui.widgets.left_panel import LeftPanel
from forge3d.ui.widgets.regional_dialog import RegionalInspectionDialog
from forge3d.ui.widgets.right_panel import RightPanel
from forge3d.ui.widgets.studio_preview_dialog import BlenderStudioPreviewDialog
from forge3d.ui.widgets.viewport_panel import ViewportPanel
from forge3d.vision.backends.external_openai_backend import ExternalOpenAIVisionBackend
from forge3d.vision.backends.llamacpp_backend import LlamaCppVisionBackend
from forge3d.vision.backends.transformers_backend import TransformersVisionBackend
from forge3d.vision.inspector import VisionInspector

logger = logging.getLogger(__name__)


def _blender_aabb_to_gltf(bmin: list[float], bmax: list[float]) -> tuple[list[float], list[float]]:
    """Convert Blender Z-up AABB to glTF Y-up AABB for viewport overlay rendering."""
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    return [min(x0, x1), min(z0, z1), min(-y1, -y0)], [max(x0, x1), max(z0, z1), max(-y1, -y0)]


def _gltf_aabb_to_blender(bmin: list[float], bmax: list[float]) -> tuple[list[float], list[float]]:
    """Convert glTF Y-up AABB from viewport/finding into Blender Z-up AABB."""
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    return [min(x0, x1), min(-z1, -z0), min(y0, y1)], [max(x0, x1), max(-z1, -z0), max(y0, y1)]


class _QtLogRelay(QObject):
    """Marshals background-thread log entries onto the Qt main thread."""

    log_emitted = Signal(str, str, str)


class NewProjectDialog(QDialog):
    def __init__(self, default_parent_dir: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Forge3D Project")
        self.resize(480, 210)
        form = QFormLayout(self)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g., Medieval_Potion_Bottle")

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(default_parent_dir)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(browse)

        self.category_combo = QComboBox()
        for c in AssetCategory:
            self.category_combo.addItem(c.value.replace("_", " ").title(), c)
        prop_idx = self.category_combo.findData(AssetCategory.PROP)
        if prop_idx >= 0:
            self.category_combo.setCurrentIndex(prop_idx)

        self.mode_combo = QComboBox()
        for m in ProcessingMode:
            self.mode_combo.addItem(m.value.title(), m)

        self.desc_edit = QLineEdit()
        self.desc_edit.setPlaceholderText("Optional asset description…")

        form.addRow("Project Name:", self.name_edit)
        form.addRow("Parent Folder:", dir_row)
        form.addRow("Asset Pipeline:", self.category_combo)
        form.addRow("Processing Mode:", self.mode_combo)
        form.addRow("Description:", self.desc_edit)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._validate)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def _browse(self) -> None:
        p = QFileDialog.getExistingDirectory(self, "Select Projects Folder", self.dir_edit.text())
        if p:
            self.dir_edit.setText(p)

    def _validate(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "Missing Name", "Please enter a project name.")
            return
        if not self.dir_edit.text().strip():
            QMessageBox.warning(self, "Missing Folder", "Please select a parent folder.")
            return
        self.accept()


class MainWindow(QMainWindow):
    """Forge3D Studio main desktop window."""

    _workflow_progress_signal = Signal(object, str, float)

    def __init__(self, settings: AppSettings | None = None, start_monitor: bool = True) -> None:
        super().__init__()
        self._workflow_progress_signal.connect(self._on_workflow_progress)
        self._workflow_cancel_event: threading.Event | None = None
        self._workflow_worker: BackgroundTaskWorker | None = None
        self._workflow_job_rec: JobRecord | None = None
        self._workflow_start_monotonic: float = 0.0
        self._workflow_last_frac: float = 0.0
        self._workflow_last_msg: str = ""
        self._workflow_done_stages: int = 0
        self._workflow_elapsed_timer = QTimer(self)
        self._workflow_elapsed_timer.setInterval(500)
        self._workflow_elapsed_timer.timeout.connect(self._on_workflow_elapsed_tick)
        self.settings = settings or AppSettings.load()
        self.bridge = BlenderBridge()
        self.ai_backend = Hunyuan3DLocalBackend(self.settings.resolve_ai_worker_python())
        if self.settings.vision_backend_type == "transformers_vision_local":
            self.vision_backend = TransformersVisionBackend(self.settings.resolve_vision_worker_python())
        elif self.settings.vision_backend_type == "external_openai_local":
            self.vision_backend = ExternalOpenAIVisionBackend(
                endpoint=self.settings.external_vision_endpoint,
                model_name=self.settings.external_vision_model,
            )
        else:
            self.vision_backend = LlamaCppVisionBackend(server_executable=self.settings.llama_server_path)
        self.vision_inspector = VisionInspector(self.vision_backend)
        self.gpu_manager = GpuResourceManager(
            reserve_mb=float(self.settings.gpu_vram_reserve_mb),
            budget_mb=float(self.settings.gpu_vram_budget_mb),
        )
        self.gpu_manager.register_unload_hook("generation", self.ai_backend.unload_model)
        self.gpu_manager.register_unload_hook("vision", self.vision_backend.unload_model)
        self.project: ProjectManager | None = None
        self._worker: ProgressiveJobWorker | None = None
        self._gen_worker: GenerationJobWorker | None = None
        self._reg_gen_worker: RegionalGenerationWorker | None = None
        self._insp_worker: InspectionJobWorker | None = None
        self._refine_worker: RefinementSessionWorker | None = None
        self._component_mgr: ComponentWorkspaceManager | None = None
        self._assembly_service: AssemblyService | None = None
        self._assembly_sync = AssemblyBlenderSyncManager()
        self._assembly_graph: AssemblyGraph | None = None
        self._pending_fit_previews: dict[str, FitPreviewRecord] = {}
        self._pending_seam_previews: dict[str, FitPreviewRecord] = {}
        self._ghost_original_enabled: bool = False
        self._bg_tasks: list[BackgroundTaskWorker] = []
        self.auto_apply_recovery: bool = False
        self._expand_saved_sizes: tuple[list[int], list[int]] | None = None

        self.setWindowTitle(f"{__app_name__} v{__version__} — Local 3D Asset Studio")
        self.resize(1480, 900)
        self.setMinimumSize(1024, 680)

        # Auto-detect Blender on first run
        if not self.settings.blender_executable:
            installs = detect_blender_installations()
            if installs:
                self.settings.blender_executable = installs[0].executable

        # Milestone 4D resource-managed render worker, interactive refine session & Blender sync
        self.render_worker = ManagedRenderWorker(
            blender_executable=self.settings.blender_executable,
            max_rss_mb=float(self.settings.render_worker_max_rss_mb),
            max_jobs=int(self.settings.render_worker_max_jobs),
            idle_timeout_s=float(self.settings.render_worker_idle_timeout_s),
        )
        self.refine_session = InteractiveRefinementSession(
            blender_executable=self.settings.blender_executable,
            render_worker=self.render_worker,
            approval_mode=ApprovalMode(self.settings.refinement_default_approval_mode),
        )
        self.blender_sync = RefinedBlenderSyncManager()

        # GUI responsiveness watchdog (detects >= 2.0s stalls & dumps thread stacks)
        self.watchdog = GuiResponsivenessWatchdog(interval_ms=100, freeze_threshold_s=2.0, parent=self)
        self.watchdog.start()

        self._build_menus()
        self._build_shell()
        self._connect_signals()

        # Thread-safe log relay
        self._log_relay = _QtLogRelay(self)
        self._log_relay.log_emitted.connect(self.bottom_panel.append_log)
        self._log_cb = lambda ts, lvl, msg: self._log_relay.log_emitted.emit(ts, lvl, msg)
        get_ui_log_handler().subscribe(self._log_cb)

        # Hardware & VRAM monitor
        self._hw_monitor: HardwareMonitor | None = None
        if start_monitor:
            self._hw_monitor = HardwareMonitor(interval_ms=1500, parent=self)
            self._hw_monitor.snapshot_ready.connect(self._on_hardware_snapshot)
            self._hw_monitor.start()

        self._restore_layout()
        self.statusBar().showMessage("Ready — Create or open a project to begin.")
        logger.info("Forge3D v%s initialized.", __version__)

    def _build_menus(self) -> None:
        mb = self.menuBar()

        file_m = mb.addMenu("&File")
        self._add_action(file_m, "New Project…", self.new_project, "Ctrl+N")
        self._add_action(file_m, "Open Project…", self.open_project, "Ctrl+O")
        self._add_action(file_m, "Save Project", self.save_project, "Ctrl+S")
        self._add_action(file_m, "Recover Interrupted Jobs && Candidates…", self.recover_current_project)
        file_m.addSeparator()
        self._add_action(file_m, "Import GLB / OBJ / STL…", self.import_model_dialog)
        self._add_action(file_m, "Export GLB…", self.export_glb)
        self._add_action(file_m, "Export BLEND…", self.export_blend)
        file_m.addSeparator()
        self._add_action(file_m, "Exit", self.close, "Ctrl+Q")

        bl_m = mb.addMenu("&Blender")
        self._add_action(bl_m, "Launch Live GUI Mode", lambda: self.launch_blender(BlenderMode.LIVE))
        self._add_action(bl_m, "Launch Background Mode", lambda: self.launch_blender(BlenderMode.BACKGROUND))
        self._add_action(bl_m, "Switch Mode (Checkpoint & Relaunch)", self.switch_blender_mode)
        self._add_action(bl_m, "Sync Manual Edits → Viewport", self.sync_manual_edits)
        bl_m.addSeparator()
        self._add_action(bl_m, "Disconnect Blender", self.disconnect_blender)

        view_m = mb.addMenu("&View")
        self._add_action(view_m, "Toggle Left Panel", lambda: self.left_panel.setVisible(not self.left_panel.isVisible()))
        self._add_action(view_m, "Toggle Right Panel", lambda: self.right_panel.setVisible(not self.right_panel.isVisible()))
        self._add_action(view_m, "Toggle Bottom Panel", lambda: self.bottom_panel.setVisible(not self.bottom_panel.isVisible()))
        self._add_action(
            view_m,
            "Expand Viewport (Distraction-Free)",
            lambda: self.viewport_panel.expand_btn.setChecked(not self.viewport_panel.expand_btn.isChecked()),
            "F11",
        )
        view_m.addSeparator()
        self._add_action(view_m, "Reset Layout", self.reset_layout)

    def _add_action(self, menu, text: str, slot, shortcut: str | None = None) -> QAction:
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(shortcut)
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    def _build_shell(self) -> None:
        central = QWidget()
        central.setObjectName("rootWidget")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Always-accessible Control Bar
        self.control_bar = ControlBar()
        outer.addWidget(self.control_bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Left Navigation Rail
        nav = QFrame()
        nav.setObjectName("navRail")
        nav.setFixedWidth(164)
        nav_l = QVBoxLayout(nav)
        nav_l.setContentsMargins(0, 8, 0, 8)
        nav_l.setSpacing(2)

        brand = QLabel("  FORGE3D")
        brand.setStyleSheet("font-size: 10.5pt; font-weight: 700; letter-spacing: 1.5px; color: #2D9C8F; padding: 4px 10px 8px 10px;")
        nav_l.addWidget(brand)

        new_btn = QPushButton("+ New Project")
        new_btn.setObjectName("primaryBtn")
        new_btn.setStyleSheet("margin: 0 10px 8px 10px;")
        new_btn.clicked.connect(self.new_project)
        nav_l.addWidget(new_btn)

        self._nav_group = QButtonGroup(self)
        self._nav_buttons: dict[str, QPushButton] = {}
        nav_items = [
            ("workspace", "Workspace"),
            ("refine", "Refine Studio"),
            ("components", "Components"),
            ("library", "Asset Library"),
            ("queue", "Generation Queue"),
            ("models", "Model Manager"),
            ("blender", "Blender Connection"),
            ("settings", "Settings"),
            ("diagnostics", "Diagnostics"),
        ]
        for key, label in nav_items:
            b = QPushButton(label)
            b.setObjectName("navBtn")
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, k=key: self.navigate_to(k))
            self._nav_group.addButton(b)
            self._nav_buttons[key] = b
            nav_l.addWidget(b)
        nav_l.addStretch(1)
        ver_lbl = QLabel(f"  Phase 4.5A  •  v{__version__}")
        ver_lbl.setObjectName("muted")
        ver_lbl.setStyleSheet("padding: 6px 10px;")
        nav_l.addWidget(ver_lbl)
        body.addWidget(nav)

        # Stacked content area
        self.stack = QStackedWidget()
        self.page_indices: dict[str, int] = {}

        # 0: Workspace page (Left | Center | Right over Bottom)
        workspace = QWidget()
        ws_l = QVBoxLayout(workspace)
        ws_l.setContentsMargins(6, 6, 6, 6)
        ws_l.setSpacing(4)

        self.v_splitter = QSplitter(Qt.Orientation.Vertical)
        self.h_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.left_panel = LeftPanel()
        self.viewport_panel = ViewportPanel()
        self.right_panel = RightPanel(settings=self.settings)

        self.h_splitter.addWidget(self.left_panel)
        self.h_splitter.addWidget(self.viewport_panel)
        self.h_splitter.addWidget(self.right_panel)
        self.h_splitter.setSizes([240, 720, 360])
        self.h_splitter.setStretchFactor(0, 0)
        self.h_splitter.setStretchFactor(1, 1)
        self.h_splitter.setStretchFactor(2, 0)

        self.bottom_panel = BottomPanel(vram_budget_mb=self.settings.gpu_vram_budget_mb)
        self.v_splitter.addWidget(self.h_splitter)
        self.v_splitter.addWidget(self.bottom_panel)
        self.v_splitter.setSizes([600, 195])
        self.v_splitter.setStretchFactor(0, 1)
        self.v_splitter.setStretchFactor(1, 0)

        ws_l.addWidget(self.v_splitter)
        self.page_indices["workspace"] = self.stack.addWidget(workspace)

        # Secondary pages
        self.library_page = AssetLibraryPage(self.settings)
        self.queue_page = QueuePage()
        self.model_manager_page = ModelManagerPage(self.settings, backend=self.ai_backend)
        self.blender_page = BlenderPage(self.settings, self.bridge.registry)
        self.settings_page = SettingsPage(self.settings)
        self.diagnostics_page = DiagnosticsPage(watchdog=self.watchdog)

        self.page_indices["library"] = self.stack.addWidget(self.library_page)
        self.page_indices["queue"] = self.stack.addWidget(self.queue_page)
        self.page_indices["models"] = self.stack.addWidget(self.model_manager_page)
        self.page_indices["blender"] = self.stack.addWidget(self.blender_page)
        self.page_indices["settings"] = self.stack.addWidget(self.settings_page)
        self.page_indices["diagnostics"] = self.stack.addWidget(self.diagnostics_page)

        body.addWidget(self.stack, 1)
        outer.addLayout(body, 1)

        self._nav_buttons["workspace"].setChecked(True)
        self.stack.setCurrentIndex(0)

    def _connect_signals(self) -> None:
        cb = self.control_bar
        cb.pause_clicked.connect(self.pause_job)
        cb.resume_clicked.connect(self.resume_job)
        cb.stop_clicked.connect(self.stop_job)
        cb.emergency_stop_clicked.connect(self.emergency_stop)
        cb.save_checkpoint_clicked.connect(self.save_manual_checkpoint)
        cb.restore_checkpoint_clicked.connect(self.restore_selected_or_latest_checkpoint)
        cb.switch_mode_clicked.connect(self.switch_blender_mode)
        cb.export_glb_clicked.connect(self.export_glb)
        cb.export_blend_clicked.connect(self.export_blend)

        self.left_panel.references_changed.connect(self.viewport_panel.refresh_references)
        self.left_panel.references_changed.connect(self.right_panel.generation_panel.refresh_view_routing)
        self.left_panel.asset_activated.connect(self._load_asset_path)

        gp = self.right_panel.generation_panel
        gp.generate_requested.connect(self.start_ai_generation)
        gp.cancel_requested.connect(self.stop_job)
        gp.manage_models_requested.connect(lambda: self.navigate_to("models"))
        gp.preview_candidate_requested.connect(self._load_asset_path)
        gp.compare_candidate_requested.connect(self._compare_candidate_in_viewport)
        gp.import_candidate_blender_requested.connect(self._import_candidate_into_blender)
        gp.clean_copy_requested.connect(self._create_cleaned_candidate_copy)

        self.model_manager_page.models_updated.connect(gp.refresh_models)
        self.model_manager_page.load_model_requested.connect(self._load_ai_model)
        self.model_manager_page.unload_model_requested.connect(self._unload_ai_model)

        self.viewport_panel.import_model_clicked.connect(self.import_model_dialog)
        self.viewport_panel.studio_preview_requested.connect(self.open_blender_studio_preview)
        self.viewport_panel.toggle_original_requested.connect(self._on_toggle_original_view)
        self.viewport_panel.expand_viewport_toggled.connect(self._on_expand_viewport)
        self.viewport_panel.viewport.model_loaded.connect(self.right_panel.update_mesh_stats)

        rp = self.right_panel
        wp = rp.workflow_panel
        wp.run_workflow_requested.connect(self.start_asset_workflow)
        wp.resume_workflow_requested.connect(self.resume_asset_workflow)
        wp.cancel_workflow_requested.connect(self.cancel_asset_workflow)
        wp.load_in_viewport_requested.connect(self._load_asset_path)
        wp.inspect_in_godot_requested.connect(self._inspect_glb_in_godot)
        wp.generate_inspection_sheet_requested.connect(self._generate_inspection_sheet_for_glb)
        wp.open_in_blender_requested.connect(self._open_file_in_live_blender)
        wp.open_exports_requested.connect(self._open_project_exports_dir)
        wp.open_components_tab_requested.connect(lambda: self.navigate_to("components"))
        rp.launch_live_clicked.connect(lambda: self.launch_blender(BlenderMode.LIVE))
        rp.launch_bg_clicked.connect(lambda: self.launch_blender(BlenderMode.BACKGROUND))
        rp.run_potion_demo_clicked.connect(self.run_potion_bottle_demo)
        rp.run_geometry_op_clicked.connect(self.run_quick_geometry_op)
        rp.sync_manual_edits_clicked.connect(self.sync_manual_edits)
        rp.inspect_blender_clicked.connect(self.run_blender_inspection)
        rp.instructions_saved.connect(lambda _t: self.statusBar().showMessage("Instructions saved to project.", 3000))
        ip = rp.inspection_panel
        ip.inspect_requested.connect(self.start_inspection)
        ip.cancel_inspection_requested.connect(self.cancel_inspection)
        ip.regional_inspection_requested.connect(self.open_regional_inspection_dialog)
        ip.focus_finding_requested.connect(self._on_focus_finding)

        rf = rp.refine_panel
        rf.inspect_requested.connect(self.start_refine_inspect)
        rf.approval_mode_changed.connect(self._on_refine_approval_mode_changed)
        rf.proposal_selected.connect(self._on_refine_proposal_selected)
        rf.preview_requested.connect(self.request_refine_preview)
        rf.accept_preview_requested.connect(self.accept_refine_preview)
        rf.reject_preview_requested.connect(self.reject_refine_preview)
        rf.retry_preview_requested.connect(self.retry_refine_preview)
        rf.compare_preview_mode_requested.connect(self._on_compare_preview_mode)
        rf.dismiss_finding_requested.connect(lambda ck: self._on_mark_refine_status(ck, "dismissed"))
        rf.mark_intentional_requested.connect(lambda ck: self._on_mark_refine_status(ck, "intentional"))
        rf.protect_region_requested.connect(self.open_protected_regions_dialog)
        rf.run_session_requested.connect(self.start_refine_session)
        rf.pause_session_requested.connect(self.pause_job)
        rf.resume_session_requested.connect(self.resume_job)
        rf.stop_session_requested.connect(self.stop_job)
        rf.recycle_worker_requested.connect(self.recycle_render_worker_now)
        rf.open_live_blender_requested.connect(self.open_refined_in_live_blender)
        rf.sync_blender_requested.connect(self.sync_refined_to_blender)
        rf.switch_blender_mode_requested.connect(self.switch_blender_mode)
        rf.pull_blender_edits_requested.connect(self.pull_blender_refined_edits)

        cp = rp.components_panel
        cp.component_selected.connect(self._on_component_selected)
        cp.isolate_requested.connect(self._on_component_isolate)
        cp.show_all_requested.connect(self._on_component_show_all)
        cp.toggle_visible_requested.connect(self._on_component_toggle_vis)
        cp.save_version_requested.connect(self._on_component_save_version)
        cp.reopen_version_requested.connect(self._on_component_reopen_version)
        cp.restore_original_requested.connect(self._on_component_restore_original)
        cp.cut_spec_changed.connect(self._on_component_cut_spec_changed)
        cp.pick_mode_toggled.connect(self.viewport_panel.viewport.set_pick_mode)
        cp.preview_region_requested.connect(self._on_component_preview_region)
        cp.extract_component_requested.connect(self._on_component_extract)
        cp.add_dedicated_refs_requested.connect(self._on_component_add_dedicated_refs)
        cp.auto_crop_refs_requested.connect(self._on_component_auto_crop_refs)
        cp.replace_ref_slot_requested.connect(self._on_component_replace_ref_slot)
        cp.clear_refs_requested.connect(self._on_component_clear_refs)
        cp.generate_candidates_requested.connect(self._on_component_generate)
        cp.cancel_generation_requested.connect(self._on_component_cancel_generate)
        cp.import_external_candidate_requested.connect(self._on_component_import_external)
        cp.load_candidate_requested.connect(self._on_component_load_candidate)
        cp.compare_candidate_requested.connect(self._on_component_compare_candidate)
        cp.analyze_candidate_requested.connect(self._on_component_analyze_candidate)
        cp.activate_candidate_requested.connect(self._on_component_activate_candidate)
        cp.auto_fit_requested.connect(self._on_component_auto_fit)
        cp.fit_override_changed.connect(self._on_component_fit_override)
        cp.undo_fit_requested.connect(self._on_component_undo_fit)
        cp.reset_fit_requested.connect(self._on_component_reset_fit)
        cp.ghost_original_toggled.connect(self._on_component_ghost_toggled)
        cp.prepare_candidate_requested.connect(self._on_component_prepare_candidate)
        cp.attach_socket_requested.connect(self._on_component_attach_socket)
        cp.swap_socket_requested.connect(self._on_component_swap_socket)
        cp.detach_socket_requested.connect(self._on_component_detach_socket)
        cp.pivot_angle_changed.connect(self._on_component_pivot_angle_changed)
        cp.preview_seam_requested.connect(self._on_component_preview_seam)
        cp.accept_assembly_requested.connect(self._on_component_accept_assembly)
        cp.reject_assembly_requested.connect(self._on_component_reject_assembly)
        cp.sync_assembly_blender_requested.connect(self._on_sync_assembly_to_blender)
        cp.export_modular_glb_requested.connect(self._on_export_modular_glb)
        cp.auto_detect_components_requested.connect(self._on_auto_detect_components)
        cp.exploded_preview_requested.connect(self._on_exploded_preview_requested)
        cp.articulation_preview_requested.connect(self._on_articulation_preview_requested)
        cp.toggle_lock_requested.connect(self._on_toggle_component_lock)
        cp.save_component_library_requested.connect(self._on_save_component_to_library)
        cp.replace_from_library_requested.connect(self._on_replace_component_from_library)
        cp.assign_material_profile_requested.connect(self._on_assign_component_material_profile)
        cp.assign_strategy_requested.connect(self._on_assign_component_strategy)
        cp.regenerate_component_requested.connect(self._on_regenerate_component)
        cp.rollback_component_requested.connect(self._on_rollback_component)
        cp.compare_before_after_requested.connect(self._on_compare_before_after_modular)
        cp.inspect_masks_requested.connect(self._on_inspect_component_masks)
        cp.make_unique_requested.connect(self._on_make_component_unique)
        cp.replace_all_matching_requested.connect(self._on_replace_all_matching_components)
        cp.export_single_component_requested.connect(self._on_export_single_component_node)
        cp.inspect_component_godot_requested.connect(self._on_inspect_component_in_godot)
        self.viewport_panel.viewport.surface_point_picked.connect(self._on_viewport_surface_point_picked)
        self.viewport_panel.viewport.submesh_clicked.connect(self._on_viewport_submesh_clicked)

        bp = self.bottom_panel
        bp.restore_checkpoint_requested.connect(self.restore_checkpoint)
        bp.compare_checkpoint_requested.connect(lambda chk: self.viewport_panel.set_compare_checkpoint(chk.preview_glb_path))
        bp.open_chk_live_requested.connect(self.open_checkpoint_in_live_blender)
        rt = bp.refine_timeline
        rt.restore_entry_requested.connect(self.restore_refine_checkpoint)
        rt.return_original_requested.connect(self.return_refine_to_original)
        rt.compare_entries_requested.connect(self.compare_refine_checkpoints)
        rt.save_version_requested.connect(self.save_refine_version_copy)

        self.library_page.load_in_viewport_requested.connect(self._preview_and_go_workspace)
        self.library_page.import_copy_requested.connect(self._import_copy_from_library)
        self.library_page.insert_library_component_requested.connect(self._on_insert_library_component)
        self.library_page.export_library_component_requested.connect(self._on_export_library_component)

        blp = self.blender_page
        blp.launch_live_requested.connect(lambda exe: self.launch_blender(BlenderMode.LIVE, exe))
        blp.launch_bg_requested.connect(lambda exe: self.launch_blender(BlenderMode.BACKGROUND, exe))
        blp.disconnect_requested.connect(self.disconnect_blender)
        blp.ping_requested.connect(self.ping_blender)
        blp.blender_path_changed.connect(self._on_blender_path_changed)

        self.settings_page.settings_saved.connect(self._on_settings_saved)
        self.diagnostics_page.blender_selftest_requested.connect(self.run_blender_selftest)

    def navigate_to(self, key: str) -> None:
        if key == "refine":
            self.stack.setCurrentIndex(self.page_indices["workspace"])
            self.right_panel.tabs.setCurrentWidget(self.right_panel.refine_panel)
            self.bottom_panel.tabs.setCurrentWidget(self.bottom_panel.refine_timeline)
            self._nav_buttons["refine"].setChecked(True)
            return
        if key == "components":
            self.stack.setCurrentIndex(self.page_indices["workspace"])
            self.right_panel.tabs.setCurrentWidget(self.right_panel.components_panel)
            self._nav_buttons["components"].setChecked(True)
            self._on_component_cut_spec_changed(self.right_panel.components_panel.build_cut_spec())
            return
        if key not in self.page_indices:
            return
        self.stack.setCurrentIndex(self.page_indices[key])
        if key in self._nav_buttons:
            self._nav_buttons[key].setChecked(True)
        if key == "library":
            self.library_page.refresh()
        elif key == "queue":
            self.queue_page.refresh_jobs()
        elif key == "models":
            self.model_manager_page.refresh()
        elif key == "diagnostics":
            self.diagnostics_page.refresh()

    # --- Project Lifecycle ---
    def new_project(self) -> None:
        dlg = NewProjectDialog(self.settings.default_projects_dir, self)
        if not dlg.exec():
            return
        try:
            proj = ProjectManager.create(
                parent_dir=Path(dlg.dir_edit.text().strip()),
                name=dlg.name_edit.text().strip(),
                asset_category=dlg.category_combo.currentData(),
                processing_mode=dlg.mode_combo.currentData(),
                description=dlg.desc_edit.text().strip(),
            )
            self._set_active_project(proj)
        except Exception as exc:
            self._show_error("Could Not Create Project", exc)

    def open_project(self) -> None:
        start = self.settings.default_projects_dir if Path(self.settings.default_projects_dir).exists() else ""
        folder = QFileDialog.getExistingDirectory(self, "Open Forge3D Project Folder", start)
        if not folder:
            return
        try:
            proj = ProjectManager.open(Path(folder))
            self._set_active_project(proj)
        except Exception as exc:
            self._show_error("Could Not Open Project", exc)

    def save_project(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        try:
            self.project.save()
            self.statusBar().showMessage(f"Saved project '{self.project.metadata.name}'.", 3000)
        except Exception as exc:
            self._show_error("Save Failed", exc)

    def _run_bg_task(
        self,
        task_name: str,
        fn: Callable[[], Any],
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        busy_message: str = "",
    ) -> BackgroundTaskWorker:
        """Execute blocking IPC or heavy CPU work on a named QThread without stalling the GUI."""
        if busy_message:
            self.statusBar().showMessage(busy_message)
        worker = BackgroundTaskWorker(task_name, fn, parent=self)
        self._bg_tasks.append(worker)

        def _cleanup() -> None:
            if worker in self._bg_tasks:
                self._bg_tasks.remove(worker)
            worker.deleteLater()

        if on_success is not None:
            worker.task_succeeded.connect(on_success)
        if on_error is not None:
            worker.task_failed.connect(on_error)
        else:
            worker.task_failed.connect(
                lambda msg, tb, name=task_name: self._show_error(f"{name.replace('_', ' ').title()} Failed", RuntimeError(msg), tb)
            )
        worker.finished.connect(_cleanup)
        worker.start()
        return worker

    def _load_viewport_async(self, path: str | Path, frame_camera: bool = False, *, apply_assembly_visibility: bool = True) -> None:
        def _after_load(_loaded) -> None:
            if apply_assembly_visibility and self._assembly_graph is not None:
                self._apply_assembly_visibility_to_viewport()

        self.viewport_panel.viewport.load_model_async(
            path,
            frame_camera=frame_camera,
            on_loaded=_after_load,
            on_error=lambda err: logger.warning("Async viewport load failed for %s: %s", path, err),
        )

    def recover_current_project(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Open a project first to run recovery.")
            return
        proj = self.project
        report = scan_project_for_recovery(proj)
        if not report.has_recoverable_items:
            QMessageBox.information(self, "Project Healthy", "No interrupted jobs or unregistered candidates found.")
            return
        res = apply_project_recovery(proj, report)
        self._refresh_project_tables()
        if proj.metadata.active_model_rel_path:
            active_path = proj.root_dir / proj.metadata.active_model_rel_path
            if active_path.exists():
                self._load_viewport_async(active_path, frame_camera=True)
        QMessageBox.information(
            self,
            "Recovery Complete",
            f"Recovered {len(res['recovered_candidates'])} candidate(s) and reconciled "
            f"{len(res['updated_jobs'])} interrupted job(s).",
        )

    def _set_active_project(self, proj: ProjectManager) -> None:
        if self.project is not None:
            self.project.close()
        self.project = proj
        self.settings.add_recent_project(str(proj.root_dir))
        self.settings.save()
        self.control_bar.set_project_name(proj.metadata.name)
        self.left_panel.set_project(proj)
        self.viewport_panel.set_project(proj)
        self.right_panel.set_project(proj)
        self.library_page.set_project(proj)
        self.queue_page.set_project(proj)

        # Check for interrupted jobs or orphaned raw candidates on open/restart
        try:
            rep = scan_project_for_recovery(proj)
            if rep.has_recoverable_items:
                should_recover = self.auto_apply_recovery
                if not should_recover and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                    ans = QMessageBox.question(
                        self,
                        "Recover Interrupted Work?",
                        f"Forge3D detected recoverable state in '{proj.metadata.name}':\n\n"
                        f"{rep.summary_text()}\n\n"
                        "Recover and register completed candidate files now? (No files will be deleted.)",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.Yes,
                    )
                    should_recover = ans == QMessageBox.StandardButton.Yes
                if should_recover:
                    apply_project_recovery(proj, rep)
                    self.statusBar().showMessage(f"Recovered project state: {rep.summary_text()}", 6000)
        except Exception as exc:
            logger.warning("Project recovery scan failed: %s", exc)

        self._refresh_project_tables()

        if proj.metadata.active_model_rel_path:
            active_path = proj.root_dir / proj.metadata.active_model_rel_path
            if active_path.exists() and active_path.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
                self._init_refine_session_for(active_path)
                self._init_component_workspace_for(active_path)
                target_load = self.refine_session.active_mesh_path or active_path
                self._load_viewport_async(target_load, frame_camera=True)
        else:
            self._component_mgr = ComponentWorkspaceManager(proj)
            self._assembly_service = AssemblyService(self._component_mgr)
            self._assembly_graph = self._component_mgr.init_or_load_assembly(None)
            self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=True)
        self.navigate_to("workspace")
        self.statusBar().showMessage(f"Active project: {proj.root_dir}", 4000)

    def _init_refine_session_for(self, mesh_path: Path) -> None:
        if self.project is None:
            return
        try:
            self.refine_session.blender_executable = self.settings.blender_executable
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            self.refine_session.initialize_for_mesh(self.project, mesh_path)
            self._refresh_refine_ui()
        except Exception as exc:
            logger.warning("Could not initialize refine session for %s: %s", mesh_path, exc)

    def _refresh_refine_ui(self, *, select_proposal_id: str | None = None) -> None:
        rf = self.right_panel.refine_panel
        rf.set_approval_mode(self.refine_session.approval_mode)
        rf.set_proposals(self.refine_session.proposals, select_proposal_id=select_proposal_id)
        rf.set_preview(self.refine_session.active_preview)
        rf.update_worker_telemetry(self.render_worker.telemetry())
        is_orig = bool(
            self.refine_session.active_mesh_path
            and self.refine_session.original_mesh_path
            and self.refine_session.active_mesh_path.resolve() == self.refine_session.original_mesh_path.resolve()
        )
        if self.refine_session.active_preview is not None:
            rf.set_asset_badge("Preview (Isolated)", "#D29922")
        elif is_orig:
            rf.set_asset_badge("Original (Baseline)", "#5DA9E9")
        elif self.refine_session.active_mesh_path is not None:
            rf.set_asset_badge("Refined Checkpoint", "#34A87E")
        else:
            rf.set_asset_badge("No Asset", "#8A94A0")
        self.bottom_panel.refine_timeline.set_timeline(
            self.refine_session.timeline,
            active_id=self.refine_session.active_checkpoint_id,
            rejections=self.refine_session.rejections,
        )
        prot_boxes = [
            _blender_aabb_to_gltf(r.bounds_3d_blender[0], r.bounds_3d_blender[1])
            for r in self.refine_session.protected_regions
            if len(r.bounds_3d_blender) == 2
        ]
        defect_boxes = [
            (p.bounds_3d_gltf[0], p.bounds_3d_gltf[1])
            for p in self.refine_session.proposals
            if p.bounds_3d_gltf and len(p.bounds_3d_gltf) == 2 and p.user_status == "open"
        ]
        self.viewport_panel.viewport.set_region_overlays(
            protected_boxes=prot_boxes,
            defect_boxes=defect_boxes,
        )

    # --- Milestone 4D Interactive Refine Workspace Handlers ---
    def _on_expand_viewport(self, expanded: bool) -> None:
        if expanded:
            self._expand_saved_sizes = (self.h_splitter.sizes(), self.v_splitter.sizes())
            self.left_panel.setVisible(False)
            self.right_panel.setVisible(False)
            self.bottom_panel.setVisible(False)
            self.viewport_panel.expand_btn.setText("Restore")
        else:
            self.left_panel.setVisible(True)
            self.right_panel.setVisible(True)
            self.bottom_panel.setVisible(True)
            if self._expand_saved_sizes is not None:
                self.h_splitter.setSizes(self._expand_saved_sizes[0])
                self.v_splitter.setSizes(self._expand_saved_sizes[1])
            self.viewport_panel.expand_btn.setText("Expand")

    def _on_toggle_original_view(self, show_original: bool) -> None:
        if show_original and self.refine_session.original_mesh_path and self.refine_session.original_mesh_path.exists():
            self._load_viewport_async(self.refine_session.original_mesh_path, frame_camera=False)
            self.right_panel.refine_panel.set_asset_badge("Viewing Original", "#5DA9E9")
        elif self.refine_session.active_mesh_path and self.refine_session.active_mesh_path.exists():
            self._load_viewport_async(self.refine_session.active_mesh_path, frame_camera=False)
            self._refresh_refine_ui()

    def start_refine_inspect(self, skip_renders: bool = False) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        mesh = self.refine_session.active_mesh_path or self._current_active_mesh_path()
        if mesh is None:
            QMessageBox.information(self, "No Model Loaded", "Load or import a 3D model first.")
            return
        if self.refine_session.active_mesh_path is None:
            self._init_refine_session_for(mesh)
        if self._refine_worker and self._refine_worker.isRunning():
            QMessageBox.information(self, "Refine Busy", "A refinement task is already running.")
            return
        self.right_panel.refine_panel.set_running(True)
        self._refine_worker = RefinementSessionWorker(
            self.refine_session,
            "inspect",
            skip_renders=skip_renders,
            parent=self,
        )
        self._refine_worker.progress_updated.connect(self.right_panel.refine_panel.update_progress)
        self._refine_worker.proposals_ready.connect(self._on_refine_proposals_ready)
        self._refine_worker.state_changed.connect(self.control_bar.set_job_state)
        self._refine_worker.error_occurred.connect(lambda m: self._show_error("Refine Inspection Failed", RuntimeError(m)))
        self._refine_worker.session_finished.connect(lambda _r: self.right_panel.refine_panel.set_running(False))
        self._refine_worker.start()

    def _on_refine_proposals_ready(self, _items: list) -> None:
        self._refresh_refine_ui()
        self.statusBar().showMessage(
            f"Refine inspection complete: {len(self.refine_session.proposals)} finding(s).",
            5000,
        )

    def _on_refine_approval_mode_changed(self, mode: ApprovalMode) -> None:
        try:
            self.refine_session.set_approval_mode(mode)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Approval mode set to: {mode.value}", 4000)
        except Exception as exc:
            self._show_error("Approval Mode Blocked", exc)

    def _on_refine_proposal_selected(self, item: ProposalViewItem) -> None:
        if item.bounds_3d_gltf and len(item.bounds_3d_gltf) == 2:
            self.viewport_panel.viewport.set_region_overlays(
                target_boxes=[(item.bounds_3d_gltf[0], item.bounds_3d_gltf[1])]
            )
            self.viewport_panel.viewport.focus_bounds(item.bounds_3d_gltf[0], item.bounds_3d_gltf[1])
        else:
            self.viewport_panel.viewport.set_region_overlays(target_boxes=[])

    def _on_mark_refine_status(self, cluster_key: str, status: str) -> None:
        self.refine_session.mark_finding_status(cluster_key, status)  # type: ignore[arg-type]
        self._refresh_refine_ui()

    def open_protected_regions_dialog(self, item: ProposalViewItem | None = None) -> None:
        default_bounds = None
        default_lbl = "Protected Area"
        if item is not None:
            default_lbl = f"Protect {item.region_label}"
            if item.bounds_3d_gltf and len(item.bounds_3d_gltf) == 2:
                default_bounds = _gltf_aabb_to_blender(item.bounds_3d_gltf[0], item.bounds_3d_gltf[1])
        dlg = ProtectedRegionDialog(
            self.refine_session.protected_regions,
            default_bounds=default_bounds,
            default_label=default_lbl,
            parent=self,
        )
        if dlg.exec():
            self.refine_session.protected_regions = dlg.regions
            self.refine_session._save_workspace_state()
            self._refresh_refine_ui()

    def request_refine_preview(self, proposal_id: str) -> None:
        item = next((p for p in self.refine_session.proposals if p.proposal_id == proposal_id), None)
        if item is None:
            return
        if item.is_ai_only:
            QMessageBox.information(self, "Advisory Only", "AI-only observations cannot authorize geometry edits.")
            return
        if item.stale:
            QMessageBox.warning(self, "Stale Proposal", "The mesh changed since inspection. Click Reinspect first.")
            return
        explicit = False
        note = ""
        if self.refine_session.approval_mode in (ApprovalMode.SUGGEST_ONLY, ApprovalMode.APPROVE_EACH) or item.risk_tier == "T2":
            dlg = RepairApprovalDialog(item, parent=self)
            if not dlg.exec():
                return
            explicit = True
            note = dlg.approval_note
        self._launch_refine_preview_worker(proposal_id, explicit, note)

    def _launch_refine_preview_worker(self, proposal_id: str, explicit: bool, note: str) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            return
        self.right_panel.refine_panel.set_running(True)
        self._refine_worker = RefinementSessionWorker(
            self.refine_session,
            "preview",
            proposal_id=proposal_id,
            explicit_human_approval=explicit,
            approval_note=note,
            parent=self,
        )
        self._refine_worker.preview_ready.connect(self._on_refine_preview_ready)
        self._refine_worker.state_changed.connect(self.control_bar.set_job_state)
        self._refine_worker.error_occurred.connect(lambda m: self._show_error("Preview Failed", RuntimeError(m)))
        self._refine_worker.session_finished.connect(lambda _r: self.right_panel.refine_panel.set_running(False))
        self._refine_worker.start()

    def _on_refine_preview_ready(self, preview: RepairPreviewResult) -> None:
        self._refresh_refine_ui(select_proposal_id=preview.proposal_id)
        if preview.preview_glb_path and Path(preview.preview_glb_path).exists():
            vp = self.viewport_panel.viewport
            vp.set_compare_labels("BEFORE (Accepted)", "PREVIEW (Uncommitted)")
            vp.load_compare_model_async(
                preview.base_mesh_path,
                on_loaded=lambda _m: vp.load_model_async(
                    preview.preview_glb_path,
                    frame_camera=False,
                    on_loaded=lambda _m2: self.viewport_panel.set_direct_compare_mode("wipe"),
                ),
            )
        self.statusBar().showMessage(
            f"Preview ready ({preview.outcome.value}, can_accept={preview.can_accept}).",
            6000,
        )

    def _on_compare_preview_mode(self, mode: str) -> None:
        self.viewport_panel.set_direct_compare_mode(mode)

    def accept_refine_preview(self) -> None:
        try:
            entry = self.refine_session.accept_preview()
            self.viewport_panel.set_direct_compare_mode("none")
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Accepted repair → checkpoint '{entry.label}'.", 5000)
        except Exception as exc:
            self._show_error("Accept Preview Blocked", exc)

    def reject_refine_preview(self) -> None:
        try:
            rej = self.refine_session.reject_preview(reason="user_rejected_preview")
            self.viewport_panel.set_direct_compare_mode("none")
            if self.refine_session.active_mesh_path:
                self._load_viewport_async(self.refine_session.active_mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Rejected preview ({rej.operation_name}); active mesh unchanged.", 5000)
        except Exception as exc:
            self._show_error("Reject Preview Failed", exc)

    def retry_refine_preview(self) -> None:
        prev = self.refine_session.active_preview
        if prev is None:
            return
        pid = prev.proposal_id
        self.refine_session.reject_preview(reason="user_requested_retry")
        self.request_refine_preview(pid)

    def restore_refine_checkpoint(self, entry_id: str) -> None:
        try:
            entry = self.refine_session.restore_checkpoint(entry_id)
            self.viewport_panel.set_direct_compare_mode("none")
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage(f"Restored '{entry.label}' (later versions preserved).", 5000)
        except Exception as exc:
            self._show_error("Restore Checkpoint Failed", exc)

    def return_refine_to_original(self) -> None:
        try:
            entry = self.refine_session.return_to_original()
            self.viewport_panel.set_direct_compare_mode("none")
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self.statusBar().showMessage("Returned to immutable original baseline.", 5000)
        except Exception as exc:
            self._show_error("Return to Original Failed", exc)

    def compare_refine_checkpoints(self, before_id: str, after_id: str) -> None:
        b = next((e for e in self.refine_session.timeline if e.id == before_id), None)
        a = next((e for e in self.refine_session.timeline if e.id == after_id), None)
        if b is None or a is None:
            return
        vp = self.viewport_panel.viewport
        vp.set_compare_labels(f"BEFORE ({b.label[:18]})", f"AFTER ({a.label[:18]})")
        vp.load_compare_model_async(
            b.mesh_path,
            on_loaded=lambda _m: vp.load_model_async(
                a.mesh_path,
                frame_camera=False,
                on_loaded=lambda _m2: self.viewport_panel.set_direct_compare_mode("wipe"),
            ),
        )

    def save_refine_version_copy(self) -> None:
        try:
            out = self.refine_session.save_version_copy(label="refined")
            self.left_panel.refresh_assets()
            QMessageBox.information(self, "Saved Refined Version", f"Saved separate versioned copy:\n{out}")
        except Exception as exc:
            self._show_error("Save Version Failed", exc)

    def start_refine_session(self, config: InteractiveSessionConfig) -> None:
        if self.project is None or self.refine_session.active_mesh_path is None:
            QMessageBox.information(self, "No Active Model", "Open a project with an active model first.")
            return
        if self._refine_worker and self._refine_worker.isRunning():
            return
        self.right_panel.refine_panel.set_running(True)
        self._refine_worker = RefinementSessionWorker(
            self.refine_session,
            "run_session",
            config=config,
            parent=self,
        )
        self._refine_worker.progress_updated.connect(self.right_panel.refine_panel.update_progress)
        self._refine_worker.proposals_ready.connect(self._on_refine_proposals_ready)
        self._refine_worker.state_changed.connect(self.control_bar.set_job_state)
        self._refine_worker.error_occurred.connect(lambda m: self._show_error("Refine Session Failed", RuntimeError(m)))
        self._refine_worker.session_finished.connect(lambda _r: (self.right_panel.refine_panel.set_running(False), self._refresh_refine_ui()))
        self._refine_worker.start()

    def recycle_render_worker_now(self) -> None:
        def _do():
            return self.render_worker.maybe_recycle_at_boundary(force=True, reason="manual_user_request")

        def _on_ok(ev) -> None:
            self.right_panel.refine_panel.update_worker_telemetry(self.render_worker.telemetry())
            msg = f"Recycled render worker (PID {ev['old_pid']})." if ev else "Render worker was already idle."
            self.statusBar().showMessage(msg, 4000)

        self._run_bg_task("recycle_render_worker", _do, on_success=_on_ok, busy_message="Recycling headless render worker…")

    def open_refined_in_live_blender(self) -> None:
        if self.project is None or self.refine_session.active_mesh_path is None:
            QMessageBox.information(self, "Unavailable", "Open a project and load a model first.")
            return
        exe = self.settings.blender_executable
        proj = self.project
        mesh_p = self.refine_session.active_mesh_path
        ckpt_id = self.refine_session.active_checkpoint_id

        def _do():
            return self.blender_sync.open_refined_in_live_blender(self.bridge, exe, proj, mesh_p, checkpoint_id=ckpt_id)

        def _on_ok(res: dict) -> None:
            self._update_blender_ui_state()
            self._handle_sync_result(res)

        self._run_bg_task("open_refined_live", _do, on_success=_on_ok, busy_message="Opening Forge3D_Refined in Live Blender…")

    def sync_refined_to_blender(self, force_overwrite: bool = False) -> None:
        if not self.bridge.is_connected or self.refine_session.active_mesh_path is None:
            QMessageBox.information(self, "Unavailable", "Connect Blender and load a model first.")
            return
        mesh_p = self.refine_session.active_mesh_path
        ckpt_id = self.refine_session.active_checkpoint_id

        self._run_bg_task(
            "sync_refined",
            lambda: self.blender_sync.push_refined_mesh(
                self.bridge,
                mesh_p,
                checkpoint_id=ckpt_id,
                force_overwrite_manual=force_overwrite,
            ),
            on_success=self._handle_sync_result,
            busy_message="Syncing Forge3D_Refined to Blender…",
        )

    def _handle_sync_result(self, res: dict) -> None:
        if res.get("conflict"):
            dlg = SyncConflictDialog(
                str(res.get("expected_fingerprint") or ""),
                str(res.get("blender_fingerprint") or ""),
                int(res.get("blender_vertex_count") or 0),
                parent=self,
            )
            dlg.exec()
            if dlg.choice == SyncConflictDialog.ACTION_PULL:
                self.pull_blender_refined_edits()
            elif dlg.choice == SyncConflictDialog.ACTION_OVERWRITE:
                self.sync_refined_to_blender(force_overwrite=True)
            return
        snap = self.blender_sync.check_status(self.bridge, active_mesh_sha256=self.refine_session.active_mesh_sha256)
        self.right_panel.refine_panel.update_sync_status(snap)
        self.statusBar().showMessage(snap.message, 5000)

    def pull_blender_refined_edits(self) -> None:
        if not self.bridge.is_connected or self.project is None:
            QMessageBox.information(self, "Unavailable", "Requires an open project and connected Blender session.")
            return
        proj = self.project

        def _on_ok(res: dict) -> None:
            entry = self.refine_session.register_manual_blender_pull(res["glb_path"], res.get("blend_path", ""))
            self._load_viewport_async(entry.mesh_path, frame_camera=False)
            self._refresh_refine_ui()
            self._refresh_project_tables()
            snap = self.blender_sync.check_status(self.bridge, active_mesh_sha256=self.refine_session.active_mesh_sha256)
            self.right_panel.refine_panel.update_sync_status(snap)
            self.statusBar().showMessage("Pulled manual Blender edits; old proposals marked stale.", 5000)

        self._run_bg_task(
            "pull_manual_edits",
            lambda: self.blender_sync.pull_manual_edits(self.bridge, proj),
            on_success=_on_ok,
            busy_message="Pulling manual edits from Forge3D_Refined…",
        )

    def _refresh_project_tables(self) -> None:
        if self.project is None:
            self.bottom_panel.set_operations([])
            self.bottom_panel.set_checkpoints([])
            return
        chks = self.project.db.list_checkpoints(limit=100)
        ops = self.project.db.list_operations(limit=150)
        self.bottom_panel.set_checkpoints(chks)
        self.bottom_panel.set_operations(ops)
        self.viewport_panel.refresh_checkpoints(chks)
        self.left_panel.refresh_assets()
        self.queue_page.refresh_jobs()
        self.right_panel.generation_panel.refresh_candidates()

    # --- Model Import / Export ---
    def import_model_dialog(self) -> None:
        start = self.settings.default_export_dir if Path(self.settings.default_export_dir).exists() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 3D Model",
            start,
            "3D Models (*.glb *.gltf *.obj *.stl);;All Files (*)",
        )
        if not path:
            return
        src = Path(path)
        try:
            load_path = self.project.import_mesh_copy(src) if self.project is not None else src
            self._load_viewport_async(load_path, frame_camera=True)
            if self.bridge.is_connected:
                self._run_bg_task(
                    "import_model_blender",
                    lambda lp=str(load_path): (
                        self.bridge.execute_tool("reset_scene"),
                        self.bridge.execute_tool("import_model", {"path": lp}),
                    ),
                    busy_message=f"Importing {load_path.name} into Blender…",
                )
            self.left_panel.refresh_assets()
            self.statusBar().showMessage(f"Imported model: {load_path.name}", 4000)
        except Exception as exc:
            self._show_error("Import Model Failed", exc)

    def _load_asset_path(self, path_str: str) -> None:
        p = Path(path_str)
        if p.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
            self._load_viewport_async(p, frame_camera=True)
        elif p.suffix.lower() == ".blend":
            self.open_checkpoint_in_live_blender(
                CheckpointRecord(label=p.stem, blend_path=str(p))
            )

    def _current_active_mesh_path(self) -> Path | None:
        vp_model = getattr(self.viewport_panel.viewport, "_model", None)
        if vp_model is not None and getattr(vp_model, "path", ""):
            p = Path(vp_model.path)
            if p.exists():
                return p
        if self.project is not None and self.project.metadata.active_model_rel_path:
            p = self.project.root_dir / self.project.metadata.active_model_rel_path
            if p.exists():
                return p
        return None

    def open_blender_studio_preview(self) -> None:
        from forge3d.inspection.renderer import render_studio_preview

        mesh_path = self._current_active_mesh_path()
        if mesh_path is None:
            QMessageBox.information(self, "No Model Loaded", "Load or generate a 3D model first.")
            return
        exe = self.settings.blender_executable
        if not exe or not Path(exe).exists():
            QMessageBox.warning(self, "Blender Not Found", "Configure Blender executable in Settings first.")
            return
        cache_root = (
            self.project.root_dir / "renders" / "inspection_cache"
            if self.project is not None
            else Path(os.environ.get("TEMP", ".")) / "forge3d_studio_preview"
        )
        preset = self.viewport_panel.lighting_combo.currentData()
        pass_name = "original_material" if preset == "original_material" else "clay"

        def _on_ok(res) -> None:
            self.statusBar().showMessage(
                f"Blender studio preview ready ({res.resolution}px, {'cached' if res.cache_hit else f'{res.duration_seconds:.1f}s'}).",
                5000,
            )
            dlg = BlenderStudioPreviewDialog(res, asset_name=mesh_path.name, parent=self)
            dlg.exec()

        self._run_bg_task(
            "blender_studio_preview",
            lambda: render_studio_preview(
                mesh_path=mesh_path,
                blender_executable=exe,
                cache_root=cache_root,
                resolution=512,
                pass_name=pass_name,
            ),
            on_success=_on_ok,
            busy_message=f"Rendering Blender EEVEE studio preview for {mesh_path.name}…",
        )

    # --- Phase 3 Inspection Workspace ---
    def start_inspection(self, mode: str, category: AssetCategory, resolution: int) -> None:
        mesh_path = self._current_active_mesh_path()
        if mesh_path is None:
            QMessageBox.information(self, "No Model Loaded", "Load or generate a 3D model first.")
            return
        if self._insp_worker and self._insp_worker.isRunning():
            QMessageBox.information(self, "Inspection Active", "An inspection job is already running.")
            return

        svc = ModelManagerService(Path(self.settings.models_dir))
        vis_entry = svc.get_model(self.settings.default_vision_model)
        if vis_entry is not None and not vis_entry.installed:
            vis_entry = None
        if vis_entry is None:
            inst = svc.list_installed_vision_models()
            vis_entry = inst[0] if inst else None

        cache_root = (
            self.project.root_dir / "renders" / "inspection_cache"
            if self.project is not None
            else Path(os.environ.get("TEMP", ".")) / "forge3d_inspection_cache"
        )
        self.right_panel.inspection_panel.set_running(True)
        self._insp_worker = InspectionJobWorker(
            mesh_path=mesh_path,
            mode=mode,
            category=category,
            render_resolution=resolution,
            project=self.project,
            blender_executable=self.settings.blender_executable,
            cache_root=cache_root,
            vision_inspector=self.vision_inspector if vis_entry is not None else None,
            vision_model_entry=vis_entry,
            models_dir=Path(self.settings.models_dir),
            gpu_manager=self.gpu_manager,
            parent=self,
        )
        self._insp_worker.stage_changed.connect(self.right_panel.inspection_panel.update_stage)
        self._insp_worker.report_ready.connect(self._on_inspection_report_ready)
        self._insp_worker.job_failed.connect(self._on_inspection_failed)
        self._insp_worker.job_cancelled.connect(self._on_inspection_cancelled)
        self._insp_worker.start()

    def cancel_inspection(self) -> None:
        if self._insp_worker and self._insp_worker.isRunning():
            self._insp_worker.cancel()

    def _on_inspection_report_ready(self, report: InspectionReport) -> None:
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.inspection_panel.set_report(report)
        self.statusBar().showMessage(
            f"Inspection finished: {len(report.findings)} finding(s) in {report.total_duration_seconds:.1f}s (VLM: {report.vision_status}).",
            6000,
        )

    def _on_inspection_failed(self, msg: str) -> None:
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.inspection_panel.status_lbl.setText(f"Failed: {msg}")
        QMessageBox.warning(self, "Inspection Failed", msg)

    def _on_inspection_cancelled(self, msg: str) -> None:
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.inspection_panel.status_lbl.setText(msg)

    def _on_focus_finding(self, finding: InspectionFinding) -> None:
        if finding.focus_bounds_gltf and len(finding.focus_bounds_gltf) == 2:
            self.viewport_panel.viewport.focus_bounds(
                finding.focus_bounds_gltf[0],
                finding.focus_bounds_gltf[1],
            )
        else:
            self.viewport_panel.viewport.set_highlight_bounds(None)

    def open_regional_inspection_dialog(self, report: InspectionReport) -> None:
        storage_root = (
            self.project.root_dir / "inspections" / report.report_id
            if self.project is not None
            else Path(os.environ.get("TEMP", ".")) / "forge3d_regional" / report.report_id
        )
        dlg = RegionalInspectionDialog(report, self.settings.blender_executable, storage_root, self)
        dlg.focus_region_requested.connect(
            lambda reg: (
                self.viewport_panel.viewport.focus_bounds(reg.bounds_3d_gltf[0], reg.bounds_3d_gltf[1])
                if reg.bounds_3d_gltf and len(reg.bounds_3d_gltf) == 2
                else None
            )
        )
        dlg.exec()
        if self.project is not None:
            save_inspection_report(report, project=self.project)
        self.right_panel.inspection_panel.set_report(report)

    def _preview_and_go_workspace(self, path_str: str) -> None:
        self._load_asset_path(path_str)
        self.navigate_to("workspace")

    def _import_copy_from_library(self, path_str: str) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        try:
            dest = self.project.import_mesh_copy(Path(path_str))
            self.left_panel.refresh_assets()
            if dest.suffix.lower() in {".glb", ".gltf", ".obj", ".stl"}:
                self._load_viewport_async(dest, frame_camera=True)
                self.navigate_to("workspace")
            self.statusBar().showMessage(f"Imported copy: {dest.name}", 4000)
        except Exception as exc:
            self._show_error("Import Copy Failed", exc)

    def export_glb(self) -> None:
        self._export_format(".glb", "export_glb")

    def export_blend(self) -> None:
        self._export_format(".blend", "export_blend")

    def _export_format(self, ext: str, tool_name: str) -> None:
        if not self.bridge.is_connected:
            QMessageBox.information(self, "Blender Not Connected", "Launch Blender before exporting.")
            return
        default_dir = Path(self.settings.default_export_dir)
        if self.project is not None:
            base_name = self.project.metadata.name
            default_dir = default_dir if default_dir.exists() else self.project.exports_dir
        else:
            base_name = "forge3d_asset"
        suggested = resolve_safe_export_path(default_dir, base_name, ext)
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {ext.upper().lstrip('.')}",
            str(suggested),
            f"{ext.upper().lstrip('.')} Files (*{ext})",
        )
        if not chosen:
            return
        target = Path(chosen)
        if target.exists():
            # Respect explicit user choice or offer safe versioned name
            ans = QMessageBox.question(
                self,
                "File Already Exists",
                f"'{target.name}' already exists.\nChoose 'Yes' to save as a new versioned filename instead of overwriting?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                return
            if ans == QMessageBox.StandardButton.Yes:
                target = resolve_safe_export_path(target.parent, target.stem, ext)
        def _do_export() -> tuple[dict, dict]:
            res = self.bridge.execute_tool(tool_name, {"path": str(target)}, timeout=60.0)
            stats = self.bridge.execute_tool("inspect_mesh", timeout=30.0)
            return res, stats

        def _on_exported(payload: tuple[dict, dict]) -> None:
            res, stats = payload
            if self.project is not None:
                self.project.record_export(
                    ExportRecord(
                        export_format=ext.lstrip("."),
                        output_path=res.get("path", str(target)),
                        file_size_bytes=int(res.get("size_bytes", 0)),
                        vertex_count=int(stats.get("vertex_count", 0)),
                        face_count=int(stats.get("face_count", 0)),
                    )
                )
            self.statusBar().showMessage(f"Exported {target}", 5000)
            QMessageBox.information(self, "Export Complete", f"Successfully exported:\n{target}")

        self._run_bg_task(
            f"export_{ext.lstrip('.')}",
            _do_export,
            on_success=_on_exported,
            busy_message=f"Exporting {target.name}…",
        )

    # --- Blender Bridge Controls ---
    def launch_blender(
        self,
        mode: BlenderMode,
        exe_override: str = "",
        on_connected: Callable[[], None] | None = None,
    ) -> None:
        exe = exe_override or self.settings.blender_executable
        if not exe:
            installs = detect_blender_installations()
            if installs:
                exe = installs[0].executable
                self.settings.blender_executable = exe
                self.settings.save()
        if not exe or not Path(exe).exists():
            QMessageBox.warning(
                self,
                "Blender Not Found",
                "Could not locate blender.exe. Please configure it in Blender Connection or Settings.",
            )
            return

        def _on_ok(ping: dict) -> None:
            self._update_blender_ui_state()
            msg = f"Connected to Blender {ping.get('blender_version', '')} ({mode.value}, PID {ping.get('pid')})"
            self.blender_page.set_status(msg)
            self.statusBar().showMessage(msg, 5000)
            if on_connected is not None:
                on_connected()

        def _on_err(err: str, tb: str) -> None:
            self._update_blender_ui_state()
            self._show_error("Failed to Launch Blender", RuntimeError(err), tb)

        self._run_bg_task(
            f"launch_blender_{mode.value}",
            lambda e=exe, m=mode: self.bridge.launch_and_connect(e, mode=m, startup_timeout=30.0),
            on_success=_on_ok,
            on_error=_on_err,
            busy_message=f"Launching Blender ({mode.value})…",
        )

    def disconnect_blender(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()

        def _on_done(_res) -> None:
            self._update_blender_ui_state()
            self.blender_page.set_status("Disconnected")
            self.statusBar().showMessage("Disconnected from Blender.", 3000)

        self._run_bg_task(
            "disconnect_blender",
            lambda: self.bridge.disconnect(graceful=True),
            on_success=_on_done,
            busy_message="Disconnecting Blender…",
        )

    def ping_blender(self) -> None:
        self._run_bg_task(
            "ping_blender",
            lambda: self.bridge.execute_tool("ping", timeout=10.0),
            on_success=lambda res: QMessageBox.information(
                self,
                "Blender Ping OK",
                f"Version: {res.get('blender_version')}\nPID: {res.get('pid')}\n"
                f"Mode: {'Background' if res.get('background') else 'Live GUI'}",
            ),
            busy_message="Pinging Blender bridge…",
        )

    def switch_blender_mode(self) -> None:
        if not self.bridge.is_connected:
            return
        if self.project is None:
            QMessageBox.information(self, "Project Required", "Open or create a project so a checkpoint can be saved before switching modes.")
            return
        target = BlenderMode.BACKGROUND if self.bridge.mode == BlenderMode.LIVE else BlenderMode.LIVE
        proj = self.project

        def _on_ok(ping: dict) -> None:
            self._update_blender_ui_state()
            self._refresh_project_tables()
            if proj.preview_glb_path.exists():
                self._load_viewport_async(proj.preview_glb_path, frame_camera=False)
            self.statusBar().showMessage(f"Switched to Blender {target.value} mode (PID {ping.get('pid')}).", 5000)

        def _on_err(err: str, tb: str) -> None:
            self._update_blender_ui_state()
            self._show_error("Mode Switch Failed", RuntimeError(err), tb)

        self._run_bg_task(
            "switch_blender_mode",
            lambda: self.bridge.switch_mode(target, proj, self.settings.blender_executable),
            on_success=_on_ok,
            on_error=_on_err,
            busy_message=f"Saving checkpoint & relaunching Blender in {target.value} mode…",
        )

    def sync_manual_edits(self) -> None:
        if not self.bridge.is_connected or self.project is None:
            QMessageBox.information(self, "Unavailable", "Requires an open project and connected Blender session.")
            return
        proj = self.project

        def _do_sync():
            chk = self.bridge.save_checkpoint(proj, label="manual_edit_sync", step_name="sync_manual_edits")
            res = self.bridge.execute_tool("export_glb", {"path": str(proj.preview_glb_path)}, timeout=60.0)
            return chk, res

        def _on_ok(payload) -> None:
            chk, res = payload
            if res.get("path") and Path(res["path"]).exists():
                self._load_viewport_async(res["path"], frame_camera=False)
            self._refresh_project_tables()
            self.statusBar().showMessage(f"Synced manual edits (checkpoint '{chk.label}').", 4000)

        self._run_bg_task("sync_manual_edits", _do_sync, on_success=_on_ok, busy_message="Syncing manual edits from Blender…")

    def run_blender_inspection(self) -> None:
        self._run_bg_task(
            "inspect_blender",
            lambda: self.bridge.execute_tool("inspect_mesh", timeout=30.0),
            on_success=lambda raw: (
                self.right_panel.update_mesh_stats(MeshStats.model_validate(raw)),
                self.statusBar().showMessage("Updated geometry inspection from Blender.", 3000),
            ),
            busy_message="Inspecting mesh in Blender…",
        )

    def run_quick_geometry_op(self, tool_name: str) -> None:
        if not self.bridge.is_connected or self.project is None:
            QMessageBox.information(self, "Unavailable", "Open a project and launch Blender first.")
            return
        proj = self.project

        def _do_op() -> Path:
            self.bridge.save_checkpoint(proj, label=f"pre_{tool_name}", step_name=tool_name)
            self.bridge.execute_tool(tool_name, {}, timeout=60.0)
            glb = proj.preview_glb_path
            self.bridge.execute_tool("export_glb", {"path": str(glb)}, timeout=60.0)
            return glb

        def _on_ok(glb: Path) -> None:
            if glb.exists():
                self._load_viewport_async(glb, frame_camera=False)
            self._refresh_project_tables()
            self.statusBar().showMessage(f"Executed {tool_name}.", 3000)

        self._run_bg_task(f"op_{tool_name}", _do_op, on_success=_on_ok, busy_message=f"Running {tool_name} in Blender…")

    # --- Progressive Medieval Potion Bottle Demo ---
    def run_potion_bottle_demo(self, auto_checkpoint: bool) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a Forge3D project first.")
            return
        if not self.bridge.is_connected:
            mode = BlenderMode(self.settings.preferred_blender_mode)
            self.launch_blender(mode, on_connected=lambda: self.run_potion_bottle_demo(auto_checkpoint))
            return
        if self._worker and self._worker.isRunning():
            QMessageBox.information(self, "Job Active", "A Blender job is already running.")
            return

        self.right_panel.reset_potion_checklist()
        preview_glb = str(self.project.preview_glb_path)
        steps = [
            (
                label,
                "potion_step",
                {"step": num, "preview_glb_path": preview_glb, "reset_if_step_1": True},
            )
            for num, label in POTION_STEP_NAMES
        ]
        self._worker = ProgressiveJobWorker(
            bridge=self.bridge,
            project=self.project,
            title="Medieval Potion Bottle (8 Steps)",
            steps=steps,
            auto_checkpoint=auto_checkpoint,
            parent=self,
        )
        self._worker.progress_changed.connect(self.bottom_panel.update_job_progress)
        self._worker.step_completed.connect(self._on_potion_step_done)
        self._worker.checkpoint_created.connect(lambda _c: self._refresh_project_tables())
        self._worker.state_changed.connect(self.control_bar.set_job_state)
        self._worker.job_finished.connect(self._on_job_finished)
        self._worker.start()

    def _on_potion_step_done(self, idx: int, _tool: str, stats: dict, preview_glb: str) -> None:
        self.right_panel.mark_potion_step_done(idx)
        if preview_glb and Path(preview_glb).exists():
            self._load_viewport_async(preview_glb, frame_camera=(idx == 1))
        if stats:
            try:
                self.right_panel.update_mesh_stats(MeshStats.model_validate(stats))
            except Exception:
                pass
        if self.project is not None:
            self.project.metadata.active_model_rel_path = str(
                self.project.preview_glb_path.relative_to(self.project.root_dir)
            )
            self.project.save()
        self._refresh_project_tables()

    def _on_job_finished(self, success: bool, message: str) -> None:
        self.bottom_panel.set_job_summary(message, completed=success)
        self.statusBar().showMessage(message, 6000)
        self._refresh_project_tables()
        if success and self.project is not None:
            self.project.prune_checkpoints(self.settings.checkpoint_retention_count)
        if not success and "cancelled" not in message.lower():
            QMessageBox.warning(self, "Job Finished with Issues", message)

    # --- Local AI Generation (Phase 2) ---
    def _load_ai_model(self, model_id: str) -> None:
        svc = ModelManagerService(Path(self.settings.models_dir))
        entry = svc.get_model(model_id)
        if entry is None:
            QMessageBox.warning(self, "Unknown Model", f"Model '{model_id}' not found in catalog.")
            return
        if entry.model_role == "vision":
            def _do_load_v() -> dict:
                ok, msg, _unl = self.gpu_manager.ensure_capacity_for("vision", entry.estimated_vram_gb * 1024.0)
                if not ok:
                    raise RuntimeError(msg)
                res = self.vision_backend.load_model(entry, Path(self.settings.models_dir))
                self.gpu_manager.mark_loaded("vision", entry.model_id, backend_id=self.vision_backend.backend_id, estimated_vram_mb=entry.estimated_vram_gb * 1024.0)
                return res

            self._run_bg_task(
                f"load_vision_{model_id}",
                _do_load_v,
                on_success=lambda res: (
                    self.model_manager_page.refresh(),
                    self.statusBar().showMessage(f"Loaded vision model {entry.display_name} in {res.get('load_seconds', 0):.1f}s.", 6000),
                ),
                busy_message=f"Loading vision model {entry.display_name}…",
            )
            return

        def _on_ok(res: dict) -> None:
            self.gpu_manager.mark_loaded("generation", entry.model_id, backend_id=self.ai_backend.backend_id, estimated_vram_mb=entry.estimated_vram_gb * 1024.0, measured_vram_mb=float(res.get("vram_allocated_mb", 0.0)))
            self.model_manager_page.refresh()
            self.right_panel.generation_panel.refresh_models()
            msg = (
                f"Loaded {entry.display_name} in {res.get('load_seconds', 0):.1f}s "
                f"(VRAM alloc: {res.get('vram_allocated_mb', 0):.0f} MiB, free: {res.get('vram_free_mb', 0):.0f} MiB)."
            )
            logger.info(msg)
            self.statusBar().showMessage(msg, 6000)
            QMessageBox.information(self, "Model Loaded", msg)

        def _do_load_g() -> dict:
            ok, msg, _unl = self.gpu_manager.ensure_capacity_for("generation", entry.estimated_vram_gb * 1024.0)
            if not ok:
                raise RuntimeError(msg)
            return self.ai_backend.load_model(
                entry,
                Path(self.settings.models_dir),
                low_vram_offload=self.settings.low_vram_cpu_offload,
            )

        self._run_bg_task(
            f"load_model_{model_id}",
            _do_load_g,
            on_success=_on_ok,
            busy_message=f"Loading {entry.display_name} into VRAM…",
        )

    def _unload_ai_model(self) -> None:
        def _on_ok(res: dict) -> None:
            self.gpu_manager.mark_unloaded("generation")
            self.gpu_manager.mark_unloaded("vision")
            self.model_manager_page.refresh()
            self.right_panel.generation_panel.refresh_models()
            msg = f"Unloaded AI models (VRAM free: {res.get('vram_free_mb', 'n/a')} MiB)."
            logger.info(msg)
            self.statusBar().showMessage(msg, 5000)

        def _do_unload() -> dict:
            r = self.ai_backend.unload_model()
            self.vision_backend.unload_model()
            return r

        self._run_bg_task(
            "unload_ai_model",
            _do_unload,
            on_success=_on_ok,
            busy_message="Unloading AI models from VRAM…",
        )

    def start_ai_generation(self, params: GenerationParams) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project first.")
            return
        if self._gen_worker and self._gen_worker.isRunning():
            QMessageBox.information(self, "Generation Active", "An AI generation job is already running.")
            return
        svc = ModelManagerService(Path(self.settings.models_dir))
        entry = svc.get_model(params.model_id)
        if entry is None or not entry.installed:
            QMessageBox.warning(self, "Model Not Installed", "Install the selected model in Model Manager first.")
            return

        self.right_panel.generation_panel.set_running(True)
        self.control_bar.set_job_state("running")
        self._gen_worker = GenerationJobWorker(
            backend=self.ai_backend,
            model_entry=entry,
            models_dir=Path(self.settings.models_dir),
            project=self.project,
            params=params,
            blender_bridge=self.bridge,
            blender_executable=self.settings.blender_executable,
            parent=self,
        )
        self._gen_worker.state_changed.connect(self._on_gen_state_changed)
        self._gen_worker.progress_updated.connect(self._on_gen_progress)
        self._gen_worker.candidate_ready.connect(self._on_gen_candidate_ready)
        self._gen_worker.blender_session_changed.connect(self._update_blender_ui_state)
        self._gen_worker.log_line.connect(lambda line: logger.info(line))
        self._gen_worker.finished_job.connect(self._on_gen_finished)
        self._gen_worker.start()

    def _on_gen_state_changed(self, state: str, message: str) -> None:
        self.right_panel.generation_panel.update_state(state, message)
        self.statusBar().showMessage(message, 4000)
        if state in ("running_inference", "extracting_geometry", "loading_model", "preparing_references"):
            self.control_bar.set_job_state("running")
        elif state in ("completed", "cancelled", "failed"):
            self.control_bar.set_job_state(state)

    def _on_gen_progress(
        self,
        step: int,
        total: int,
        indeterminate: bool,
        elapsed: float,
        vram_mb: float,
        peak_vram_mb: float,
    ) -> None:
        self.right_panel.generation_panel.update_progress(step, total, indeterminate, elapsed, vram_mb, peak_vram_mb)
        eta: float | None = None
        if not indeterminate and total > 0 and 0 < step < total and elapsed > 0.5:
            eta = (elapsed / step) * (total - step)
        elif not indeterminate and total > 0 and step >= total:
            eta = 0.0
        self.bottom_panel.update_job_progress(
            step,
            0 if indeterminate else total,
            self.right_panel.generation_panel.state_lbl.text(),
            elapsed,
            eta,
        )

    def _on_gen_candidate_ready(self, cand: CandidateResult) -> None:
        self._load_viewport_async(cand.raw_mesh_path, frame_camera=True)
        self._refresh_project_tables()

    def _on_gen_finished(self, result: GenerationJobResult) -> None:
        self.right_panel.generation_panel.set_running(False)
        self.right_panel.generation_panel.finish_progress(
            ok=result.ok,
            cancelled=result.cancelled,
            elapsed=result.elapsed_seconds,
            peak_vram_mb=result.peak_vram_mb,
        )
        self.bottom_panel.set_job_summary(result.message, completed=result.ok, elapsed=result.elapsed_seconds)
        self._update_blender_ui_state()
        self._refresh_project_tables()
        self.model_manager_page.refresh()
        self.right_panel.generation_panel.refresh_models()
        if result.ok:
            self.control_bar.set_job_state("completed")
            self.statusBar().showMessage(result.message, 8000)
            if result.warnings and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                QMessageBox.warning(
                    self,
                    "Generation Saved with Blender Warning",
                    "Your generated mesh was saved and loaded in Forge3D, "
                    "but a Blender post-import step encountered an error:\n\n"
                    + "\n".join(result.warnings),
                )
        elif result.cancelled:
            self.control_bar.set_job_state("cancelled")
            self.statusBar().showMessage(result.message, 6000)
        else:
            self.control_bar.set_job_state("failed")
            if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
                QMessageBox.warning(self, "AI Generation Failed", result.message)

    def _compare_candidate_in_viewport(self, mesh_path: str) -> None:
        p = Path(mesh_path)
        if not p.exists():
            return
        self.viewport_panel.viewport.load_compare_model_async(
            p,
            on_loaded=lambda _m: (
                self.viewport_panel.viewport.set_compare_mode("split"),
                self.viewport_panel.compare_mode_combo.setCurrentIndex(2),
            ),
            on_error=lambda err: self._show_error("Compare Failed", RuntimeError(err)),
        )

    def _import_candidate_into_blender(self, mesh_path: str) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project", "Open a project first.")
            return
        if not self.bridge.is_connected:
            mode = BlenderMode(self.settings.preferred_blender_mode)
            self.launch_blender(mode, on_connected=lambda: self._import_candidate_into_blender(mesh_path))
            return
        proj = self.project

        def _do_import():
            self.bridge.execute_tool(
                "import_generated_asset",
                {
                    "path": mesh_path,
                    "collection_name": "Forge3D_Generated",
                    "assign_clay_material": True,
                },
                timeout=60.0,
            )
            return self.bridge.save_checkpoint(proj, label="ai_import", step_name=Path(mesh_path).stem)

        def _on_ok(chk: CheckpointRecord) -> None:
            self._refresh_project_tables()
            self.statusBar().showMessage(f"Imported into Forge3D_Generated & saved checkpoint '{chk.label}'.", 5000)

        self._run_bg_task("import_candidate_blender", _do_import, on_success=_on_ok, busy_message="Importing candidate into Blender…")

    def _create_cleaned_candidate_copy(self, rec: GenerationRecord) -> None:
        if self.project is None:
            return
        raw = Path(rec.raw_mesh_path)
        if not raw.exists():
            QMessageBox.warning(self, "Missing Mesh", f"Raw mesh not found:\n{raw}")
            return
        dest = self.project.source_meshes_dir / f"{raw.stem}_clean.glb"
        proj = self.project

        def _on_ok(report) -> None:
            rec.working_mesh_path = str(dest)
            rec.validation_json = report.model_dump_json()
            proj.record_generation(rec)
            self._load_viewport_async(dest, frame_camera=True)
            self._refresh_project_tables()
            QMessageBox.information(
                self,
                "Cleaned Working Copy Created",
                f"Original raw mesh preserved untouched:\n{raw.name}\n\n"
                f"Working copy saved:\n{dest.name}\n"
                f"Vertices: {report.vertex_count:,}  |  Triangles: {report.triangle_count:,}\n"
                f"Components: {report.disconnected_components}  |  Degenerate: {report.degenerate_face_count}",
            )

        self._run_bg_task(
            "create_cleaned_copy",
            lambda: create_optional_cleaned_copy(raw, dest),
            on_success=_on_ok,
            busy_message=f"Creating cleaned copy of {raw.name}…",
        )

    # --- Live Interruption Controls ---
    def pause_job(self) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.pause()
            self.statusBar().showMessage("Refine pause requested — pausing after current step.", 4000)
        if self._worker and self._worker.isRunning():
            self._worker.pause()
            self.statusBar().showMessage("Pause requested — pausing before next step.", 4000)

    def resume_job(self) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.resume()
            self.statusBar().showMessage("Resumed refinement session.", 4000)
        if self._worker and self._worker.isRunning():
            self._worker.resume()
            self.statusBar().showMessage("Resumed job execution.", 4000)

    def stop_job(self) -> None:
        if self._workflow_worker and self._workflow_worker.isRunning():
            self.cancel_asset_workflow()
            self.control_bar.set_job_state("cancelling")
            self.statusBar().showMessage("Workflow cancellation requested — halting at next safe boundary.", 4000)
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.cancel()
            self.statusBar().showMessage("Refine stop requested — halting at next safe boundary.", 4000)
        if self._gen_worker and self._gen_worker.isRunning():
            self._gen_worker.cancel()
            self.statusBar().showMessage("AI generation cancellation requested…", 4000)
        if self._reg_gen_worker and self._reg_gen_worker.isRunning():
            self._reg_gen_worker.cancel()
            self.statusBar().showMessage("Regional component generation cancellation requested…", 4000)
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self.statusBar().showMessage("Stop requested — halting at next safe opportunity.", 4000)

    def emergency_stop(self) -> None:
        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.cancel()
        if self._gen_worker and self._gen_worker.isRunning():
            self._gen_worker.cancel()
        if self._reg_gen_worker and self._reg_gen_worker.isRunning():
            self._reg_gen_worker.cancel()
        if self._insp_worker and self._insp_worker.isRunning():
            self._insp_worker.cancel()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
        killed_bl = self.bridge.emergency_stop() + self.render_worker.emergency_stop()
        self.cancel_asset_workflow()
        killed_ai = self.ai_backend.emergency_stop()
        killed_vis = self.vision_backend.emergency_stop()
        self.gpu_manager.mark_unloaded("generation")
        self.gpu_manager.mark_unloaded("vision")
        self._update_blender_ui_state()
        self.right_panel.generation_panel.set_running(False)
        self.right_panel.generation_panel.finish_progress(ok=False, cancelled=True)
        self.right_panel.inspection_panel.set_running(False)
        self.right_panel.refine_panel.set_running(False)
        self.right_panel.refine_panel.update_worker_telemetry(self.render_worker.telemetry())
        self.bottom_panel.set_job_summary("Cancelled by Emergency Stop.", completed=False)
        self.model_manager_page.refresh()
        self.right_panel.generation_panel.refresh_models()
        self.control_bar.set_job_state("cancelled")
        msg = (
            f"Emergency Stop terminated {killed_bl} Blender, {killed_ai} AI gen, and "
            f"{killed_vis} vision worker process(es). Last checkpoint preserved."
        )
        logger.warning(msg)
        self.statusBar().showMessage(msg, 6000)

    # --- Checkpoints ---
    def save_manual_checkpoint(self) -> None:
        if self.project is None or not self.bridge.is_connected:
            QMessageBox.information(self, "Unavailable", "Open a project and connect Blender first.")
            return
        proj = self.project
        self._run_bg_task(
            "save_checkpoint",
            lambda: self.bridge.save_checkpoint(proj, label="manual_checkpoint", step_name="manual"),
            on_success=lambda chk: (
                self._refresh_project_tables(),
                self.statusBar().showMessage(f"Saved checkpoint: {chk.label}", 4000),
            ),
            busy_message="Saving Blender checkpoint…",
        )

    def restore_selected_or_latest_checkpoint(self) -> None:
        if self.project is None:
            return
        chks = self.project.db.list_checkpoints(limit=1)
        if not chks:
            QMessageBox.information(self, "No Checkpoints", "No saved checkpoints exist for this project.")
            return
        self.restore_checkpoint(chks[0])

    def restore_checkpoint(self, chk: CheckpointRecord) -> None:
        if self.project is None or not self.bridge.is_connected:
            QMessageBox.information(self, "Unavailable", "Open a project and connect Blender first.")
            return
        proj = self.project

        def _on_ok(res: dict) -> None:
            glb = res.get("preview_glb_path")
            if glb and Path(glb).exists():
                self._load_viewport_async(glb, frame_camera=False)
            if res.get("stats"):
                self.right_panel.update_mesh_stats(MeshStats.model_validate(res["stats"]))
            self.statusBar().showMessage(f"Restored checkpoint '{chk.label}'.", 4000)

        self._run_bg_task(
            "restore_checkpoint",
            lambda: self.bridge.restore_checkpoint(chk, proj),
            on_success=_on_ok,
            busy_message=f"Restoring checkpoint '{chk.label}'…",
        )

    def open_checkpoint_in_live_blender(self, chk: CheckpointRecord) -> None:
        exe = self.settings.blender_executable
        if not exe or not Path(exe).exists():
            QMessageBox.warning(self, "Blender Not Found", "Configure Blender executable in Settings first.")
            return
        self._run_bg_task(
            "open_checkpoint_live",
            lambda: self.bridge.launch_and_connect(exe, mode=BlenderMode.LIVE, blend_file=Path(chk.blend_path)),
            on_success=lambda _p: (
                self._update_blender_ui_state(),
                self.statusBar().showMessage(f"Opened checkpoint '{chk.label}' in Live Blender.", 5000),
            ),
            busy_message=f"Opening '{chk.label}' in Live Blender…",
        )

    def run_blender_selftest(self) -> None:
        exe = self.settings.blender_executable
        if not exe or not Path(exe).exists():
            QMessageBox.warning(self, "Blender Not Found", "No Blender executable detected.")
            return

        def _do_test() -> tuple[dict, dict]:
            tmp_bridge = BlenderBridge()
            ping = tmp_bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
            stats = tmp_bridge.execute_tool("inspect_mesh", timeout=20.0)
            tmp_bridge.disconnect(graceful=True)
            return ping, stats

        def _on_ok(payload: tuple[dict, dict]) -> None:
            ping, stats = payload
            QMessageBox.information(
                self,
                "Blender Self-Test Passed",
                f"Version: {ping.get('blender_version')}\n"
                f"Mode: Background Headless IPC\n"
                f"Scene Objects: {stats.get('object_count')}\n"
                f"Shutdown: Clean",
            )

        self._run_bg_task("blender_selftest", _do_test, on_success=_on_ok, busy_message="Running Blender bridge self-test…")

    # --- Settings / Telemetry / Layout ---
    def _update_blender_ui_state(self) -> None:
        self.control_bar.set_blender_status(
            self.bridge.is_connected,
            self.bridge.mode.value if self.bridge.mode else None,
            self.bridge.owned_pid,
        )

    def _on_hardware_snapshot(self, snap: HardwareSnapshot) -> None:
        self.bottom_panel.update_hardware(snap)
        self.right_panel.workflow_panel.update_hardware_telemetry(snap)

    def _on_blender_path_changed(self, exe: str) -> None:
        self.settings.blender_executable = exe
        self.settings.save()

    def _on_settings_saved(self, new_settings: AppSettings) -> None:
        self.settings = new_settings
        self.ai_backend.worker_python = new_settings.resolve_ai_worker_python()
        self.bottom_panel.set_vram_budget(new_settings.gpu_vram_budget_mb)
        self.gpu_manager.budget_mb = float(new_settings.gpu_vram_budget_mb)
        self.gpu_manager.reserve_mb = float(new_settings.gpu_vram_reserve_mb)
        self.render_worker.configure(
            blender_executable=new_settings.blender_executable,
            max_rss_mb=float(new_settings.render_worker_max_rss_mb),
            max_jobs=int(new_settings.render_worker_max_jobs),
            idle_timeout_s=float(new_settings.render_worker_idle_timeout_s),
        )
        self.refine_session.blender_executable = new_settings.blender_executable
        self.right_panel.refine_panel.settings = new_settings
        self.right_panel.refine_panel.update_worker_telemetry(self.render_worker.telemetry())
        self.library_page.settings = new_settings
        self.model_manager_page.settings = new_settings
        self.model_manager_page.refresh()
        self.right_panel.generation_panel.settings = new_settings
        self.right_panel.generation_panel.refresh_models()
        self.blender_page.settings = new_settings

    def _restore_layout(self) -> None:
        if self.settings.window_geometry_b64:
            try:
                self.restoreGeometry(QByteArray(base64.b64decode(self.settings.window_geometry_b64)))
            except Exception:
                pass
        if self.settings.window_state_b64:
            try:
                self.restoreState(QByteArray(base64.b64decode(self.settings.window_state_b64)))
            except Exception:
                pass

    def reset_layout(self) -> None:
        self.left_panel.setVisible(True)
        self.right_panel.setVisible(True)
        self.bottom_panel.setVisible(True)
        self.h_splitter.setSizes([240, 720, 360])
        self.v_splitter.setSizes([600, 195])

    # --- Phase 4.5A Universal Component Workspace Handlers ---
    def _init_component_workspace_for(self, mesh_path: Path) -> None:
        if self.project is None:
            return
        try:
            self._component_mgr = ComponentWorkspaceManager(self.project)
            self._assembly_service = AssemblyService(self._component_mgr)
            self._assembly_graph = self._component_mgr.init_or_load_assembly(mesh_path)
            intact, _exp, _act = self._component_mgr.verify_original_intact(self._assembly_graph)
            self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=intact)
        except Exception as exc:
            logger.warning("Could not initialize component workspace for %s: %s", mesh_path, exc)

    def _refresh_components_ui(self) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        intact, _exp, _act = self._component_mgr.verify_original_intact(self._assembly_graph)
        self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=intact)
        self._on_component_cut_spec_changed(self.right_panel.components_panel.build_cut_spec())

    def _on_viewport_surface_point_picked(self, pt_gltf: list) -> None:
        if len(pt_gltf) == 3:
            pt_bl = gltf_point_to_blender(pt_gltf)
            self.right_panel.components_panel.set_picked_point_blender(pt_bl)

    def _on_component_cut_spec_changed(self, cut_spec: RegionCutSpec) -> None:
        stats = self.viewport_panel.viewport.current_stats
        diag = 2.0
        if stats and len(stats.dimensions) == 3:
            dx, dy, dz = stats.dimensions
            diag = max(0.2, (dx * dx + dy * dy + dz * dz) ** 0.5)
        sockets = list(self._assembly_graph.sockets.values()) if self._assembly_graph else []
        lines = build_cut_spec_gizmo_lines(cut_spec, scene_diag=diag, sockets=sockets)
        self.viewport_panel.viewport.set_component_gizmo_overlays(lines)

        prot_boxes = []
        for b in cut_spec.protected_aabbs:
            bmin, bmax = b.get("min"), b.get("max")
            if bmin and bmax and len(bmin) == 3 and len(bmax) == 3:
                prot_boxes.append(blender_aabb_to_gltf(bmin, bmax))
        self.viewport_panel.viewport.set_region_overlays(protected_boxes=prot_boxes)

    def _apply_assembly_visibility_to_viewport(self, *, selected_cid: str = "", frame_visible: bool = False) -> bool:
        """Apply exact per-submesh visibility, selection highlight & pivot overlays to GLViewportWidget."""
        vp = self.viewport_panel.viewport
        if self._assembly_graph is None or not vp.submesh_names:
            return False
        from forge3d.components.assembly_graph import resolve_component_glb_nodes

        avail = vp.submesh_names
        # Build visibility mask strictly from nodes whose `visible` flag is True
        visible_nodes: set[str] = set()
        any_hidden = False
        isolated_cid = ""
        for cid, node in self._assembly_graph.nodes.items():
            if node.isolated:
                isolated_cid = cid
            if not node.visible:
                any_hidden = True
        if isolated_cid:
            visible_nodes = resolve_component_glb_nodes(
                self._assembly_graph, isolated_cid, avail, include_descendants=False
            )
            if not visible_nodes:
                visible_nodes = resolve_component_glb_nodes(
                    self._assembly_graph, isolated_cid, avail, include_descendants=True
                )
        elif any_hidden:
            for cid, node in self._assembly_graph.nodes.items():
                if node.visible:
                    visible_nodes.update(
                        resolve_component_glb_nodes(self._assembly_graph, cid, avail, include_descendants=False)
                    )
        else:
            visible_nodes = set(avail)

        vp.set_submesh_visibility(None if (not isolated_cid and not any_hidden) else visible_nodes)

        sel_id = selected_cid or self.right_panel.components_panel._selected_component_id
        sel_nodes: set[str] = set()
        if sel_id and sel_id in self._assembly_graph.nodes:
            sel_nodes = resolve_component_glb_nodes(self._assembly_graph, sel_id, avail, include_descendants=False)
        vp.set_selected_submeshes(sel_nodes)

        # Build pivot & socket gizmo overlays (Blender Z-up -> glTF Y-up)
        pivots: list[dict[str, object]] = []
        for cid, node in self._assembly_graph.nodes.items():
            p_bl = node.local_transform.position if node.local_transform else [0.0, 0.0, 0.0]
            if node.articulation and node.articulation.pivot_blender:
                ap = node.articulation.pivot_blender
                if any(abs(v) > 1e-5 for v in ap):
                    p_bl = ap
            pos_gl = [float(p_bl[0]), float(p_bl[2]), -float(p_bl[1])]
            axis_gl = None
            if node.articulation and node.articulation.articulation_type != "none":
                ax = node.articulation.axis_blender
                axis_gl = [float(ax[0]), float(ax[2]), -float(ax[1])]
            pivots.append({"position": pos_gl, "axis": axis_gl, "size": 0.12})
        vp.set_pivot_socket_overlays(pivots)

        if frame_visible and visible_nodes:
            vp.frame_submeshes(visible_nodes)
        return bool(visible_nodes or isolated_cid or any_hidden)

    def _on_viewport_submesh_clicked(self, submesh_name: str) -> None:
        if self._assembly_graph is None:
            return
        from forge3d.components.assembly_graph import resolve_component_for_glb_node

        vp = self.viewport_panel.viewport
        cid = resolve_component_for_glb_node(self._assembly_graph, submesh_name, vp.submesh_names)
        if cid:
            cp = self.right_panel.components_panel
            cp._selected_component_id = cid
            # Select matching tree item without triggering reload cascade
            stack = [cp.tree.topLevelItem(i) for i in range(cp.tree.topLevelItemCount())]
            while stack:
                it = stack.pop()
                if it is None:
                    continue
                if it.data(0, Qt.ItemDataRole.UserRole) == cid:
                    cp.tree.blockSignals(True)
                    cp.tree.setCurrentItem(it)
                    cp.tree.blockSignals(False)
                    cp._populate_selected_component()
                    break
                for j in range(it.childCount()):
                    stack.append(it.child(j))
            self._apply_assembly_visibility_to_viewport(selected_cid=cid)

    def _is_same_assembly_mesh_loaded(self, target_p: Path | None) -> bool:
        """Return True if the viewport already holds `target_p` (or its identical master export copy)."""
        vp = self.viewport_panel.viewport
        cur_s = vp.current_model_path
        if target_p is None or not cur_s:
            return False
        cur_p = Path(cur_s).resolve()
        tgt = target_p.resolve()
        if cur_p == tgt:
            return True
        if self._assembly_graph and self._assembly_graph.assembled_master_sha256 and self.project:
            try:
                if cur_p.stat().st_size == tgt.stat().st_size:
                    from forge3d.refinement.sandbox import compute_file_sha256

                    return compute_file_sha256(cur_p) == self._assembly_graph.assembled_master_sha256
            except OSError:
                return False
        return False

    def _on_component_selected(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        if node.cut_spec is not None:
            self._on_component_cut_spec_changed(node.cut_spec)
        target_p = resolve_project_path(self.project, node.active_mesh_rel_path).resolve() if node.active_mesh_rel_path else None
        if target_p is not None and target_p.exists() and not self._is_same_assembly_mesh_loaded(target_p):
            self._load_viewport_async(target_p, frame_camera=False, apply_assembly_visibility=True)
        else:
            self._apply_assembly_visibility_to_viewport(selected_cid=component_id)

    def _on_component_isolate(self, component_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        self._component_mgr.isolate_component(self._assembly_graph, component_id)
        node = self._assembly_graph.nodes.get(component_id)
        vp = self.viewport_panel.viewport
        # If component owns a dedicated standalone mesh file, load it; otherwise mask master GLB submeshes!
        if self.project and node and node.isolated_mesh_rel_path:
            iso_p = resolve_project_path(self.project, node.isolated_mesh_rel_path)
            if iso_p.exists():
                self._load_viewport_async(iso_p, frame_camera=True, apply_assembly_visibility=False)
                self._refresh_components_ui()
                return
        target_p = resolve_project_path(self.project, node.active_mesh_rel_path).resolve() if (self.project and node and node.active_mesh_rel_path) else None
        if target_p is not None and target_p.exists() and not self._is_same_assembly_mesh_loaded(target_p):
            self._load_viewport_async(target_p, frame_camera=False, apply_assembly_visibility=True)
        else:
            self._apply_assembly_visibility_to_viewport(selected_cid=component_id, frame_visible=True)
        self._refresh_components_ui()
        vis = vp.visible_and_selected_stats()
        self.statusBar().showMessage(
            f"Isolated '{node.name if node else component_id}': {vis['visible_tris']:,} / {vis['total_tris']:,} tris ({vis['visible_parts']} part(s)).",
            4500,
        )

    def _on_component_show_all(self) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        self._component_mgr.restore_all_visibility(self._assembly_graph)
        vp = self.viewport_panel.viewport
        master_rel = self._assembly_graph.assembled_master_rel_path
        if not master_rel:
            root_node = self._assembly_graph.nodes.get(self._assembly_graph.root_component_id)
            master_rel = root_node.active_mesh_rel_path if root_node else ""
        target_p = resolve_project_path(self.project, master_rel).resolve() if (self.project and master_rel) else None
        if target_p is not None and target_p.exists() and not self._is_same_assembly_mesh_loaded(target_p):
            self._load_viewport_async(target_p, frame_camera=True, apply_assembly_visibility=True)
        else:
            vp.set_submesh_visibility(None)
            vp.set_selected_submeshes(set())
            vp.frame_model()
        self._refresh_components_ui()

    def _on_component_toggle_vis(self, component_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        self._component_mgr.toggle_visibility(self._assembly_graph, component_id, not node.visible)
        self._apply_assembly_visibility_to_viewport(selected_cid=component_id)
        self._refresh_components_ui()

    def _on_component_restore_original(self) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        src_rel = self._assembly_graph.original_source_rel_path
        if not src_rel:
            return
        p = resolve_project_path(self.project, src_rel)
        if p.exists():
            self._load_viewport_async(p, frame_camera=True)
            self.viewport_panel.viewport.set_component_gizmo_overlays(None)
            self.statusBar().showMessage(f"Viewing untouched original asset: {p.name}", 4000)

    def _on_component_save_version(self, component_id: str, label: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        try:
            ver = self._component_mgr.save_component_version(self._assembly_graph, component_id, label)
            self._refresh_components_ui()
            self.statusBar().showMessage(f"Saved component version '{ver.label}'.", 4000)
        except Exception as exc:
            self._show_error("Save Component Version Failed", exc)

    def _on_component_reopen_version(self, component_id: str, version_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None or self.project is None:
            return
        try:
            node = self._component_mgr.reopen_component_version(self._assembly_graph, component_id, version_id)
            p = resolve_project_path(self.project, node.active_mesh_rel_path)
            if p.exists():
                self._load_viewport_async(p, frame_camera=True)
            self._refresh_components_ui()
            self.statusBar().showMessage("Restored saved component version.", 4000)
        except Exception as exc:
            self._show_error("Reopen Version Failed", exc)

    def _on_component_preview_region(self, cut_spec: RegionCutSpec) -> None:
        if self.project is None or self._assembly_graph is None:
            QMessageBox.information(self, "No Active Asset", "Open a project with a 3D asset first.")
            return
        root_node = self._assembly_graph.nodes.get(self._assembly_graph.root_component_id)
        if not root_node or not root_node.raw_mesh_rel_path:
            return
        src_glb = resolve_project_path(self.project, root_node.active_mesh_rel_path or root_node.raw_mesh_rel_path)
        prev_glb = self.project.assemblies_dir / "_region_preview.glb"
        cp = self.right_panel.components_panel
        cp.set_selection_status("Computing non-destructive region preview in Blender…")

        def _work():
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            self.render_worker.execute_tool("reset_scene", {})
            self.render_worker.execute_tool("import_model", {"path": str(src_glb), "merge_vertices": False})
            return self.render_worker.execute_tool(
                "preview_region_selection",
                {
                    "cut_spec": cut_spec.model_dump(mode="json"),
                    "preview_glb_path": str(prev_glb),
                    "export_normals": False,
                },
            )

        def _ok(res: dict[str, Any]) -> None:
            cp.set_selection_status(
                f"Preview: {res['selected_face_count']:,} sel faces, {res['base_face_count']:,} base faces, "
                f"{res['protected_breach_count']} protected breaches."
            )
            if res.get("preview_glb_path") and Path(res["preview_glb_path"]).exists():
                self._load_viewport_async(Path(res["preview_glb_path"]), frame_camera=False)
                self.viewport_panel.viewport.set_shading_mode("material")

        self._run_bg_task(
            "Component Region Preview",
            _work,
            _ok,
            lambda e, tb: (cp.set_selection_status(f"Preview failed: {e}"), self._show_error("Region Preview Failed", RuntimeError(e), tb)),
        )

    def _on_component_extract(self, name: str, role_tag: str, assembly_mode: str, cut_spec: RegionCutSpec) -> None:
        if self.project is None or self._component_mgr is None or self._assembly_graph is None:
            return
        root_node = self._assembly_graph.nodes.get(self._assembly_graph.root_component_id)
        if not root_node or not root_node.raw_mesh_rel_path:
            return
        src_glb = resolve_project_path(self.project, root_node.active_mesh_rel_path or root_node.raw_mesh_rel_path)
        tmp_dir = self.project.assemblies_dir / "_extract_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        ext_glb = tmp_dir / "extracted.glb"
        base_glb = tmp_dir / "trimmed_base.glb"
        cp = self.right_panel.components_panel
        cp.set_selection_status(f"Extracting '{name}' non-destructively…")

        def _work():
            from forge3d.inspection.geometry import inspect_glb_attributes

            has_n = bool(inspect_glb_attributes(src_glb).get("has_normals", False))
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            self.render_worker.execute_tool("reset_scene", {})
            self.render_worker.execute_tool("import_model", {"path": str(src_glb), "merge_vertices": False})
            return self.render_worker.execute_tool(
                "extract_component_region",
                {
                    "cut_spec": cut_spec.model_dump(mode="json"),
                    "extracted_glb_path": str(ext_glb),
                    "trimmed_base_glb_path": str(base_glb),
                    "export_normals": has_n,
                },
            )

        def _ok(res: dict[str, Any]) -> None:
            from forge3d.components.schemas import BoundaryMetrics, FloatingComponentAudit

            node, sock = self._component_mgr.record_extraction(
                self._assembly_graph,
                component_name=name,
                role_tag=role_tag,
                assembly_mode=assembly_mode,  # type: ignore[arg-type]
                cut_spec=cut_spec,
                extracted_glb_path=Path(res["extracted_glb_path"]),
                trimmed_base_glb_path=Path(res["trimmed_base_glb_path"]),
                socket_name=f"{role_tag}_mount",
                socket_origin_blender=res["socket_origin_blender"],
                socket_normal_blender=res["socket_normal_blender"],
                interface_radius=float(res["interface_radius"]),
                extracted_boundary=BoundaryMetrics.model_validate(res["extracted_boundary_metrics"]),
                base_boundary=BoundaryMetrics.model_validate(res["base_boundary_metrics"]),
                floating_audit=[FloatingComponentAudit.model_validate(x) for x in (res.get("floating_audit") or [])],
                metrics={"selected_faces": res["selected_face_count"], "base_faces": res["base_face_count"]},
            )
            cp.set_selection_status(
                f"Extracted '{node.name}' ({res['selected_face_count']:,} faces) + socket '{sock.name}'. Original intact."
            )
            self._refresh_components_ui()
            ext_p = resolve_project_path(self.project, node.active_mesh_rel_path)
            if ext_p.exists():
                self._load_viewport_async(ext_p, frame_camera=True)

        self._run_bg_task(
            f"Extract {name}",
            _work,
            _ok,
            lambda e, tb: (cp.set_selection_status(f"Extract failed: {e}"), self._show_error("Extraction Failed", RuntimeError(e), tb)),
        )

    def _on_component_add_dedicated_refs(self, component_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Dedicated High-Res Component References",
            "",
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not files:
            return
        slot_map = infer_slot_map_from_paths(files)
        if not slot_map:
            slot_map = {"front": Path(files[0])}
        try:
            added = assign_dedicated_component_references(self._component_mgr, self._assembly_graph, component_id, slot_map)
            self._refresh_components_ui()
            self.statusBar().showMessage(f"Assigned {len(added)} dedicated reference(s).", 4000)
        except Exception as exc:
            self._show_error("Assign Dedicated References Failed", exc)

    def _on_component_auto_crop_refs(self, component_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        cut = node.cut_spec or self.right_panel.components_panel.build_cut_spec()
        cx, cy, cz = cut.box_center if cut.selection_mode == "oriented_box" else cut.plane_origin
        ex, ey, ez = cut.box_extents if cut.selection_mode == "oriented_box" else [0.8, 0.8, 0.8]
        r_aabb = ([cx - ex * 0.5, cy - ey * 0.5, cz - ez * 0.5], [cx + ex * 0.5, cy + ey * 0.5, cz + ez * 0.5])
        f_aabb = ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        try:
            created = auto_crop_component_references(self._component_mgr, self._assembly_graph, component_id, r_aabb, f_aabb)
            self._refresh_components_ui()
            self.statusBar().showMessage(f"Created {len(created)} auto-cropped reference(s) (preliminary).", 4000)
        except Exception as exc:
            self._show_error("Auto-Crop References Failed", exc)

    def _on_component_replace_ref_slot(self, component_id: str, slot: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select Dedicated {slot.title()} Reference",
            "",
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not path:
            return
        try:
            replace_component_reference(self._component_mgr, self._assembly_graph, component_id, slot, path, is_dedicated=True)
            self._refresh_components_ui()
        except Exception as exc:
            self._show_error("Replace Reference Failed", exc)

    def _on_component_clear_refs(self, component_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        clear_component_references(self._component_mgr, self._assembly_graph, component_id)
        self._refresh_components_ui()

    def _on_component_generate(self, component_id: str, params_dict: dict[str, Any]) -> None:
        if self._component_mgr is None or self._assembly_graph is None or self.project is None:
            return
        if self._reg_gen_worker and self._reg_gen_worker.isRunning():
            return
        svc = ModelManagerService(Path(self.settings.models_dir))
        entry = svc.get_model("hunyuan3d-2mv")
        if entry is None:
            QMessageBox.warning(self, "Model Missing", "Hunyuan3D-2mv is not registered in the Model Manager.")
            return
        node = self._assembly_graph.nodes.get(component_id)
        input_mode = "multiview" if (node and len({r.view_slot for r in node.references}) >= 2) else "single"
        params = ComponentGenerationParams(
            input_mode=input_mode,  # type: ignore[arg-type]
            octree_resolution=int(params_dict.get("octree_resolution", 380)),
            num_inference_steps=int(params_dict.get("num_inference_steps", 45)),
            seed=int(params_dict.get("seed", 42)),
            candidate_count=int(params_dict.get("candidate_count", 1)),
            low_vram_offload=False,
            auto_unload_model=True,
        )
        cp = self.right_panel.components_panel
        cp.set_generation_running(True, "Starting regional component generation…")
        self._reg_gen_worker = RegionalGenerationWorker(
            mgr=self._component_mgr,
            graph=self._assembly_graph,
            component_id=component_id,
            backend=self.ai_backend,
            model_entry=entry,
            models_dir=Path(self.settings.models_dir),
            params=params,
            gpu_manager=self.gpu_manager,
            parent=self,
        )
        self._reg_gen_worker.progress_updated.connect(cp.update_generation_progress)
        self._reg_gen_worker.candidate_generated.connect(lambda _c: self._refresh_components_ui())
        self._reg_gen_worker.finished_generation.connect(self._on_component_generate_finished)
        self._reg_gen_worker.start()

    def _on_component_cancel_generate(self) -> None:
        if self._reg_gen_worker and self._reg_gen_worker.isRunning():
            self._reg_gen_worker.cancel()

    def _on_component_generate_finished(self, ok: bool, msg: str, _cands: object) -> None:
        cp = self.right_panel.components_panel
        cp.set_generation_running(False)
        cp.set_candidate_info(msg)
        self._refresh_components_ui()
        if not ok:
            self.statusBar().showMessage(f"Regional generation stopped: {msg}", 5000)

    def _on_component_import_external(self, component_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import External Component Mesh",
            "",
            "3D Meshes (*.glb *.gltf *.obj *.stl)",
        )
        if not path:
            return
        try:
            cand = self._component_mgr.import_external_candidate(self._assembly_graph, component_id, path)
            self._refresh_components_ui()
            self.right_panel.components_panel.set_candidate_info(
                f"Imported '{cand.label}' ({cand.vertex_count:,} verts, {cand.triangle_count:,} tris)."
            )
        except Exception as exc:
            self._show_error("Import External Component Failed", exc)

    def _find_cand_path(self, component_id: str, candidate_id: str) -> Path | None:
        if self.project is None or self._assembly_graph is None:
            return None
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return None
        cand = next((c for c in node.candidates if c.candidate_id == candidate_id), None)
        if cand is None:
            return None
        p = resolve_project_path(self.project, cand.working_mesh_rel_path or cand.raw_mesh_rel_path)
        return p if p.exists() else None

    def _on_component_load_candidate(self, component_id: str, candidate_id: str) -> None:
        p = self._find_cand_path(component_id, candidate_id)
        if p is not None:
            self._load_viewport_async(p, frame_camera=True)

    def _on_component_compare_candidate(self, component_id: str, candidate_id: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        cand_p = self._find_cand_path(component_id, candidate_id)
        if node is None or cand_p is None:
            return
        orig_p = resolve_project_path(self.project, node.raw_mesh_rel_path) if node.raw_mesh_rel_path else None
        self._load_viewport_async(cand_p, frame_camera=True)
        if orig_p is not None and orig_p.exists():
            self.viewport_panel.viewport.load_compare_model_async(orig_p)
            self.viewport_panel.viewport.set_compare_labels("ORIGINAL EXTRACT", "CANDIDATE")
            self.viewport_panel.compare_mode_combo.setCurrentIndex(3)  # Wipe

    def _on_component_analyze_candidate(self, component_id: str, candidate_id: str) -> None:
        cand_p = self._find_cand_path(component_id, candidate_id)
        if cand_p is None:
            return
        cp = self.right_panel.components_panel
        cp.set_candidate_info("Analyzing interface, pedestal, floaters & boundary density…")

        def _work():
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            self.render_worker.execute_tool("reset_scene", {})
            self.render_worker.execute_tool("import_model", {"path": str(cand_p), "merge_vertices": False})
            return self.render_worker.execute_tool("analyze_component_interface", {})

        def _ok(res: dict[str, Any]) -> None:
            bm = res["interface_boundary_metrics"]
            cp.set_candidate_info(
                f"Audit: {res['component_count']} islands ({res['micro_speck_count']} micro-speck, "
                f"{res['inspect_detail_count']} inspect). Pedestal={res['detected_pedestal']}. "
                f"Boundary loop: {bm['boundary_vertex_count']} verts, mean edge={bm['edge_length_mean']:.4f}."
            )

        self._run_bg_task("Analyze Component Interface", _work, _ok, lambda e, tb: self._show_error("Audit Failed", RuntimeError(e), tb))

    def _on_component_activate_candidate(self, component_id: str, candidate_id: str) -> None:
        if self._component_mgr is None or self._assembly_graph is None or self.project is None:
            return
        try:
            node = self._component_mgr.set_active_candidate(self._assembly_graph, component_id, candidate_id)
            self._refresh_components_ui()
            p = resolve_project_path(self.project, node.active_mesh_rel_path)
            if p.exists():
                self._load_viewport_async(p, frame_camera=False)
            self.statusBar().showMessage(f"Activated candidate for '{node.name}'. Sibling textures untouched.", 4000)
        except Exception as exc:
            self._show_error("Set Active Candidate Failed", exc)

    # --- Phase 4.5B Assembly Workspace Handlers ---
    def _ensure_assembly_service(self) -> AssemblyService | None:
        if self._assembly_service is None and self._component_mgr is not None:
            self._assembly_service = AssemblyService(self._component_mgr)
        return self._assembly_service

    def _on_component_ghost_toggled(self, enabled: bool) -> None:
        self._ghost_original_enabled = bool(enabled)
        if not enabled:
            self.viewport_panel.viewport.load_compare_model(None)
            return
        if self.project is None or self._assembly_graph is None:
            return
        cid = self.right_panel.components_panel._selected_component_id
        node = self._assembly_graph.nodes.get(cid)
        if node is None or not node.raw_mesh_rel_path:
            return
        orig_p = resolve_project_path(self.project, node.raw_mesh_rel_path)
        if orig_p.exists():
            self.viewport_panel.viewport.load_compare_model_async(orig_p)
            self.viewport_panel.viewport.set_compare_labels("ORIGINAL EXTRACT", "FITTED PREVIEW")

    def _on_component_auto_fit(self, component_id: str, candidate_id: str) -> None:
        spec = FitTransformSpec(align_normal=True, match_interface_diameter=True)
        self._on_component_fit_override(component_id, candidate_id, spec)

    def _on_component_fit_override(self, component_id: str, candidate_id: str, fit_spec: FitTransformSpec) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None or self.project is None:
            return
        graph = self._assembly_graph
        cp = self.right_panel.components_panel
        cp.set_assembly_info("Computing fit preview on isolated working copy…")

        def _work():
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            return svc.preview_fit(
                graph,
                component_id,
                candidate_id,
                fit_spec=fit_spec,
                include_ghost_original=self._ghost_original_enabled,
                bridge=self.render_worker,
            )

        def _ok(rec: FitPreviewRecord) -> None:
            self._pending_fit_previews[component_id] = rec
            self._refresh_components_ui()
            cp.set_assembly_state_badge("fitted_preview")
            cp.set_assembly_info(
                f"Fit preview ready: overlaps={rec.overlap_count}, "
                f"gap mean={rec.gap_mean:.4f}, max={rec.gap_max:.4f}."
            )
            p = resolve_project_path(self.project, rec.preview_glb_rel_path)
            if p.exists():
                self._load_viewport_async(p, frame_camera=False)
            if self._ghost_original_enabled and rec.ghost_original_glb_rel_path:
                gp = resolve_project_path(self.project, rec.ghost_original_glb_rel_path)
                if gp.exists():
                    self.viewport_panel.viewport.load_compare_model_async(gp)

        self._run_bg_task("Fit Component Preview", _work, _ok, lambda e, tb: self._show_error("Fit Preview Failed", RuntimeError(e), tb))

    def _on_component_undo_fit(self, component_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None:
            return
        svc.undo_fit(self._assembly_graph, component_id)
        self._refresh_components_ui()
        self.right_panel.components_panel.set_assembly_info("Reverted to previous fit transform.")

    def _on_component_reset_fit(self, component_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None:
            return
        svc.reset_fit(self._assembly_graph, component_id)
        self._refresh_components_ui()
        self.right_panel.components_panel.set_assembly_info("Reset fit transform to identity.")

    def _on_component_prepare_candidate(self, component_id: str, candidate_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None:
            return
        graph = self._assembly_graph
        cp = self.right_panel.components_panel
        cp.set_assembly_info("Preparing candidate copy (micro-speck & boundary audit)…")

        def _work():
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            return svc.prepare_candidate(
                graph,
                component_id,
                candidate_id,
                CandidatePrepSpec(remove_micro_specks_only=True, clean_degenerates=True),
                bridge=self.render_worker,
            )

        def _ok(res: dict[str, Any]) -> None:
            self._refresh_components_ui()
            cp.set_assembly_info(
                f"Prepared copy: {res['after_vertex_count']:,}v / {res['after_face_count']:,}f "
                f"(removed {res['removed_micro_speck_islands']} micro-specks)."
            )

        self._run_bg_task("Prepare Component Candidate", _work, _ok, lambda e, tb: self._show_error("Prepare Failed", RuntimeError(e), tb))

    def _on_component_attach_socket(self, component_id: str, candidate_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None or self.project is None:
            return
        graph = self._assembly_graph
        node = graph.nodes.get(component_id)
        if node is None:
            return
        out_glb = self.project.assemblies_dir / f"{graph.assembly_id}_rigid_assembled.glb"
        cp = self.right_panel.components_panel
        cp.set_assembly_info(f"Attaching '{node.name}' rigidly (no welding)…")

        def _work():
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            return svc.attach_rigid_socket(
                graph,
                component_id,
                candidate_id=candidate_id,
                pivot_angle_deg=node.pivot_angle_deg,
                bridge=self.render_worker,
                output_glb_path=out_glb,
            )

        def _ok(res: dict[str, Any]) -> None:
            self._refresh_components_ui()
            cols = res.get("clearance_reports") or res.get("collision_checks") or []
            overlaps = sum(int(c.get("overlap_pair_count", 0)) for c in cols)
            cp.set_clearance_info(f"Attached rigidly ({len(cols)} checks, overlaps={overlaps}).")
            if out_glb.exists():
                self._load_viewport_async(out_glb, frame_camera=False)

        self._run_bg_task("Attach Rigid Socket", _work, _ok, lambda e, tb: self._show_error("Attach Failed", RuntimeError(e), tb))

    def _on_component_swap_socket(self, component_id: str, candidate_id: str) -> None:
        self._on_component_attach_socket(component_id, candidate_id)

    def _on_component_detach_socket(self, component_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None:
            return
        svc.detach_rigid_socket(self._assembly_graph, component_id)
        self._refresh_components_ui()
        self.right_panel.components_panel.set_clearance_info("Detached from socket (source preserved).")

    def _on_component_pivot_angle_changed(self, component_id: str, angle_deg: float) -> None:
        if self._assembly_graph is None or self._component_mgr is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        node.pivot_angle_deg = float(angle_deg)
        self._component_mgr.save_assembly(self._assembly_graph)
        self.right_panel.components_panel.set_clearance_info(
            f"Pivot angle set to {angle_deg:.1f}° (click Attach/Sync to recompute BVH clearance)."
        )

    def _on_component_preview_seam(self, component_id: str, candidate_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None or self.project is None:
            return
        graph = self._assembly_graph
        cp = self.right_panel.components_panel
        cp.set_assembly_info("Running localized collar-band seam preview & 13 safety checks…")

        def _work():
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            return svc.preview_seam_merge(
                graph,
                component_id,
                candidate_id,
                bridge=self.render_worker,
            )

        def _ok(rec: FitPreviewRecord) -> None:
            self._pending_seam_previews[component_id] = rec
            self._refresh_components_ui()
            cp.update_safety_report(rec.safety_report)
            p = resolve_project_path(self.project, rec.preview_glb_rel_path)
            if p.exists():
                self._load_viewport_async(p, frame_camera=False)
            if rec.safety_report and rec.safety_report.overall_passed:
                cp.set_assembly_info("Seam preview passed automated checks. Review visually before Accept.")
            else:
                cp.set_assembly_info("Seam preview has failed or unverified checks — Accept blocked.")

        self._run_bg_task("Preview Seam Integration", _work, _ok, lambda e, tb: self._show_error("Seam Preview Failed", RuntimeError(e), tb))

    def _on_component_accept_assembly(self, component_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None:
            return
        prev = self._pending_seam_previews.get(component_id)
        if prev is None:
            QMessageBox.information(self, "No Seam Preview", "Run 'Preview Seam' first and visually inspect the result.")
            return
        try:
            dest = svc.accept_seam_preview(self._assembly_graph, prev)
            self._pending_seam_previews.pop(component_id, None)
            self._refresh_components_ui()
            self._load_viewport_async(dest, frame_camera=False)
            self.right_panel.components_panel.set_assembly_info(f"Accepted assembled master: {dest.name}")
        except Exception as exc:
            self._show_error("Accept Assembly Blocked", exc)

    def _on_component_reject_assembly(self, component_id: str) -> None:
        svc = self._ensure_assembly_service()
        if svc is None or self._assembly_graph is None:
            return
        prev = self._pending_seam_previews.pop(component_id, None)
        if prev is not None:
            svc.reject_preview(self._assembly_graph, prev)
        self._refresh_components_ui()
        self.right_panel.components_panel.set_assembly_info("Rejected preview; previous assembly & source intact.")

    def _on_sync_assembly_to_blender(self, force_overwrite: bool = False) -> None:
        if not self.bridge.is_connected or self.project is None or self._assembly_graph is None:
            QMessageBox.information(self, "Unavailable", "Connect Live Blender and open an assembly first.")
            return
        graph = self._assembly_graph
        glb_rel = graph.assembled_master_rel_path or graph.original_source_rel_path
        if not glb_rel:
            QMessageBox.information(self, "No Assembly GLB", "Generate or assemble a component mesh first.")
            return
        glb_p = resolve_project_path(self.project, glb_rel)

        def _ok(res: dict[str, Any]) -> None:
            if res.get("conflict"):
                dlg = SyncConflictDialog(
                    str(res.get("expected_fingerprint") or ""),
                    str(res.get("blender_fingerprint") or ""),
                    int(res.get("blender_vertex_count") or 0),
                    parent=self,
                )
                dlg.exec()
                if dlg.choice == SyncConflictDialog.ACTION_PULL:
                    pull_out = self.project.assemblies_dir / f"{graph.assembly_id}_blender_pull.glb"
                    self._run_bg_task(
                        "pull_assembly_blender",
                        lambda: self._assembly_sync.pull_manual_edits(self.bridge, pull_out),
                        on_success=lambda pr: self.right_panel.components_panel.set_assembly_info(
                            f"Pulled manual edits from Forge3D_Assembly ({pr.get('size_bytes', 0):,} B)."
                        ),
                    )
                elif dlg.choice == SyncConflictDialog.ACTION_OVERWRITE:
                    self._on_sync_assembly_to_blender(force_overwrite=True)
                return
            self.right_panel.components_panel.set_assembly_info("Synced to Live Blender collection Forge3D_Assembly.")

        self._run_bg_task(
            "sync_assembly_blender",
            lambda: self._assembly_sync.push_assembled_glb(self.bridge, glb_p, force_overwrite_manual=force_overwrite),
            on_success=_ok,
            busy_message="Syncing Forge3D_Assembly to Blender…",
        )

    def _on_export_modular_glb(self) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        graph = self._assembly_graph
        out_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export Modular Assembly GLB",
            str(self.project.exports_dir / f"{graph.name.replace(' ', '_')}_assembly.glb"),
            "glTF Binary (*.glb)",
        )
        if not out_str:
            return
        out_p = Path(out_str)
        svc = self._ensure_assembly_service()
        cp = self.right_panel.components_panel

        def _work():
            self.render_worker.configure(blender_executable=self.settings.blender_executable)
            if svc is not None and any(n.assembly_mode == "rigid_socket" for cid, n in graph.nodes.items() if cid != graph.root_component_id):
                svc.sync_rigid_assembly_to_blender(graph, self.render_worker, output_glb_path=out_p)
            else:
                src = resolve_project_path(self.project, graph.assembled_master_rel_path or graph.original_source_rel_path)
                self.render_worker.execute_tool("reset_scene", {})
                self.render_worker.execute_tool("import_model", {"path": str(src), "merge_vertices": False})
                self.render_worker.execute_tool("export_assembly_glb", {"path": str(out_p), "export_normals": False})
            return verify_modular_glb_export(
                out_p,
                expected_socket_names=[s.name for s in graph.sockets.values()],
                godot_exe_available=False,
            )

        def _ok(v: dict[str, Any]) -> None:
            cp.set_assembly_info(
                f"Exported {out_p.name} ({v['size_bytes']:,} B, {v['node_count']} nodes, "
                f"{v['socket_count']} sockets, structural_ok={v['structural_godot_compatible']})."
            )

        self._run_bg_task("Export Modular GLB", _work, _ok, lambda e, tb: self._show_error("Export Failed", RuntimeError(e), tb))

    # ------------------------------------------------------------------
    # End-to-End Consolidated Asset Workflow (`Pipeline` tab)
    # ------------------------------------------------------------------
    def _build_workflow_runner(self):
        from forge3d.pipeline.asset_workflow import AssetWorkflowRunner

        root_dir = Path(__file__).resolve().parents[3]
        bl_exe = Path(self.settings.blender_executable) if self.settings.blender_executable else None
        if bl_exe is None or not bl_exe.exists():
            from forge3d.blender.detector import detect_blender_installations

            insts = detect_blender_installations()
            bl_exe = Path(insts[0].executable) if insts else None
        godot_exe = Path(self.settings.godot_executable) if getattr(self.settings, "godot_executable", "") else None
        if godot_exe is None or not godot_exe.exists():
            from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE

            godot_exe = GODOT_DEFAULT_EXE if GODOT_DEFAULT_EXE.exists() else None
        ai_py = self.settings.resolve_ai_worker_python()
        if not ai_py.exists():
            alt_ai = root_dir / ".venv-ai" / "Scripts" / "python.exe"
            ai_py = alt_ai if alt_ai.exists() else ai_py
        tex_py = root_dir / ".venv-tex" / "Scripts" / "python.exe"
        return AssetWorkflowRunner(
            blender_exe=bl_exe,
            gpu_manager=self.gpu_manager,
            godot_exe=godot_exe,
            ai_worker_python=ai_py if ai_py.exists() else None,
            models_dir=Path(self.settings.models_dir) if self.settings.models_dir else None,
            texture_worker_python=tex_py if tex_py.exists() else None,
            ai_backend=self.ai_backend,
        )

    def _on_workflow_elapsed_tick(self) -> None:
        if self._workflow_start_monotonic <= 0.0:
            return
        elapsed = max(0.0, time.monotonic() - self._workflow_start_monotonic)
        frac = max(0.0, min(1.0, self._workflow_last_frac))
        eta = (elapsed * (1.0 - frac) / frac) if frac >= 0.05 else None
        pct = int(round(frac * 100.0))
        self.bottom_panel.update_job_progress(pct, 100, self._workflow_last_msg or "Running workflow…", elapsed, eta)

    def _on_workflow_progress(self, manifest, msg: str, frac: float) -> None:
        wp = self.right_panel.workflow_panel
        wp.apply_manifest(manifest, frac)
        wp.set_status_message(msg, frac)
        self._workflow_last_frac = float(frac)
        self._workflow_last_msg = msg
        elapsed = max(0.0, time.monotonic() - self._workflow_start_monotonic) if self._workflow_start_monotonic > 0 else 0.0
        eta = (elapsed * (1.0 - frac) / frac) if frac >= 0.05 else None
        self.bottom_panel.update_job_progress(int(round(frac * 100.0)), 100, msg, elapsed, eta)
        if self._workflow_job_rec is not None and self.project is not None:
            done_cnt = sum(1 for s in manifest.stages if s.status in ("done", "skipped"))
            self._workflow_job_rec.completed_steps = done_cnt
            self._workflow_job_rec.current_step = msg
            self._workflow_job_rec.elapsed_seconds = round(elapsed, 2)
            self._workflow_job_rec.eta_seconds = round(eta, 1) if eta is not None else None
            try:
                self.project.record_job(self._workflow_job_rec)
            except Exception:
                pass
            if done_cnt != self._workflow_done_stages:
                self._workflow_done_stages = done_cnt
                self._refresh_project_tables()

    def start_asset_workflow(self, cfg) -> None:
        self._launch_asset_workflow(cfg, resume_manifest=None)

    def resume_asset_workflow(self, manifest) -> None:
        self._launch_asset_workflow(manifest.config, resume_manifest=manifest)

    def _launch_asset_workflow(self, cfg, resume_manifest=None) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a project before running the workflow.")
            return
        if self._workflow_worker is not None and self._workflow_worker.isRunning():
            QMessageBox.information(self, "Workflow Running", "A workflow is already running. Wait or click Cancel first.")
            return
        wp = self.right_panel.workflow_panel
        proj = self.project
        cancel_ev = threading.Event()
        self._workflow_cancel_event = cancel_ev
        self._workflow_start_monotonic = time.monotonic()
        self._workflow_last_frac = 0.02
        self._workflow_last_msg = "Starting local end-to-end workflow…"
        self._workflow_done_stages = 0

        job = JobRecord(
            title=f"End-to-End Workflow: {cfg.asset_name}",
            status="running",
            total_steps=8,
            completed_steps=0,
            current_step=self._workflow_last_msg,
        )
        self._workflow_job_rec = job
        try:
            proj.record_job(job)
        except Exception:
            pass

        wp.set_running(True)
        wp.set_status_message(self._workflow_last_msg, 0.02)
        self.control_bar.set_job_state("running")
        self.bottom_panel.update_job_progress(2, 100, self._workflow_last_msg, 0.0, None)
        self._workflow_elapsed_timer.start()
        self._refresh_project_tables()

        def _work():
            runner = self._build_workflow_runner()
            return runner.run(
                proj,
                cfg,
                resume_manifest=resume_manifest,
                cancel_event=cancel_ev,
                progress_cb=lambda m, msg, frac: self._workflow_progress_signal.emit(m, msg, float(frac)),
                job_id=job.id,
            )

        def _ok(manifest) -> None:
            self._workflow_elapsed_timer.stop()
            elapsed = max(0.0, time.monotonic() - self._workflow_start_monotonic)
            self._workflow_worker = None
            wp.set_running(False)
            wp.apply_manifest(manifest, 1.0)
            exp_name = Path(manifest.final_exported_glb).name if manifest.final_exported_glb else "output.glb"
            summary = f"Workflow completed: {exp_name}"
            job.status = "completed"
            job.completed_steps = len(manifest.stages)
            job.current_step = summary
            job.elapsed_seconds = round(elapsed, 2)
            job.eta_seconds = 0.0
            try:
                proj.record_job(job)
                if manifest.final_exported_glb and Path(manifest.final_exported_glb).exists():
                    ta = manifest.triangle_accounting or {}
                    proj.record_checkpoint(
                        CheckpointRecord(
                            label=f"workflow:{manifest.run_id}",
                            step_name=manifest.texturing_mode or "exported",
                            blend_path=manifest.editable_blend or manifest.final_exported_glb,
                            preview_glb_path=manifest.final_exported_glb,
                            vertex_count=int(ta.get("total_vertices", 0)),
                            face_count=int(ta.get("total_triangles", 0)),
                        )
                    )
            except Exception as exc:
                logger.warning("Failed to persist workflow completion records: %s", exc)
            self._workflow_job_rec = None
            self.control_bar.set_job_state("completed")
            self.bottom_panel.set_job_summary(summary, completed=True, elapsed=elapsed)
            self._refresh_project_tables()
            if manifest.final_exported_glb and Path(manifest.final_exported_glb).exists():
                self._load_asset_path(manifest.final_exported_glb)
                try:
                    self._init_component_workspace_for(Path(manifest.final_exported_glb))
                except Exception as exc:
                    logger.warning("Failed to reload component hierarchy after workflow: %s", exc)
            self.statusBar().showMessage(summary, 6000)

        def _err(err_msg: str, tb: str) -> None:
            self._workflow_elapsed_timer.stop()
            elapsed = max(0.0, time.monotonic() - self._workflow_start_monotonic)
            self._workflow_worker = None
            wp.set_running(False)
            from forge3d.pipeline.asset_workflow import find_latest_workflow_manifest

            lm = find_latest_workflow_manifest(proj)
            if lm is not None:
                wp.apply_manifest(lm)
            is_cancel = "cancelled" in err_msg.lower()
            job.status = "cancelled" if is_cancel else "failed"
            job.error_message = err_msg
            job.elapsed_seconds = round(elapsed, 2)
            try:
                proj.record_job(job)
                proj.record_operation(
                    OperationRecord(
                        job_id=job.id,
                        tool_name="workflow:run",
                        status="cancelled" if is_cancel else "error",
                        duration_ms=round(elapsed * 1000.0, 1),
                        summary=err_msg[:240],
                    )
                )
            except Exception:
                pass
            self._workflow_job_rec = None
            self.control_bar.set_job_state("cancelled" if is_cancel else "failed")
            if is_cancel:
                wp.set_status_message("Workflow cancelled by user.", 0.0)
                self.bottom_panel.set_job_summary("Workflow cancelled by user.", completed=False, elapsed=elapsed)
                self.statusBar().showMessage("Workflow cancelled.", 4000)
            else:
                self.bottom_panel.set_job_summary(f"Workflow failed: {err_msg}", completed=False, elapsed=elapsed)
                self._show_error("Workflow Stopped", RuntimeError(err_msg), tb)
            self._refresh_project_tables()

        self._workflow_worker = self._run_bg_task("End-to-End Asset Workflow", _work, _ok, _err)

    def cancel_asset_workflow(self) -> None:
        ev = getattr(self, "_workflow_cancel_event", None)
        if ev is not None:
            ev.set()
            self.statusBar().showMessage("Cancelling workflow at next stage boundary…", 4000)

    def _inspect_glb_in_godot(self, glb_path: str) -> None:
        if self.project is None:
            return
        from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE
        from forge3d.pipeline.asset_workflow import create_project_godot_preview

        gexe = Path(self.settings.godot_executable) if getattr(self.settings, "godot_executable", "") else GODOT_DEFAULT_EXE
        if not gexe.exists():
            QMessageBox.information(self, "Godot Not Found", f"Configure Godot 4.7.2 in Settings (checked {gexe}).")
            return
        preview_dir = self.project.root_dir / "exports" / "godot_preview"
        self.statusBar().showMessage("Preparing auto-imported Godot 4.7.2 inspector…", 5000)

        def _work():
            return create_project_godot_preview(glb_path, preview_dir, gexe, launch=True)

        def _ok(res: dict[str, Any]) -> None:
            if res.get("launched"):
                self.statusBar().showMessage("Godot 4.7.2 Inspector launched.", 5000)
            else:
                self._show_error("Godot Inspector Failed", RuntimeError(str(res.get("import_report") or res)))

        self._run_bg_task("Launch Godot Inspector", _work, _ok, lambda e, tb: self._show_error("Godot Inspector Failed", RuntimeError(e), tb))

    def _generate_inspection_sheet_for_glb(self, glb_path: str) -> None:
        if self.project is None:
            return
        from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE
        from forge3d.evaluation.inspection_sheet import generate_inspection_sheet
        from forge3d.pipeline.asset_workflow import _safe_non_overwriting_path, find_latest_workflow_manifest
        from forge3d.ui.widgets.workflow_panel import InspectionSheetDialog

        gexe = Path(self.settings.godot_executable) if getattr(self.settings, "godot_executable", "") else GODOT_DEFAULT_EXE
        if not gexe.exists():
            QMessageBox.information(self, "Godot Not Found", f"Configure Godot 4.7.2 in Settings (checked {gexe}).")
            return
        asset_stem = Path(glb_path).stem
        out_png = _safe_non_overwriting_path(self.project.root_dir / "exports", f"{asset_stem}_inspection_sheet", ".png")
        latest = find_latest_workflow_manifest(self.project)
        stats_lines: list[str] = []
        if latest is not None:
            tris = int((latest.triangle_accounting or {}).get("total_triangles", 0))
            qc = latest.texture_quality_report or {}
            ru = latest.reference_utilization or {}
            proj_v = ", ".join(ru.get("projected_user_views") or []) or "none"
            stats_lines.append(
                f"Mode: {latest.texturing_mode or 'n/a'}  |  Tris: {tris:,}  |  Tex Res: {latest.config.texture_resolution}px  |  Projected Refs: {proj_v}"
            )
            if qc:
                stats_lines.append(
                    f"Direct Ref: {qc.get('direct_reference_pct', 0):.1f}%  |  AI Fill: {qc.get('ai_generated_pct', 0):.1f}%  |  "
                    f"Rough Mean: {qc.get('roughness_mean', 0):.2f}  |  Metal>0.5: {qc.get('metallic_high_pct', 0):.1f}%  |  "
                    f"White Bleed: {qc.get('white_contamination_pct', 0):.2f}%  |  QC Warns: {len(qc.get('warnings') or [])}"
                )
        asset_name = self.project.metadata.name
        self.statusBar().showMessage("Capturing 3×3 Godot 4.7.2 inspection sheet…", 10000)

        def _work():
            return generate_inspection_sheet(
                glb_path,
                out_png,
                asset_name=asset_name,
                stats_lines=stats_lines,
                godot_exe=gexe,
                tile_size=640,
            )

        def _ok(res: dict[str, Any]) -> None:
            sp = res.get("sheet_path", str(out_png))
            self.statusBar().showMessage(f"Inspection sheet saved: {Path(sp).name}", 6000)
            dlg = InspectionSheetDialog(sp, self)
            dlg.exec()

        self._run_bg_task(
            "Generate 3×3 Inspection Sheet",
            _work,
            _ok,
            lambda e, tb: self._show_error("Inspection Sheet Failed", RuntimeError(e), tb),
        )

    def _open_file_in_live_blender(self, file_path: str) -> None:
        bl_exe = Path(self.settings.blender_executable) if self.settings.blender_executable else None
        if bl_exe is None or not bl_exe.exists():
            from forge3d.blender.detector import detect_blender_installations

            insts = detect_blender_installations()
            bl_exe = Path(insts[0].executable) if insts else None
        if bl_exe is None:
            QMessageBox.information(self, "Blender Not Found", "Configure Blender 5.2 in Settings first.")
            return
        import subprocess

        p = Path(file_path).resolve()
        if p.suffix.lower() == ".blend":
            subprocess.Popen([str(bl_exe), str(p)])
        else:
            self.launch_blender(BlenderMode.LIVE)
            self._import_candidate_into_blender(str(p))

    def _open_project_exports_dir(self) -> None:
        if self.project is None:
            return
        exp_dir = self.project.root_dir / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        import os

        if hasattr(os, "startfile"):
            os.startfile(str(exp_dir))  # type: ignore[attr-defined]

    # --- Universal Modular Generation, Identification, Preview & Library Handlers ---

    def _active_mesh_for_modular_ops(self) -> Path | None:
        if self._assembly_graph is not None and self._assembly_graph.assembled_master_rel_path:
            p = self.project.root_dir / self._assembly_graph.assembled_master_rel_path if self.project else None
            if p is not None and p.exists():
                return p
        if self.project is not None and self.project.metadata.active_model_rel_path:
            p = self.project.root_dir / self.project.metadata.active_model_rel_path
            if p.exists():
                return p
        return None

    def _on_auto_detect_components(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project", "Open a project first.")
            return
        src = self._active_mesh_for_modular_ops()
        if src is None:
            QMessageBox.information(self, "No Active Mesh", "Generate or import a mesh before auto-detecting components.")
            return
        proj = self.project
        refs = {}
        for r in proj.metadata.references:
            rel = r.processed_rel_path or r.original_rel_path
            if rel and (proj.root_dir / rel).exists():
                refs[r.slot.value.lower()] = proj.root_dir / rel

        def _work():
            from forge3d.components.identifier import identify_asset_components
            from forge3d.components.modular_reconstructor import _build_assembly_graph_from_detection, allocate_modular_triangle_budgets
            from forge3d.components.assembly_graph import ComponentWorkspaceManager

            rep = identify_asset_components(src, reference_paths=refs, asset_category=proj.metadata.asset_category)
            budgets = allocate_modular_triangle_budgets(rep.candidates, 60000)
            graph = _build_assembly_graph_from_detection(
                proj,
                asset_name=proj.metadata.name.replace(" ", "_"),
                asset_category=proj.metadata.asset_category,
                generation_mode=rep.recommended_mode,
                source_glb=src,
                modular_glb=src,
                detection=rep,
                budgets=budgets,
            )
            ComponentWorkspaceManager(proj).save_assembly(graph)
            return rep, graph

        def _done(res) -> None:
            rep, graph = res
            self._assembly_graph = graph
            self.right_panel.components_panel.set_assembly(graph, original_intact=True)
            self.right_panel.components_panel.set_assembly_info(
                f"Detected {len(rep.candidates)} component(s) ({rep.detected_archetype}; rec: {rep.recommended_mode})."
            )
            self.statusBar().showMessage(f"Auto-detected {len(rep.candidates)} component(s) in {rep.elapsed_seconds:.2f}s.", 5000)

        self._run_bg_task("auto_detect_components", _work, on_success=_done, busy_message="Auto-detecting components…")

    def _on_exploded_preview_requested(self, explode_factor: float) -> None:
        vp = self.viewport_panel.viewport
        if vp.submesh_names and len(vp.submesh_names) > 1:
            vp.set_explode_factor(explode_factor)
            self.viewport_panel.explode_slider.blockSignals(True)
            self.viewport_panel.explode_slider.setValue(int(round(max(0.0, min(1.0, explode_factor)) * 100.0)))
            self.viewport_panel.explode_slider.blockSignals(False)
            return
        self._render_modular_preview(explode_factor=explode_factor, articulation_value=self.right_panel.components_panel.articulate_slider.value() / 100.0)

    def _on_articulation_preview_requested(self, articulation_value: float) -> None:
        vp = self.viewport_panel.viewport
        if self._assembly_graph is not None and vp.submesh_names:
            import math
            import numpy as np
            from forge3d.components.assembly_graph import resolve_component_glb_nodes

            xforms: dict[str, np.ndarray] = {}
            avail = vp.submesh_names
            t = max(0.0, min(1.0, float(articulation_value)))
            key_to_cid: dict[str, str] = {}
            for cid, node in self._assembly_graph.nodes.items():
                key_to_cid[node.name.lower().replace(" ", "_")] = cid
                if node.role_tag:
                    key_to_cid[node.role_tag.lower().replace(" ", "_")] = cid
                if node.glb_node_names:
                    tok = node.glb_node_names[0].split("_", 1)[-1].lower()
                    key_to_cid[tok] = cid

            def _find_driven_cid(key: str) -> str | None:
                kl = key.lower().strip()
                if kl in key_to_cid:
                    return key_to_cid[kl]
                for cid, node in self._assembly_graph.nodes.items():
                    if node.glb_node_names and any(kl in gn.lower() for gn in node.glb_node_names):
                        return cid
                    if kl in node.name.lower().replace(" ", "_"):
                        return cid
                return None

            # Pass 1: primary joint motion (skip pure 'suspended' or child drivers that inherit from parent)
            driver_values: dict[str, float] = {}
            for cid, node in self._assembly_graph.nodes.items():
                art = node.articulation
                if art is None or art.articulation_type == "none":
                    continue
                if getattr(art, "joint_kind", "") == "pivoting_handle":
                    pnode = self._assembly_graph.nodes.get(node.parent_component_id or "")
                    if pnode and pnode.articulation and getattr(pnode.articulation, "joint_kind", "") == "rotating_shaft":
                        continue
                owned = resolve_component_glb_nodes(self._assembly_graph, cid, avail, include_descendants=True)
                if not owned:
                    continue
                val = (
                    art.min_limit + t * (art.max_limit - art.min_limit)
                    if art.max_limit != art.min_limit
                    else t * (360.0 if art.continuous_rotation else 45.0)
                )
                p_bl = art.pivot_blender or [0.0, 0.0, 0.0]
                a_bl = art.axis_blender or [1.0, 0.0, 0.0]
                piv = np.array([float(p_bl[0]), float(p_bl[2]), -float(p_bl[1])], dtype=np.float32)
                ax = np.array([float(a_bl[0]), float(a_bl[2]), -float(a_bl[1])], dtype=np.float32)
                norm = float(np.linalg.norm(ax))
                if norm < 1e-6:
                    continue
                ax /= norm
                mat = np.eye(4, dtype=np.float32)
                if art.articulation_type == "linear_slide":
                    mat[:3, 3] = ax * float(val)
                else:
                    ang = math.radians(float(val))
                    c, s = math.cos(ang), math.sin(ang)
                    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float32)
                    R = np.eye(3, dtype=np.float32) + s * K + (1.0 - c) * (K @ K)
                    mat[:3, :3] = R
                    mat[:3, 3] = piv - R @ piv
                for nm in owned:
                    xforms[nm] = mat
                driver_values[cid] = float(val)

            # Pass 2: coupled LinkedMotionDrivers (e.g., suspended container translate_z + rope scale_length_z)
            for cid, node in self._assembly_graph.nodes.items():
                art = node.articulation
                drivers = getattr(art, "linked_drivers", None) if art else None
                if not drivers:
                    continue
                drv_val = driver_values.get(cid)
                if drv_val is None:
                    drv_val = (
                        art.min_limit + t * (art.max_limit - art.min_limit)
                        if art.max_limit != art.min_limit
                        else t * (360.0 if art.continuous_rotation else 45.0)
                    )
                for drv in drivers:
                    dcid = _find_driven_cid(drv.driven_component_key)
                    if not dcid:
                        continue
                    downed = resolve_component_glb_nodes(self._assembly_graph, dcid, avail, include_descendants=False)
                    if not downed:
                        continue
                    delta = float(drv.ratio) * float(drv_val)
                    dnode = self._assembly_graph.nodes[dcid]
                    # Keep rope shortening synchronized with suspended container travel limits
                    lim_node = None
                    if drv.driven_motion == "translate_z":
                        lim_node = dnode
                    elif drv.driven_motion == "scale_length_z":
                        for other_drv in drivers:
                            if other_drv.driven_motion == "translate_z":
                                ocid = _find_driven_cid(other_drv.driven_component_key)
                                if ocid:
                                    lim_node = self._assembly_graph.nodes[ocid]
                                    break
                    if lim_node is not None and lim_node.articulation and (lim_node.articulation.max_limit > lim_node.articulation.min_limit):
                        delta = max(lim_node.articulation.min_limit, min(lim_node.articulation.max_limit, delta))
                    if drv.driven_motion == "translate_z":
                        m = np.eye(4, dtype=np.float32)
                        m[1, 3] = delta  # Blender +Z == glTF +Y
                        for nm in downed:
                            xforms[nm] = m
                    elif drv.driven_motion == "scale_length_z":
                        top_bl = drv.anchor_top_blender or (dnode.articulation.pivot_blender if dnode.articulation else [0.0, 0.0, 0.0])
                        top_y = float(top_bl[2])
                        bmin = dnode.bounds_min_blender
                        bmax = dnode.bounds_max_blender
                        rest_len = max(0.05, float(bmax[2] - bmin[2])) if (len(bmin) == 3 and len(bmax) == 3) else 0.35
                        new_len = max(0.04, rest_len - delta)
                        sy = new_len / rest_len
                        m = np.eye(4, dtype=np.float32)
                        m[1, 1] = sy
                        m[1, 3] = top_y * (1.0 - sy)
                        for nm in downed:
                            xforms[nm] = m
                    elif drv.driven_motion == "translate_axis":
                        ax_b = drv.axis_blender or [0.0, 0.0, 1.0]
                        ax_g = np.array([float(ax_b[0]), float(ax_b[2]), -float(ax_b[1])], dtype=np.float32)
                        m = np.eye(4, dtype=np.float32)
                        m[:3, 3] = ax_g * delta
                        for nm in downed:
                            xforms[nm] = m

            if xforms:
                vp.set_submesh_transforms(xforms)
                return
        self._render_modular_preview(explode_factor=self.right_panel.components_panel.explode_slider.value() / 100.0, articulation_value=articulation_value)

    def _render_modular_preview(self, *, explode_factor: float, articulation_value: float) -> None:
        if self.project is None:
            return
        src = self._active_mesh_for_modular_ops()
        if src is None:
            return
        if explode_factor <= 0.001 and abs(articulation_value) <= 0.001:
            self._load_asset_path(str(src))
            return
        out_p = self.project.root_dir / "assemblies" / "previews" / f"live_pose_{int(explode_factor*100)}_{int(articulation_value*100)}.glb"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        bl_exe = self.settings.blender_executable or ""
        if not bl_exe or not Path(bl_exe).exists():
            from forge3d.blender.detector import detect_blender_installations
            insts = detect_blender_installations()
            bl_exe = str(insts[0].executable) if insts else ""
        if not bl_exe:
            QMessageBox.information(self, "Blender Not Found", "Configure Blender 5.2 in Settings to preview exploded/articulated poses.")
            return

        def _work():
            br = BlenderBridge()
            try:
                br.launch_and_connect(Path(bl_exe), BlenderMode.BACKGROUND)
                br.execute_tool(
                    "export_exploded_or_posed_preview",
                    {
                        "input_glb_path": str(src),
                        "output_glb_path": str(out_p),
                        "explode_factor": float(explode_factor),
                        "articulation_value": float(articulation_value),
                    },
                    timeout=120.0,
                )
            finally:
                br.disconnect(graceful=True)
            return str(out_p)

        self._run_bg_task(
            "modular_pose_preview",
            _work,
            on_success=lambda p: self._load_asset_path(p),
            busy_message="Generating modular pose preview…",
        )

    def _on_toggle_component_lock(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        node.locked = not node.locked
        from forge3d.components.assembly_graph import ComponentWorkspaceManager
        ComponentWorkspaceManager(self.project).save_assembly(self._assembly_graph)
        self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=True)
        self.statusBar().showMessage(f"{'Locked' if node.locked else 'Unlocked'} component '{node.name}'.", 3000)

    def _on_assign_component_material_profile(self, component_id: str, material_kind: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        from forge3d.components.schemas import ComponentMaterialProfile
        from forge3d.components.assembly_graph import ComponentWorkspaceManager
        node.material_profile = ComponentMaterialProfile(material_kind=material_kind)  # type: ignore[arg-type]
        ComponentWorkspaceManager(self.project).save_assembly(self._assembly_graph)
        self.right_panel.components_panel._refresh_selected_component_details(node)
        self.statusBar().showMessage(f"Assigned material '{material_kind}' to '{node.name}'.", 3000)

    def _on_assign_component_strategy(self, component_id: str, strategy: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        from forge3d.components.assembly_graph import ComponentWorkspaceManager

        node.reconstruction_strategy = strategy  # type: ignore[assignment]
        ComponentWorkspaceManager(self.project).save_assembly(self._assembly_graph)
        self.statusBar().showMessage(f"Strategy for '{node.name}' set to '{strategy}'.", 3000)

    def _on_regenerate_component(self, component_id: str, strategy: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        if strategy == "independent_ai":
            # Delegate to existing async component regional generation flow using component refs!
            self._on_component_generate(component_id, {"octree_resolution": 380, "num_inference_steps": 35, "seed": 42, "candidate_count": 1})
            return
        if strategy == "library_reuse":
            self._on_replace_component_from_library(component_id)
            return
        # Run a full fidelity-preserving modular rebuild respecting updated strategy override!
        self._on_auto_detect_components()

    def _on_rollback_component(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None or not node.previous_mesh_rel_path:
            QMessageBox.information(self, "No Previous Version", "No previous mesh snapshot is saved for rollback.")
            return
        prev = self.project.root_dir / node.previous_mesh_rel_path
        if not prev.exists():
            QMessageBox.warning(self, "Rollback Missing", f"Previous mesh not found: {prev}")
            return
        from forge3d.components.assembly_graph import ComponentWorkspaceManager
        from forge3d.refinement.sandbox import compute_file_sha256

        node.active_mesh_rel_path = node.previous_mesh_rel_path
        node.active_sha256 = compute_file_sha256(prev)
        node.previous_mesh_rel_path = ""
        ComponentWorkspaceManager(self.project).save_assembly(self._assembly_graph)
        self.right_panel.components_panel._refresh_selected_component_details(node)
        self.viewport_panel.viewport.load_model_async(str(prev))
        self.statusBar().showMessage(f"Rolled back '{node.name}' to previous mesh.", 4000)

    def _on_compare_before_after_modular(self) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        orig_rel = self._assembly_graph.original_source_rel_path
        mod_rel = self._assembly_graph.assembled_master_rel_path
        orig_p = (self.project.root_dir / orig_rel) if orig_rel else None
        mod_p = (self.project.root_dir / mod_rel) if mod_rel else None
        if orig_p and orig_p.exists() and mod_p and mod_p.exists():
            self.viewport_panel.viewport.load_model_async(str(mod_p))
            self.viewport_panel.viewport.load_compare_model_async(str(orig_p))
            self.statusBar().showMessage("Comparing Modular (active) vs Original Master (compare).", 5000)
        else:
            QMessageBox.information(self, "Compare Unavailable", "Both Original and Modular GLBs are needed for Before/After compare.")

    def _on_save_component_to_library(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        node = self._assembly_graph.nodes.get(component_id)
        if node is None:
            return
        mesh_rel = node.active_mesh_rel_path or node.raw_mesh_rel_path
        src = (self.project.root_dir / mesh_rel) if mesh_rel else self._active_mesh_for_modular_ops()
        if src is None or not src.exists():
            QMessageBox.information(self, "No Mesh", "Component has no mesh file to save yet.")
            return
        from forge3d.components.library import ComponentLibraryManager
        from forge3d.components.schemas import LibraryComponentMetadata
        lib = ComponentLibraryManager()
        meta = LibraryComponentMetadata(
            name=node.name,
            category=self.project.metadata.asset_category.value,
            role_tag=node.role_tag,
            provenance=node.identification_provenance,
            compatible_relationships=[node.relationship_kind],
            articulation=node.articulation.model_copy(deep=True) if node.articulation else None,  # type: ignore[arg-type]
        )
        if meta.articulation is None:
            from forge3d.components.schemas import ArticulationSpec
            meta.articulation = ArticulationSpec()
        saved = lib.save_component(src, meta)
        self.library_page.refresh()
        self.statusBar().showMessage(f"Saved '{saved.name}' to Component Library ({saved.entry_id}).", 4500)

    def _on_replace_component_from_library(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        from forge3d.components.library import ComponentLibraryManager
        lib = ComponentLibraryManager()
        entries = lib.list_components()
        if not entries:
            QMessageBox.information(self, "Library Empty", "Save a component to the Component Library first.")
            return
        labels = [f"{e.name} [{e.role_tag}] ({e.entry_id})" for e in entries]
        choice, ok = QInputDialog.getItem(self, "Replace from Component Library", "Select component:", labels, 0, False)
        if not ok or not choice:
            return
        entry = entries[labels.index(choice)]
        node = lib.instantiate_into_project(entry.entry_id, self.project, self._assembly_graph, replace_component_id=component_id)
        self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=True)
        self.statusBar().showMessage(f"Replaced '{node.name}' from library '{entry.name}'.", 4000)

    def _on_insert_library_component(self, entry_id: str) -> None:
        if self.project is None:
            QMessageBox.information(self, "No Project", "Open a project first to insert a reusable component.")
            return
        if self._assembly_graph is None:
            from forge3d.components.schemas import AssemblyGraph
            self._assembly_graph = AssemblyGraph(name=self.project.metadata.name, asset_category=self.project.metadata.asset_category.value)
        from forge3d.components.library import ComponentLibraryManager
        lib = ComponentLibraryManager()
        node = lib.instantiate_into_project(entry_id, self.project, self._assembly_graph)
        self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=True)
        self.navigate_to("components")
        self.statusBar().showMessage(f"Inserted reusable component '{node.name}' into project.", 4000)

    def _on_export_library_component(self, entry_id: str, dest_path: str) -> None:
        from forge3d.components.library import ComponentLibraryManager
        dst = ComponentLibraryManager().export_component_standalone(entry_id, dest_path)
        self.statusBar().showMessage(f"Exported reusable component to {dst.name}.", 4000)

    def _on_inspect_component_masks(self, component_id: str) -> None:
        if self._assembly_graph is None or component_id not in self._assembly_graph.nodes:
            return
        node = self._assembly_graph.nodes[component_id]
        masks = [m for m in node.segmented_masks if m.preview_overlay_rel_path and Path(m.preview_overlay_rel_path).exists()]
        if not masks:
            QMessageBox.information(
                self,
                "No Segmentation Masks",
                f"Component '{node.name}' does not have saved segmentation mask previews yet.\n"
                "Run Autonomous Component-First to generate hole-preserving component masks.",
            )
            return
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QDialog, QGridLayout
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Segmentation Masks — {node.name}")
        dlg.resize(860, 620)
        grid = QGridLayout(dlg)
        for idx, m in enumerate(masks[:4]):
            r, c = divmod(idx, 2)
            lbl = QLabel()
            pm = QPixmap(m.preview_overlay_rel_path).scaled(390, 260, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            lbl.setPixmap(pm)
            lbl.setToolTip(f"{m.view_slot}: conf={m.confidence:.2f}, occ={m.occlusion_ratio:.2f}, holes={m.hole_px}px ({m.method})")
            cap = QLabel(f"{m.view_slot.title()} | conf={m.confidence:.2f} | occ={m.occlusion_ratio:.0%} | holes={m.hole_px}px")
            cap.setObjectName("muted")
            box = QVBoxLayout()
            box.addWidget(lbl)
            box.addWidget(cap)
            grid.addLayout(box, r, c)
        dlg.exec()

    def _on_make_component_unique(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None:
            return
        from forge3d.components.library import ComponentLibraryManager
        node = ComponentLibraryManager().make_instance_unique(self.project, self._assembly_graph, component_id)
        self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=True)
        self.statusBar().showMessage(f"Made '{node.name}' unique (independent from linked siblings).", 4000)

    def _on_replace_all_matching_components(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None or component_id not in self._assembly_graph.nodes:
            return
        from forge3d.components.library import ComponentLibraryManager
        node = self._assembly_graph.nodes[component_id]
        lib = ComponentLibraryManager()
        entries = lib.list_components()
        if not entries:
            QMessageBox.information(self, "Library Empty", "Save a component to the Component Library first.")
            return
        labels = [f"{e.name} [{e.role_tag}] ({e.entry_id})" for e in entries]
        choice, ok = QInputDialog.getItem(self, f"Replace All '{node.role_tag}' Instances", "Select library component:", labels, 0, False)
        if not ok or not choice:
            return
        entry = entries[labels.index(choice)]
        ids = lib.replace_matching_instances(entry.entry_id, self.project, self._assembly_graph, role_tag=node.role_tag)
        self.right_panel.components_panel.set_assembly(self._assembly_graph, original_intact=True)
        self.statusBar().showMessage(f"Replaced {len(ids)} matching '{node.role_tag}' instance(s) from '{entry.name}'.", 4500)

    def _on_export_single_component_node(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None or component_id not in self._assembly_graph.nodes:
            return
        node = self._assembly_graph.nodes[component_id]
        src_mesh = Path(self.project.root_dir) / node.active_mesh_rel_path if node.active_mesh_rel_path else None
        if src_mesh is None or not src_mesh.exists():
            QMessageBox.information(self, "No Mesh", f"No mesh bound to '{node.name}'.")
            return
        dst, _ = QFileDialog.getSaveFileName(self, f"Export Component — {node.name}", str(self.project.root_dir / "exports" / f"{node.name.replace(' ', '_')}.glb"), "GLB Files (*.glb)")
        if not dst:
            return
        def _work():
            from forge3d.blender.bridge import BlenderBridge
            br = BlenderBridge()
            br.launch_and_connect(Path(self.settings.blender_executable), BlenderMode.BACKGROUND)
            try:
                return br.execute_tool("extract_single_component_glb", {
                    "assembly_path": str(src_mesh),
                    "node_name_query": node.name.replace(" ", "_"),
                    "output_glb_path": str(dst),
                    "include_children": True,
                    "recenter_to_origin": True,
                }, timeout=120.0)
            finally:
                br.disconnect(graceful=True)
        self._run_background_task(
            f"Exporting {node.name}",
            _work,
            on_success=lambda res: self.statusBar().showMessage(f"Exported {node.name} ({res.get('triangles', 0):,} tris) -> {Path(dst).name}", 4500),
        )

    def _on_inspect_component_in_godot(self, component_id: str) -> None:
        if self.project is None or self._assembly_graph is None or component_id not in self._assembly_graph.nodes:
            return
        node = self._assembly_graph.nodes[component_id]
        src_mesh = Path(self.project.root_dir) / node.active_mesh_rel_path if node.active_mesh_rel_path else None
        if src_mesh is None or not src_mesh.exists():
            QMessageBox.information(self, "No Mesh", f"No mesh bound to '{node.name}'.")
            return
        godot_exe = self.settings.godot_executable
        if not godot_exe or not Path(godot_exe).exists():
            QMessageBox.information(self, "Godot Not Configured", "Configure Godot 4.7.2 in Settings.")
            return
        def _work():
            from forge3d.blender.bridge import BlenderBridge
            from forge3d.pipeline.asset_workflow import create_project_godot_preview
            part_dir = self.project.root_dir / "components" / "godot_inspect"
            part_dir.mkdir(parents=True, exist_ok=True)
            part_glb = part_dir / f"{node.name.replace(' ', '_')}.glb"
            br = BlenderBridge()
            br.launch_and_connect(Path(self.settings.blender_executable), BlenderMode.BACKGROUND)
            try:
                br.execute_tool("extract_single_component_glb", {
                    "assembly_path": str(src_mesh),
                    "node_name_query": node.name.replace(" ", "_"),
                    "output_glb_path": str(part_glb),
                    "include_children": True,
                    "recenter_to_origin": True,
                }, timeout=120.0)
            finally:
                br.disconnect(graceful=True)
            return create_project_godot_preview(part_glb, part_dir / "preview_proj", godot_exe, title=f"Inspect — {node.name}", launch=True)
        self._run_background_task(
            f"Inspecting {node.name} in Godot",
            _work,
            on_success=lambda _r: self.statusBar().showMessage(f"Opened '{node.name}' in Godot 4.7.2 PBR Inspector.", 4500),
        )

    def _show_error(self, title: str, exc: Exception, tb_text: str = "") -> None:
        logger.error("%s: %s\n%s", title, exc, tb_text or traceback.format_exc())
        QMessageBox.critical(self, title, f"{exc}\n\nCheck Bottom Panel → Console Logs or Diagnostics for details.")

    def closeEvent(self, event) -> None:
        try:
            self.settings.window_geometry_b64 = base64.b64encode(bytes(self.saveGeometry())).decode("ascii")
            self.settings.window_state_b64 = base64.b64encode(bytes(self.saveState())).decode("ascii")
            self.settings.save()
        except Exception:
            pass

        self.watchdog.stop()

        if self._gen_worker and self._gen_worker.isRunning():
            self._gen_worker.cancel()
            self._gen_worker.wait(1500)

        if self._reg_gen_worker and self._reg_gen_worker.isRunning():
            self._reg_gen_worker.cancel()
            self._reg_gen_worker.wait(1500)

        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)

        if self._workflow_worker and self._workflow_worker.isRunning():
            self.cancel_asset_workflow()
            self._workflow_worker.wait(1500)

        for task in list(self._bg_tasks):
            if task.isRunning():
                task.wait(1000)

        self.viewport_panel.viewport.shutdown_async_loaders(timeout_ms=1500)

        if self._hw_monitor is not None:
            self._hw_monitor.stop()
            self._hw_monitor.wait(1500)

        if self._insp_worker and self._insp_worker.isRunning():
            self._insp_worker.cancel()
            self._insp_worker.wait(1500)

        if self._refine_worker and self._refine_worker.isRunning():
            self._refine_worker.cancel()
            self._refine_worker.wait(1500)

        self.ai_backend.shutdown()
        self.vision_backend.shutdown()
        self.render_worker.shutdown()

        if self.bridge.is_connected:
            self.bridge.disconnect(graceful=True)

        if self.project is not None:
            self.project.close()

        get_ui_log_handler().unsubscribe(self._log_cb)
        event.accept()
